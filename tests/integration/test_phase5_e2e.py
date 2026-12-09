"""Live PostgreSQL integration test for Phase 5 LangGraph agent, sandbox tables, SSE, and DB immutability."""

from __future__ import annotations

import json

import psycopg
import pytest
from fastapi.testclient import TestClient

from packages.common.config import get_settings
from services.api.agent.graph import RCAAgentOrchestrator
from services.api.app import create_app
from services.api.repository import PostgresAgentRepository
from services.api.schemas import KBDraftStatus, ProposalStatus
from services.mcp_server.tools import DiagnosticToolkit
from services.pipeline.migrations import apply_migrations
from tests.unit.test_langgraph_agent import _FakeKB, _FakeRepo, _ScriptedGateway


def _table_row_counts(dsn: str) -> dict[str, int]:
    tables = ("service_baselines", "historical_postmortems", "kb_documents", "log_templates")
    counts: dict[str, int] = {}
    with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
        for table in tables:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            row = cur.fetchone()
            counts[table] = int(row[0]) if row else 0
    return counts


@pytest.mark.integration
def test_phase5_agent_sandbox_hitl_sse_and_main_db_immutability() -> None:
    dsn = get_settings().postgres_dsn
    apply_migrations(dsn)

    incident_id = "__it_phase5_inc_1"
    with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM agent_action_audit WHERE incident_id = %s", (incident_id,))
        cur.execute("DELETE FROM incidents WHERE incident_id = %s", (incident_id,))

    before_counts = _table_row_counts(dsn)

    repo = PostgresAgentRepository(dsn)
    toolkit = DiagnosticToolkit(repository=_FakeRepo(), retriever=_FakeKB())
    gateway = _ScriptedGateway(
        [
            json.dumps({"suspected_services": ["emailservice"], "kb_query": "emailservice cpu"}),
            json.dumps(
                {
                    "decision": "conclude",
                    "root_cause_service": "emailservice",
                    "fault_category": "cpu",
                    "confidence": 0.94,
                    "summary": "emailservice CPU saturation confirmed via MCP.",
                    "remediation_steps": ["Scale emailservice replicas to 3."],
                    "evidence_citations": [
                        {
                            "source_type": "metric",
                            "service": "emailservice",
                            "identifier": "cpu",
                            "timestamp": 1705595484,
                            "snippet": "emailservice.cpu spiked to 96.5",
                        },
                        {
                            "source_type": "trace",
                            "service": "emailservice",
                            "identifier": "trace-email-01",
                            "snippet": "checkoutservice -> emailservice gRPC 4",
                        },
                    ],
                    "proposed_action": {
                        "action_type": "scale_replicas",
                        "target_service": "emailservice",
                        "parameters": {"replicas": 3, "previous_replicas": 1},
                        "rationale": "Scale saturated leaf service.",
                    },
                }
            ),
        ]
    )
    orchestrator = RCAAgentOrchestrator(
        toolkit=toolkit,
        gateway=gateway,
        recent_proposals_provider=repo.list_recent_proposals_for_target,
    )
    app = create_app(repository=repo, orchestrator=orchestrator)

    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            metrics_resp = client.get("/metrics")
            assert metrics_resp.status_code == 200
            assert "aegis_agent_investigations_total" in metrics_resp.text

            inv = client.post(
                f"/incidents/{incident_id}/investigate",
                json={
                    "case_id": "re2ob_emailservice_cpu_3",
                    "system": "ob",
                    "affected_services": ["checkoutservice", "emailservice"],
                    "trigger_signals": ["metric_zscore:emailservice.cpu=56.3"],
                    "auto_dry_run": False,
                },
            )
            assert inv.status_code == 200
            inv_body = inv.json()
            assert inv_body["awaiting_approval"] is True
            assert inv_body["report"]["root_cause_service"] == "emailservice"
            assert inv_body["report"]["citations_verified"] is True

            proposal_id = inv_body["proposal"]["proposal_id"]
            draft_id = inv_body["kb_draft"]["draft_id"]

            stream_resp = client.get(f"/incidents/{incident_id}/stream")
            assert stream_resp.status_code == 200
            assert "text/event-stream" in stream_resp.headers["content-type"]
            assert "event: triage" in stream_resp.text
            assert "event: approval_gate" in stream_resp.text
            assert '"root_cause_service": "emailservice"' in stream_resp.text

            invalid_rollback = client.post(
                f"/proposals/{proposal_id}/decision",
                json={"decision": "rollback", "actor": "it-sre", "note": "Should be rejected"},
            )
            assert invalid_rollback.status_code == 409

            approve_resp = client.post(
                f"/proposals/{proposal_id}/decision",
                json={"decision": "approve", "actor": "it-sre", "note": "Verified in test"},
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["resumed_langgraph_hitl"] is True
            assert (
                approve_resp.json()["proposal"]["status"] == ProposalStatus.APPROVED_EXECUTED.value
            )

            draft_resp = client.post(
                f"/kb-drafts/{draft_id}/decision",
                json={"decision": "approve", "actor": "it-sre", "note": "Good summary"},
            )
            assert draft_resp.status_code == 200
            assert draft_resp.json()["draft"]["status"] == KBDraftStatus.APPROVED.value

            detail = client.get(f"/incidents/{incident_id}")
            assert detail.status_code == 200
            detail_json = detail.json()
            assert detail_json["incident"]["status"] == "MITIGATED"
            assert len(detail_json["audit"]) >= 4

        # Main-DB Immutability invariant: primary baselines & KB tables MUST be completely untouched
        after_counts = _table_row_counts(dsn)
        assert after_counts == before_counts
    finally:
        with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM agent_action_audit WHERE incident_id = %s", (incident_id,))
            cur.execute("DELETE FROM incidents WHERE incident_id = %s", (incident_id,))
