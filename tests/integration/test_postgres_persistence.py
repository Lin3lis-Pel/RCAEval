"""Live PostgreSQL integration tests for durable LangGraph HITL checkpoints & KB promotion."""

from __future__ import annotations

import json
import uuid

import psycopg
import pytest

from packages.common.config import get_settings
from packages.common.schemas import IncidentAlertData
from packages.gateway.client import ChatResponse, ModelTier
from services.api.agent.graph import RCAAgentOrchestrator
from services.api.checkpointer import PostgresCheckpointSaver
from services.api.kb_promoter import PostgresKBPromotionStore, promote_approved_kb_drafts
from services.api.repository import PostgresAgentRepository
from services.api.schemas import IncidentStatus, KBDraftStatus, ProposalStatus
from services.mcp_server.tools import (
    DiagnosticToolkit,
    LiveMetricRow,
)
from services.pipeline.baselines import BaselineKey, ServiceBaseline
from services.pipeline.migrations import apply_migrations


class _StaticRepo:
    def fetch_baselines(self, system: str) -> dict[BaselineKey, ServiceBaseline]:
        return {
            BaselineKey(system=system, service="emailservice", metric_name="cpu"): ServiceBaseline(
                system=system,
                service="emailservice",
                metric_name="cpu",
                mean=2.0,
                std=0.5,
                p50=2.0,
                p95=2.5,
                p99=3.0,
                sample_count=50,
                source_case_count=2,
                source_case_ids=("train_a", "train_b"),
            )
        }

    def fetch_live_metrics(self, case_id: str, **_: object) -> list[LiveMetricRow]:
        return [
            LiveMetricRow(
                case_id=case_id,
                system="ob",
                ts=1705595484,
                service="emailservice",
                metrics={"cpu": 95.0},
            )
        ]

    def fetch_live_traces(self, case_id: str, **_: object) -> list[object]:
        _ = case_id
        return []

    def fetch_live_logs(self, case_id: str, **_: object) -> list[object]:
        _ = case_id
        return []


class _EmptyKB:
    def search(self, query: str, **_: object) -> list[object]:
        _ = query
        return []


class _ScriptedGateway:
    def __init__(self, payloads: list[str]) -> None:
        self._payloads = list(payloads)

    def chat(self, tier: ModelTier, messages: object, **_: object) -> ChatResponse:
        _ = messages
        content = self._payloads.pop(0) if self._payloads else "{}"
        return ChatResponse(
            content=content,
            model=f"test/{tier.value}",
            tier=tier,
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            cost_usd=0.0001,
            latency_ms=1.0,
        )


@pytest.mark.integration
def test_postgres_checkpointer_resumes_hitl_across_orchestrator_restart_and_promotes_kb() -> None:
    dsn = get_settings().postgres_dsn
    apply_migrations(dsn)

    incident_id = f"test-pg-cp-{uuid.uuid4().hex[:8]}"
    alert = IncidentAlertData(
        incident_id=incident_id,
        case_id="synthetic_pg_cp_case",
        system="ob",
        severity="high",
        affected_services=["frontend"],
        trigger_signals=["metric_zscore:emailservice:cpu"],
    )
    scripted = [
        json.dumps({"suspected_services": ["emailservice"], "kb_query": "emailservice cpu"}),
        json.dumps(
            {
                "decision": "conclude",
                "root_cause_service": "emailservice",
                "fault_category": "cpu",
                "confidence": 0.91,
                "summary": "emailservice CPU hit 95.0%.",
                "remediation_steps": ["Scale emailservice replicas to 3."],
                "evidence_citations": [
                    {
                        "source_type": "metric",
                        "service": "emailservice",
                        "identifier": "cpu",
                        "timestamp": 1705595484,
                        "snippet": "cpu=95.0",
                    }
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

    checkpointer = PostgresCheckpointSaver(dsn)
    repo = PostgresAgentRepository(dsn)
    toolkit = DiagnosticToolkit(repository=_StaticRepo(), retriever=_EmptyKB())  # type: ignore[arg-type]

    promoted_case_id: str | None = None
    try:
        # 1. Start investigation on Orchestrator #1 and pause at HITL interrupt().
        orch1 = RCAAgentOrchestrator(
            toolkit=toolkit,
            gateway=_ScriptedGateway(scripted),
            checkpointer=checkpointer,
        )
        paused = orch1.investigate(alert, auto_dry_run=False)
        assert paused.awaiting_approval is True
        assert paused.proposal is not None
        assert paused.proposal.status == ProposalStatus.PENDING_APPROVAL
        assert paused.kb_draft is not None

        # 2. Simulate full API restart by instantiating a brand-new Orchestrator #2
        #    with a fresh PostgresCheckpointSaver and empty in-memory state.
        orch2 = RCAAgentOrchestrator(
            toolkit=toolkit,
            gateway=_ScriptedGateway([]),
            checkpointer=PostgresCheckpointSaver(dsn),
        )
        resumed = orch2.resume_proposal(
            incident_id=incident_id,
            decision="approve",
            actor="sre-restart-test",
            note="Approved after container restart",
        )
        assert resumed.awaiting_approval is False
        assert resumed.proposal is not None
        assert resumed.proposal.status == ProposalStatus.APPROVED_EXECUTED
        assert resumed.proposal.decided_by == "sre-restart-test"

        # 3. Persist approved KB draft and promote it into `historical_postmortems`.
        repo.upsert_incident(alert, status=IncidentStatus.MITIGATED)
        repo.save_report(paused.report)
        repo.save_kb_draft(paused.kb_draft)
        repo.update_kb_draft_decision(
            paused.kb_draft.draft_id,
            status=KBDraftStatus.APPROVED,
            reviewed_by="sre-restart-test",
            review_note="Verified",
        )
        promo_store = PostgresKBPromotionStore(dsn)
        promo = promote_approved_kb_drafts(promo_store, embedder=None, actor="sre-restart-test")
        assert paused.kb_draft.draft_id in promo.promoted_draft_ids
        promoted_case_id = f"promoted_{paused.kb_draft.draft_id}"

        with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT root_cause_service, fault FROM historical_postmortems WHERE case_id = %s",
                (promoted_case_id,),
            )
            row = cur.fetchone()
            assert row == ("emailservice", "cpu")
    finally:
        checkpointer.delete_thread(incident_id)
        with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            if promoted_case_id:
                cur.execute(
                    "DELETE FROM historical_postmortems WHERE case_id = %s", (promoted_case_id,)
                )
            cur.execute("DELETE FROM agent_action_audit WHERE incident_id = %s", (incident_id,))
            cur.execute("DELETE FROM incidents WHERE incident_id = %s", (incident_id,))
            conn.commit()
