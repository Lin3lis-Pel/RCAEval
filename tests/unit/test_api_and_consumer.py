"""Unit tests for InvestigationCoordinator, FastAPI routes, SSE formatting, and Kafka consumer."""

from __future__ import annotations

import json

import pytest

from packages.common.schemas import CloudEventAlert, IncidentAlertData
from services.api.agent.graph import RCAAgentOrchestrator
from services.api.app import InvestigationCoordinator, create_app, format_sse_frame
from services.api.consumer import AlertConsumerService
from services.api.repository import InMemoryAgentRepository
from services.api.schemas import KBDraftStatus, ProposalStatus
from services.api.tracing import normalize_otlp_http_endpoint
from services.mcp_server.tools import DiagnosticToolkit
from tests.unit.test_langgraph_agent import _FakeKB, _FakeRepo, _ScriptedGateway


def _build_coordinator(
    gateway: _ScriptedGateway,
) -> tuple[InMemoryAgentRepository, InvestigationCoordinator]:
    repo = InMemoryAgentRepository()
    toolkit = DiagnosticToolkit(repository=_FakeRepo(), retriever=_FakeKB())
    orchestrator = RCAAgentOrchestrator(
        toolkit=toolkit,
        gateway=gateway,
        recent_proposals_provider=repo.list_recent_proposals_for_target,
    )
    coordinator = InvestigationCoordinator(repository=repo, orchestrator=orchestrator)
    return repo, coordinator


def _happy_gateway() -> _ScriptedGateway:
    return _ScriptedGateway(
        [
            json.dumps({"suspected_services": ["emailservice"], "kb_query": "emailservice cpu"}),
            json.dumps(
                {
                    "decision": "conclude",
                    "root_cause_service": "emailservice",
                    "fault_category": "cpu",
                    "confidence": 0.91,
                    "summary": "emailservice CPU saturation confirmed.",
                    "remediation_steps": ["Scale emailservice to 3 replicas."],
                    "evidence_citations": [
                        {
                            "source_type": "metric",
                            "service": "emailservice",
                            "identifier": "cpu",
                            "timestamp": 1705595484,
                            "snippet": "emailservice.cpu peak 96.5",
                        }
                    ],
                    "proposed_action": {
                        "action_type": "scale_replicas",
                        "target_service": "emailservice",
                        "parameters": {"replicas": 3, "previous_replicas": 1},
                        "rationale": "Scale leaf service to relieve CPU saturation.",
                    },
                }
            ),
        ]
    )


@pytest.mark.unit
def test_coordinator_persists_sandbox_artifacts_and_resumes_hitl_decision() -> None:
    repo, coordinator = _build_coordinator(_happy_gateway())
    alert = IncidentAlertData(
        incident_id="inc-coord-1",
        case_id="re2ob_emailservice_cpu_3",
        system="ob",
        affected_services=["emailservice"],
        trigger_signals=["metric_zscore:emailservice.cpu=56.3"],
    )

    outcome = coordinator.run_investigation(alert, auto_dry_run=False)

    assert outcome.awaiting_approval is True
    incident = repo.get_incident("inc-coord-1")
    assert incident is not None
    assert incident["status"] == "AWAITING_APPROVAL"
    assert repo.get_latest_report("inc-coord-1") is not None
    assert outcome.proposal is not None
    assert outcome.kb_draft is not None

    # Format SSE frames and confirm standard event/data framing
    events = coordinator.get_events("inc-coord-1")
    assert len(events) >= 4
    sse_chunk = format_sse_frame(events[0])
    assert sse_chunk.startswith("id: 0\nevent: triage\ndata: ")
    assert sse_chunk.endswith("\n\n")

    # Approve remediation proposal -> resumes LangGraph interrupt & updates audit trail
    res = coordinator.decide_proposal(
        outcome.proposal.proposal_id,
        decision="approve",
        actor="sre-lead",
        note="Looks solid",
    )
    assert res["resumed_langgraph_hitl"] is True
    assert res["proposal"]["status"] == ProposalStatus.APPROVED_EXECUTED.value
    assert repo.get_incident("inc-coord-1")["status"] == "MITIGATED"  # type: ignore[index]

    # Approve KB draft -> isolated in staging table, logged in audit trail
    draft_res = coordinator.decide_kb_draft(
        outcome.kb_draft.draft_id,
        decision="approve",
        actor="sre-lead",
        note="Verified postmortem",
    )
    assert draft_res["draft"]["status"] == KBDraftStatus.APPROVED.value

    audit = repo.list_audit("inc-coord-1")
    event_types = {a.event_type for a in audit}
    assert {
        "proposal_created",
        "kb_draft_created",
        "proposal_approve",
        "kb_draft_approve",
    }.issubset(event_types)


@pytest.mark.unit
def test_coordinator_rejects_approving_blocked_proposal_and_unverified_kb_draft() -> None:
    bad_gateway = _ScriptedGateway(
        [
            json.dumps({"suspected_services": ["emailservice"], "kb_query": "emailservice"}),
            json.dumps(
                {
                    "decision": "conclude",
                    "root_cause_service": "emailservice",
                    "fault_category": "cpu",
                    "confidence": 0.90,
                    "summary": "Hallucinated evidence.",
                    "evidence_citations": [
                        {
                            "source_type": "trace",
                            "service": "emailservice",
                            "identifier": "trace-fake",
                            "snippet": "fake",
                        }
                    ],
                    "proposed_action": {
                        "action_type": "restart_service",
                        "target_service": "emailservice",
                        "parameters": {"max_pods": 1},
                    },
                }
            ),
            json.dumps(
                {
                    "decision": "conclude",
                    "root_cause_service": "emailservice",
                    "fault_category": "cpu",
                    "confidence": 0.90,
                    "summary": "Still hallucinated.",
                    "evidence_citations": [],
                    "proposed_action": {
                        "action_type": "restart_service",
                        "target_service": "emailservice",
                        "parameters": {"max_pods": 1},
                    },
                }
            ),
        ]
    )
    _, coordinator = _build_coordinator(bad_gateway)
    alert = IncidentAlertData(
        incident_id="inc-blocked-1",
        case_id="re2ob_emailservice_cpu_3",
        system="ob",
        affected_services=["emailservice"],
        trigger_signals=["metric_zscore:emailservice.cpu=56.3"],
    )

    outcome = coordinator.run_investigation(alert, auto_dry_run=False)
    assert outcome.proposal is not None
    assert outcome.proposal.status == ProposalStatus.BLOCKED
    assert outcome.kb_draft is not None

    with pytest.raises(ValueError, match="blocked by policy"):
        coordinator.decide_proposal(
            outcome.proposal.proposal_id,
            decision="approve",
            actor="sre-lead",
        )

    with pytest.raises(ValueError, match="without verified MCP citations"):
        coordinator.decide_kb_draft(
            outcome.kb_draft.draft_id,
            decision="approve",
            actor="sre-lead",
        )


@pytest.mark.unit
def test_kafka_alert_consumer_deduplicates_cloudevents() -> None:
    _, coordinator = _build_coordinator(_happy_gateway())
    consumer = AlertConsumerService(run_investigation=coordinator.run_investigation)

    alert = IncidentAlertData(
        incident_id="inc-kafka-1",
        case_id="re2ob_emailservice_cpu_3",
        system="ob",
        affected_services=["emailservice"],
        trigger_signals=["metric_zscore:emailservice.cpu=56.3"],
    )
    payload = CloudEventAlert(data=alert).model_dump_json().encode("utf-8")

    first = consumer.handle_cloudevent_bytes(payload)
    second = consumer.handle_cloudevent_bytes(payload)

    assert first is not None
    assert first.incident_id == "inc-kafka-1"
    assert second is None


@pytest.mark.unit
def test_fastapi_routes_registered_and_otlp_endpoint_normalized() -> None:
    repo = InMemoryAgentRepository()
    toolkit = DiagnosticToolkit(repository=_FakeRepo(), retriever=_FakeKB())
    orchestrator = RCAAgentOrchestrator(toolkit=toolkit, gateway=_happy_gateway())
    app = create_app(repository=repo, orchestrator=orchestrator)

    paths = {getattr(route, "path", "") for route in app.routes}
    expected_paths = {
        "/health",
        "/metrics",
        "/incidents",
        "/incidents/{incident_id}",
        "/incidents/{incident_id}/report",
        "/incidents/{incident_id}/investigate",
        "/incidents/{incident_id}/stream",
        "/proposals",
        "/proposals/{proposal_id}/decision",
        "/kb-drafts",
        "/kb-drafts/{draft_id}/decision",
    }
    assert expected_paths.issubset(paths)
    assert (
        normalize_otlp_http_endpoint("http://localhost:4317") == "http://localhost:6006/v1/traces"
    )
    assert (
        normalize_otlp_http_endpoint("http://phoenix:6006/v1/traces")
        == "http://phoenix:6006/v1/traces"
    )
