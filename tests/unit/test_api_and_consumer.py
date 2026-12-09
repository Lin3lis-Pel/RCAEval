"""Unit tests for InvestigationCoordinator, HITL state transitions, SSE frames, and Kafka consumer."""

from __future__ import annotations

import json

import pytest

from packages.common.schemas import CloudEventAlert, IncidentAlertData
from services.api.agent.graph import RCAAgentOrchestrator
from services.api.app import InvestigationCoordinator, format_sse_frame
from services.api.consumer import AlertConsumerService
from services.api.repository import InMemoryAgentRepository
from services.api.schemas import IncidentStatus, KBDraftStatus, ProposalStatus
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
def test_coordinator_persists_sandbox_artifacts_enforces_hitl_transitions_and_streams_sse() -> None:
    repo, coordinator = _build_coordinator(_happy_gateway())
    alert = IncidentAlertData(
        incident_id="inc-coord-1",
        case_id="re2ob_emailservice_cpu_3",
        system="ob",
        affected_services=["emailservice"],
        trigger_signals=["metric_zscore:emailservice.cpu=56.3"],
    )
    repo.upsert_incident(alert, status=IncidentStatus.OPEN)

    outcome = coordinator.run_investigation(alert, auto_dry_run=False)

    assert outcome.awaiting_approval is True
    incident = repo.get_incident("inc-coord-1")
    assert incident is not None
    assert incident["status"] == IncidentStatus.AWAITING_APPROVAL.value
    assert repo.get_latest_report("inc-coord-1") is not None
    assert outcome.proposal is not None
    assert outcome.kb_draft is not None

    streamed = list(coordinator.iter_sse_events("inc-coord-1"))
    assert len(streamed) >= 4
    sse_chunk = format_sse_frame(streamed[0])
    assert sse_chunk.startswith("id: 0\nevent: triage\ndata: ")
    assert sse_chunk.endswith("\n\n")
    assert any(e.stage == "synthesize_report" and "report" in e.payload for e in streamed)

    with pytest.raises(ValueError, match="Invalid transition"):
        coordinator.decide_proposal(
            outcome.proposal.proposal_id,
            decision="rollback",
            actor="sre-lead",
        )

    res = coordinator.decide_proposal(
        outcome.proposal.proposal_id,
        decision="approve",
        actor="sre-lead",
        note="Verified CPU spike",
    )
    assert res["resumed_langgraph_hitl"] is True
    assert res["proposal"]["status"] == ProposalStatus.APPROVED_EXECUTED.value
    assert repo.get_incident("inc-coord-1")["status"] == IncidentStatus.MITIGATED.value  # type: ignore[index]

    rollback_res = coordinator.decide_proposal(
        outcome.proposal.proposal_id,
        decision="rollback",
        actor="sre-lead",
        note="Reverting after verification",
    )
    assert rollback_res["proposal"]["status"] == ProposalStatus.ROLLED_BACK.value
    assert repo.get_incident("inc-coord-1")["status"] == IncidentStatus.ROLLED_BACK.value  # type: ignore[index]

    with pytest.raises(ValueError, match="Invalid transition"):
        coordinator.decide_proposal(
            outcome.proposal.proposal_id,
            decision="approve",
            actor="sre-lead",
        )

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
        "proposal_rollback",
        "kb_draft_approve",
    }.issubset(event_types)


@pytest.mark.unit
def test_coordinator_blocks_proposal_and_kb_draft_when_citations_ungrounded() -> None:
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
    repo, coordinator = _build_coordinator(bad_gateway)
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
    assert outcome.kb_draft is None
    assert any(a.event_type == "kb_draft_blocked" for a in repo.list_audit("inc-blocked-1"))

    with pytest.raises(ValueError, match="blocked by policy"):
        coordinator.decide_proposal(
            outcome.proposal.proposal_id,
            decision="approve",
            actor="sre-lead",
        )


@pytest.mark.unit
def test_kafka_alert_consumer_deduplicates_only_after_success_and_commits_offset() -> None:
    _, coordinator = _build_coordinator(_happy_gateway())
    attempts = 0

    def _flaky_runner(alert: IncidentAlertData):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient outage")
        return coordinator.run_investigation(alert)

    consumer = AlertConsumerService(run_investigation=_flaky_runner)

    alert = IncidentAlertData(
        incident_id="inc-kafka-1",
        case_id="re2ob_emailservice_cpu_3",
        system="ob",
        affected_services=["emailservice"],
        trigger_signals=["metric_zscore:emailservice.cpu=56.3"],
    )
    payload = CloudEventAlert(data=alert).model_dump_json().encode("utf-8")

    with pytest.raises(RuntimeError, match="transient outage"):
        consumer.handle_cloudevent_bytes(payload)

    class _FakeMsg:
        def error(self) -> None:
            return None

        def value(self) -> bytes:
            return payload

    class _FakeKafkaConsumer:
        def __init__(self) -> None:
            self.committed = 0

        def poll(self, timeout: float) -> _FakeMsg:
            return _FakeMsg()

        def commit(self, *, message: object, asynchronous: bool = False) -> None:
            self.committed += 1

    fake_kafka = _FakeKafkaConsumer()
    succeeded = consumer.poll_once(fake_kafka)
    duplicate = consumer.poll_once(fake_kafka)

    assert succeeded is not None
    assert succeeded.incident_id == "inc-kafka-1"
    assert duplicate is None
    assert fake_kafka.committed == 2


@pytest.mark.unit
def test_otlp_endpoint_normalization() -> None:
    assert (
        normalize_otlp_http_endpoint("http://localhost:4317") == "http://localhost:6006/v1/traces"
    )
    assert (
        normalize_otlp_http_endpoint("http://phoenix:6006/v1/traces")
        == "http://phoenix:6006/v1/traces"
    )
