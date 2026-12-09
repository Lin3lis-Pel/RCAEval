"""Unit tests for programmatic citation verification, policy gating, and execution scoring."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from services.api.agent.verifier import (
    ToolEvidenceLedger,
    evaluate_remediation_policy,
    score_remediation_execution,
    verify_citations,
)
from services.api.schemas import (
    ActionType,
    EvidenceCitation,
    EvidenceSourceType,
    ProposalStatus,
    RemediationProposal,
    RiskTier,
)
from services.mcp_server.tools import (
    IncidentLogCluster,
    IncidentLogsResult,
    KnowledgeHit,
    KnowledgeSearchResult,
    MetricAnomaliesResult,
    MetricAnomalyItem,
    ServiceTopologyResult,
    TopologyEdge,
    TraceBottlenecksResult,
    TraceErrorChain,
    TraceOperationStat,
)


def _sample_ledger() -> ToolEvidenceLedger:
    ledger = ToolEvidenceLedger()
    ledger.record_metrics(
        MetricAnomaliesResult(
            case_id="re2ob_emailservice_cpu_3",
            system="ob",
            total_rows_scanned=120,
            anomalies=[
                MetricAnomalyItem(
                    service="emailservice",
                    metric_name="cpu",
                    peak_value=95.2,
                    peak_z_score=56.3,
                    peak_ts=1705595500,
                    first_breach_ts=1705595484,
                    breach_count=40,
                    baseline_mean=4.0,
                    baseline_p99=10.0,
                )
            ],
        )
    )
    ledger.record_traces(
        TraceBottlenecksResult(
            case_id="re2ob_emailservice_cpu_3",
            total_spans_scanned=500,
            total_error_spans=12,
            error_chains=[
                TraceErrorChain(
                    path=["frontend", "checkoutservice", "emailservice"],
                    leaf_service="emailservice",
                    leaf_operation="SendOrderConfirmation",
                    leaf_status_code=4,
                    occurrences=12,
                    max_leaf_duration_ms=520.0,
                    sample_trace_id="trace-abc-123",
                    sample_span_id="span-leaf-77",
                )
            ],
            failing_operations=[
                TraceOperationStat(
                    service="emailservice",
                    operation="SendOrderConfirmation",
                    span_count=50,
                    error_count=12,
                    error_rate=0.24,
                    p50_duration_ms=40.0,
                    p95_duration_ms=510.0,
                    max_duration_ms=520.0,
                    error_codes=[4],
                )
            ],
            slowest_operations=[],
        )
    )
    ledger.record_logs(
        IncidentLogsResult(
            case_id="re2ob_emailservice_cpu_3",
            total_matched_lines=15,
            clusters=[
                IncidentLogCluster(
                    service="emailservice",
                    template_id="tpl-999",
                    template_text="timeout sending order email",
                    count=15,
                    error_count=15,
                    error_rate=1.0,
                    first_ts=1705595485,
                    last_ts=1705595520,
                    sample_message="ERROR timeout sending order email",
                )
            ],
        )
    )
    ledger.record_knowledge(
        KnowledgeSearchResult(
            query="emailservice cpu",
            mode="hybrid",
            system="ob",
            hits=[
                KnowledgeHit(
                    collection="kb_documents",
                    item_id="runbook_cpu_saturation",
                    title="CPU Saturation Runbook",
                    content="Scale replicas or restart saturated pods.",
                    score=0.92,
                ),
                KnowledgeHit(
                    collection="historical_postmortems",
                    item_id="re2ob_emailservice_cpu_1",
                    title="emailservice cpu",
                    content="Historical CPU spike on emailservice.",
                    score=0.88,
                ),
            ],
        )
    )
    ledger.record_topology(
        ServiceTopologyResult(
            system="ob",
            service="emailservice",
            services=["frontend", "checkoutservice", "emailservice"],
            edges=[TopologyEdge(caller="checkoutservice", callee="emailservice")],
            upstream_callers=["checkoutservice"],
            downstream_dependencies=[],
        )
    )
    return ledger


@pytest.mark.unit
def test_citation_verifier_accepts_grounded_citations() -> None:
    ledger = _sample_ledger()
    citations = [
        EvidenceCitation(
            source_type=EvidenceSourceType.METRIC,
            service="emailservice",
            identifier="cpu",
            timestamp=1705595484,
            snippet="emailservice.cpu peak_z=56.3",
        ),
        EvidenceCitation(
            source_type=EvidenceSourceType.TRACE,
            service="emailservice",
            identifier="trace-abc-123",
            snippet="checkoutservice -> emailservice gRPC 4",
        ),
        EvidenceCitation(
            source_type=EvidenceSourceType.TRACE,
            service="emailservice",
            identifier="span-leaf-77",
            snippet="deepest failing leaf span on emailservice",
        ),
        EvidenceCitation(
            source_type=EvidenceSourceType.LOG,
            service="emailservice",
            identifier="tpl-999",
            timestamp=1705595485,
            snippet="timeout sending order email",
        ),
        EvidenceCitation(
            source_type=EvidenceSourceType.RUNBOOK,
            identifier="runbook_cpu_saturation",
            snippet="Scale replicas",
        ),
        EvidenceCitation(
            source_type=EvidenceSourceType.POSTMORTEM,
            identifier="re2ob_emailservice_cpu_1",
            snippet="Historical CPU spike",
        ),
        EvidenceCitation(
            source_type=EvidenceSourceType.TOPOLOGY,
            service="emailservice",
            identifier="checkoutservice->emailservice",
            snippet="upstream caller checkoutservice",
        ),
    ]

    result = verify_citations(citations, ledger)

    assert result.all_verified is True
    assert len(result.verified_citations) == 7
    assert all(c.verified for c in result.verified_citations)
    assert result.ungrounded_citations == []
    assert result.failure_reasons == []


@pytest.mark.unit
def test_citation_verifier_flags_hallucinated_ids_and_timestamps() -> None:
    ledger = _sample_ledger()
    citations = [
        EvidenceCitation(
            source_type=EvidenceSourceType.METRIC,
            service="emailservice",
            identifier="cpu",
            timestamp=1999999999,
            snippet="fabricated timestamp",
        ),
        EvidenceCitation(
            source_type=EvidenceSourceType.TRACE,
            service="paymentservice",
            identifier="trace-abc-123",
            snippet="valid trace id paired with wrong service",
        ),
        EvidenceCitation(
            source_type=EvidenceSourceType.RUNBOOK,
            identifier="nonexistent_runbook",
            snippet="fake runbook",
        ),
    ]

    result = verify_citations(citations, ledger)

    assert result.all_verified is False
    assert result.verified_citations == []
    assert len(result.ungrounded_citations) == 3
    assert len(result.failure_reasons) == 3


@pytest.mark.unit
def test_policy_gate_allows_valid_verified_remediation() -> None:
    decision = evaluate_remediation_policy(
        action_type=ActionType.SCALE_REPLICAS,
        target_service="emailservice",
        parameters={"replicas": 4},
        system="ob",
        citations_verified=True,
        confidence=0.88,
        recent_proposals=[],
    )

    assert decision.allowed is True
    assert decision.risk_tier == RiskTier.MEDIUM
    assert all(c.passed for c in decision.checks)
    assert decision.rollback_plan["action_type"] == ActionType.SCALE_REPLICAS.value
    assert "emailservice" in decision.dry_run_summary

    draft_decision = evaluate_remediation_policy(
        action_type=ActionType.DRAFT_POSTMORTEM,
        target_service="emailservice",
        parameters={},
        system="ob",
        citations_verified=True,
        confidence=0.88,
        recent_proposals=[],
    )
    assert draft_decision.allowed is True
    assert draft_decision.risk_tier == RiskTier.LOW


@pytest.mark.unit
def test_policy_gate_blocks_unverified_citations_unknown_service_and_bad_bounds() -> None:
    decision = evaluate_remediation_policy(
        action_type="drop_database",
        target_service="drop_table_users; --",
        parameters={"replicas": 500},
        system="ob",
        citations_verified=False,
        confidence=0.40,
        recent_proposals=[],
    )

    assert decision.allowed is False
    failed_names = {c.check_name for c in decision.checks if not c.passed}
    assert {
        "action_allowlist",
        "citations_verified",
        "confidence_threshold",
        "topology_target_valid",
        "parameter_bounds",
    }.issubset(failed_names)


@pytest.mark.unit
def test_policy_gate_enforces_cooldown_window() -> None:
    now = datetime.now(UTC)
    recent = RemediationProposal(
        incident_id="inc-prev",
        report_id="rep-prev",
        case_id="re2ob_emailservice_cpu_3",
        system="ob",
        action_type=ActionType.RESTART_SERVICE,
        target_service="emailservice",
        parameters={"max_pods": 1},
        status=ProposalStatus.APPROVED_EXECUTED,
        citations_verified=True,
        created_at=now - timedelta(seconds=120),
    )

    decision = evaluate_remediation_policy(
        action_type=ActionType.RESTART_SERVICE,
        target_service="emailservice",
        parameters={"max_pods": 1},
        system="ob",
        citations_verified=True,
        confidence=0.92,
        recent_proposals=[recent],
        now=now,
        cooldown_seconds=900,
    )

    assert decision.allowed is False
    failed_names = {c.check_name for c in decision.checks if not c.passed}
    assert "cooldown_window" in failed_names


@pytest.mark.unit
def test_execution_scorer_rewards_exact_match_and_penalizes_wrong_service() -> None:
    correct_proposal = RemediationProposal(
        incident_id="inc-1",
        report_id="rep-1",
        case_id="re3ob_adservice_f3_2",
        system="ob",
        action_type=ActionType.ROLLBACK_RELEASE,
        target_service="adservice",
        parameters={"revision_offset": 1},
        status=ProposalStatus.PENDING_APPROVAL,
        citations_verified=True,
    )
    good = score_remediation_execution(
        correct_proposal,
        ground_truth_service="adservice",
        ground_truth_fault="f3",
    )
    assert good.service_match is True
    assert good.action_fault_match is True
    assert good.execution_score == 1.0

    wrong_target = correct_proposal.model_copy(update={"target_service": "frontend"})
    bad = score_remediation_execution(
        wrong_target,
        ground_truth_service="adservice",
        ground_truth_fault="f3",
    )
    assert bad.service_match is False
    assert bad.execution_score == 0.0
