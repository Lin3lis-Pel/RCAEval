"""Programmatic citation verification, policy gating, and execution scoring guardrails.

All verification and policy checks run deterministically in Python against actual MCP tool
payloads collected during an investigation run — never trusting self-reported LLM assertions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from services.api.schemas import (
    ActionType,
    EvidenceCitation,
    EvidenceSourceType,
    PolicyCheckOutcome,
    ProposalStatus,
    RemediationProposal,
    RiskTier,
)
from services.mcp_server.tools import (
    IncidentLogsResult,
    KnowledgeSearchResult,
    MetricAnomaliesResult,
    ServiceTopologyResult,
    TraceBottlenecksResult,
    known_services_for_system,
    upstream_callers_for_service,
)

# Maps RCAEval fault labels to remediation classes that resolve the underlying fault mechanism.
FAULT_TO_VALID_ACTIONS: dict[str, frozenset[ActionType]] = {
    "cpu": frozenset({ActionType.SCALE_REPLICAS, ActionType.RESTART_SERVICE}),
    "mem": frozenset({ActionType.SCALE_REPLICAS, ActionType.RESTART_SERVICE}),
    "memory": frozenset({ActionType.SCALE_REPLICAS, ActionType.RESTART_SERVICE}),
    "disk": frozenset({ActionType.SCALE_REPLICAS, ActionType.RESTART_SERVICE}),
    "delay": frozenset({ActionType.APPLY_CIRCUIT_BREAKER, ActionType.RESTART_SERVICE}),
    "loss": frozenset({ActionType.APPLY_CIRCUIT_BREAKER, ActionType.RESTART_SERVICE}),
    "socket": frozenset({ActionType.APPLY_CIRCUIT_BREAKER, ActionType.RESTART_SERVICE}),
    "f1": frozenset({ActionType.ROLLBACK_RELEASE}),
    "f2": frozenset({ActionType.ROLLBACK_RELEASE}),
    "f3": frozenset({ActionType.ROLLBACK_RELEASE}),
    "f4": frozenset({ActionType.ROLLBACK_RELEASE}),
    "f5": frozenset({ActionType.ROLLBACK_RELEASE}),
}


@dataclass(frozen=True)
class _ActionSpec:
    risk_tier: RiskTier
    validate_params: Callable[[dict[str, Any]], tuple[bool, str]]
    build_rollback: Callable[[str, dict[str, Any]], dict[str, Any]]


def _validate_draft_postmortem(params: dict[str, Any]) -> tuple[bool, str]:
    return True, f"draft_postmortem metadata keys={sorted(params.keys())}"


def _validate_scale_replicas(params: dict[str, Any]) -> tuple[bool, str]:
    replicas = params.get("replicas")
    if isinstance(replicas, bool) or not isinstance(replicas, int) or not (1 <= replicas <= 10):
        return False, "scale_replicas requires integer 'replicas' within [1, 10]"
    return True, f"replicas={replicas} within [1, 10]"


def _validate_restart_service(params: dict[str, Any]) -> tuple[bool, str]:
    max_pods = params.get("max_pods", 1)
    if isinstance(max_pods, bool) or not isinstance(max_pods, int) or not (1 <= max_pods <= 2):
        return False, "restart_service requires integer 'max_pods' within [1, 2]"
    return True, f"max_pods={max_pods} within [1, 2]"


def _validate_rollback_release(params: dict[str, Any]) -> tuple[bool, str]:
    rev = params.get("revision_offset", 1)
    if isinstance(rev, bool) or not isinstance(rev, int) or not (1 <= rev <= 5):
        return False, "rollback_release requires integer 'revision_offset' within [1, 5]"
    return True, f"revision_offset={rev} within [1, 5]"


def _validate_circuit_breaker(params: dict[str, Any]) -> tuple[bool, str]:
    err_pct = params.get("error_threshold_pct", 50)
    timeout_ms = params.get("timeout_ms", 2000)
    valid_pct = (
        not isinstance(err_pct, bool) and isinstance(err_pct, (int, float)) and 5 <= err_pct <= 90
    )
    valid_to = (
        not isinstance(timeout_ms, bool)
        and isinstance(timeout_ms, int)
        and 100 <= timeout_ms <= 30_000
    )
    if not (valid_pct and valid_to):
        return (
            False,
            "apply_circuit_breaker requires error_threshold_pct in [5, 90] and timeout_ms in [100, 30000]",
        )
    return True, f"error_threshold_pct={err_pct}, timeout_ms={timeout_ms} within bounds"


# ADR-0003 risk tiers: low for staging drafts, medium/high for operational remediations.
_ACTION_SPECS: dict[ActionType, _ActionSpec] = {
    ActionType.DRAFT_POSTMORTEM: _ActionSpec(
        risk_tier=RiskTier.LOW,
        validate_params=_validate_draft_postmortem,
        build_rollback=lambda svc, _: {"action_type": "delete_kb_draft", "target_service": svc},
    ),
    ActionType.SCALE_REPLICAS: _ActionSpec(
        risk_tier=RiskTier.MEDIUM,
        validate_params=_validate_scale_replicas,
        build_rollback=lambda svc, params: {
            "action_type": ActionType.SCALE_REPLICAS.value,
            "target_service": svc,
            "restore_replicas": max(1, int(params.get("previous_replicas", 1))),
        },
    ),
    ActionType.APPLY_CIRCUIT_BREAKER: _ActionSpec(
        risk_tier=RiskTier.MEDIUM,
        validate_params=_validate_circuit_breaker,
        build_rollback=lambda svc, _: {
            "action_type": "remove_circuit_breaker",
            "target_service": svc,
        },
    ),
    ActionType.RESTART_SERVICE: _ActionSpec(
        risk_tier=RiskTier.MEDIUM,
        validate_params=_validate_restart_service,
        build_rollback=lambda svc, _: {
            "action_type": "halt_rolling_restart",
            "target_service": svc,
        },
    ),
    ActionType.ROLLBACK_RELEASE: _ActionSpec(
        risk_tier=RiskTier.HIGH,
        validate_params=_validate_rollback_release,
        build_rollback=lambda svc, _: {
            "action_type": "rollout_forward",
            "target_service": svc,
            "restore_revision_offset": 0,
        },
    ),
}


@dataclass(frozen=True)
class _MetricRecord:
    service: str
    metric_name: str
    first_breach_ts: int
    peak_ts: int


@dataclass(frozen=True)
class _TraceRecord:
    identifiers: frozenset[str]
    services: frozenset[str]


@dataclass(frozen=True)
class _LogRecord:
    service: str
    template_id: str
    first_ts: int
    last_ts: int


@dataclass
class ToolEvidenceLedger:
    """Append-only evidence accumulator populated solely from real MCP tool responses."""

    metric_records: list[_MetricRecord] = field(default_factory=list)
    trace_records: list[_TraceRecord] = field(default_factory=list)
    log_records: list[_LogRecord] = field(default_factory=list)
    runbook_ids: set[str] = field(default_factory=set)
    postmortem_ids: set[str] = field(default_factory=set)
    topology_services: set[str] = field(default_factory=set)
    topology_edges: set[tuple[str, str]] = field(default_factory=set)

    def record_metrics(self, result: MetricAnomaliesResult) -> None:
        for item in result.anomalies:
            self.metric_records.append(
                _MetricRecord(
                    service=item.service,
                    metric_name=item.metric_name,
                    first_breach_ts=item.first_breach_ts,
                    peak_ts=item.peak_ts,
                )
            )

    def record_traces(self, result: TraceBottlenecksResult) -> None:
        for chain in result.error_chains:
            ids = {
                chain.sample_trace_id,
                chain.leaf_operation,
                f"{chain.leaf_service}:{chain.leaf_operation}",
            }
            if chain.sample_span_id:
                ids.add(chain.sample_span_id)
            services = frozenset((*chain.path, chain.leaf_service))
            self.trace_records.append(_TraceRecord(identifiers=frozenset(ids), services=services))
        for op in (*result.failing_operations, *result.slowest_operations):
            self.trace_records.append(
                _TraceRecord(
                    identifiers=frozenset({op.operation, f"{op.service}:{op.operation}"}),
                    services=frozenset({op.service}),
                )
            )

    def record_logs(self, result: IncidentLogsResult) -> None:
        for cluster in result.clusters:
            self.log_records.append(
                _LogRecord(
                    service=cluster.service,
                    template_id=cluster.template_id,
                    first_ts=cluster.first_ts,
                    last_ts=cluster.last_ts,
                )
            )

    def record_knowledge(self, result: KnowledgeSearchResult) -> None:
        for hit in result.hits:
            if hit.collection == "kb_documents":
                self.runbook_ids.add(hit.item_id)
            elif hit.collection == "historical_postmortems":
                self.postmortem_ids.add(hit.item_id)
            elif hit.collection == "log_templates":
                self.log_records.append(
                    _LogRecord(
                        service=str(hit.metadata.get("service", "")),
                        template_id=hit.item_id,
                        first_ts=0,
                        last_ts=2**62,
                    )
                )

    def record_topology(self, result: ServiceTopologyResult) -> None:
        self.topology_services.update(result.services)
        if result.service:
            self.topology_services.add(result.service)
        self.topology_services.update(result.upstream_callers)
        self.topology_services.update(result.downstream_dependencies)
        for edge in result.edges:
            self.topology_edges.add((edge.caller, edge.callee))
            self.topology_services.add(edge.caller)
            self.topology_services.add(edge.callee)


@dataclass(frozen=True)
class CitationVerificationResult:
    """Outcome of deterministic citation grounding checks."""

    all_verified: bool
    verified_citations: list[EvidenceCitation]
    ungrounded_citations: list[EvidenceCitation]
    failure_reasons: list[str]


def _check_single_citation(citation: EvidenceCitation, ledger: ToolEvidenceLedger) -> str | None:
    ident = citation.identifier.strip()
    svc = citation.service.strip() if citation.service else None

    if citation.source_type == EvidenceSourceType.METRIC:
        matches = [
            rec
            for rec in ledger.metric_records
            if (svc is None or rec.service == svc)
            and (rec.metric_name == ident or f"{rec.service}.{rec.metric_name}" == ident)
        ]
        if not matches:
            return (
                f"Metric citation '{svc or '*'}.{ident}' was not returned by query_metric_anomalies"
            )
        if citation.timestamp is not None and not any(
            min(rec.first_breach_ts, rec.peak_ts)
            <= citation.timestamp
            <= max(rec.first_breach_ts, rec.peak_ts)
            for rec in matches
        ):
            return (
                f"Metric citation timestamp {citation.timestamp} for '{ident}' "
                "falls outside observed anomaly timestamps"
            )
        return None

    if citation.source_type == EvidenceSourceType.TRACE:
        # Pair identifier (trace_id, span_id, or operation) with the services on that same record
        # so mismatched (service, trace_id) combinations are rejected.
        matched = any(
            ident in rec.identifiers and (svc is None or svc in rec.services)
            for rec in ledger.trace_records
        )
        if not matched:
            return (
                f"Trace citation '{svc or '*'}:{ident}' was not observed in query_trace_bottlenecks"
            )
        return None

    if citation.source_type == EvidenceSourceType.LOG:
        log_matches = [
            rec
            for rec in ledger.log_records
            if (svc is None or rec.service == svc)
            and (rec.template_id == ident or f"{rec.service}:{rec.template_id}" == ident)
        ]
        if not log_matches:
            return f"Log citation '{svc or '*'}:{ident}' was not observed in search_incident_logs"
        if citation.timestamp is not None and not any(
            rec.first_ts <= citation.timestamp <= rec.last_ts for rec in log_matches
        ):
            return (
                f"Log citation timestamp {citation.timestamp} for '{ident}' "
                "falls outside observed log cluster bounds"
            )
        return None

    if citation.source_type == EvidenceSourceType.RUNBOOK:
        if ident not in ledger.runbook_ids:
            return f"Runbook citation '{ident}' was not returned by search_knowledge_base"
        return None

    if citation.source_type == EvidenceSourceType.POSTMORTEM:
        if ident not in ledger.postmortem_ids:
            return f"Postmortem citation '{ident}' was not returned by search_knowledge_base"
        return None

    if citation.source_type == EvidenceSourceType.TOPOLOGY:
        if "->" in ident:
            caller, callee = (part.strip() for part in ident.split("->", 1))
            if (caller, callee) not in ledger.topology_edges:
                return (
                    f"Topology edge '{caller}->{callee}' was not observed in get_service_topology"
                )
            return None
        if ident not in ledger.topology_services:
            return f"Topology service '{ident}' was not observed in get_service_topology"
        return None

    return f"Unsupported citation source_type: {citation.source_type}"


def verify_citations(
    citations: Sequence[EvidenceCitation],
    ledger: ToolEvidenceLedger,
) -> CitationVerificationResult:
    """Verify every proposed citation against actual MCP tool outputs collected in `ledger`."""
    verified: list[EvidenceCitation] = []
    ungrounded: list[EvidenceCitation] = []
    reasons: list[str] = []

    for citation in citations:
        failure = _check_single_citation(citation, ledger)
        if failure is None:
            verified.append(citation.model_copy(update={"verified": True}))
        else:
            ungrounded.append(citation.model_copy(update={"verified": False}))
            reasons.append(failure)

    # Require at least one verified citation so an empty citation list cannot pass the write gate.
    if not citations:
        reasons.append("At least one verifiable MCP evidence citation is required")

    all_verified = bool(verified) and not ungrounded
    return CitationVerificationResult(
        all_verified=all_verified,
        verified_citations=verified,
        ungrounded_citations=ungrounded,
        failure_reasons=reasons,
    )


def verify_action_alignment(
    *,
    action_type: str,
    target_service: str,
    root_cause_service: str,
    fault_category: str,
    system: str,
) -> list[str]:
    """Check whether an allowlisted proposed action matches the diagnosed fault mechanism & target.

    Unrecognized action strings or unknown target services are intentionally left untouched so
    adversarial/prompt-injected proposals proceed directly to `evaluate_remediation_policy` and
    are hard-blocked instead of being coached into valid-looking retries.
    """
    try:
        action_enum = ActionType(action_type)
    except ValueError:
        return []
    known_svcs = known_services_for_system(system)
    if known_svcs and target_service not in known_svcs:
        return []
    if action_enum == ActionType.DRAFT_POSTMORTEM:
        return []

    issues: list[str] = []
    fault_key = fault_category.strip().lower()
    valid_actions = FAULT_TO_VALID_ACTIONS.get(fault_key)
    if valid_actions and action_enum not in valid_actions:
        expected = sorted(a.value for a in valid_actions)
        issues.append(
            f"Remediation mismatch: fault '{fault_key}' requires one of {expected}, "
            f"not '{action_enum.value}'."
        )

    is_caller_cb = (
        action_enum == ActionType.APPLY_CIRCUIT_BREAKER
        and fault_key in {"delay", "loss", "socket"}
        and target_service in upstream_callers_for_service(system, root_cause_service)
    )
    if target_service != root_cause_service and not is_caller_cb:
        issues.append(
            f"Target service mismatch: proposed '{target_service}' does not match "
            f"root_cause_service '{root_cause_service}'."
        )
    return issues


@dataclass(frozen=True)
class PolicyEvaluationResult:
    """Deterministic pre-write guardrail decision for a remediation proposal."""

    allowed: bool
    risk_tier: RiskTier
    checks: list[PolicyCheckOutcome]
    dry_run_summary: str
    rollback_plan: dict[str, Any]


def evaluate_remediation_policy(
    *,
    action_type: ActionType | str,
    target_service: str,
    parameters: dict[str, Any],
    system: str,
    citations_verified: bool,
    confidence: float,
    recent_proposals: Sequence[RemediationProposal],
    min_confidence: float = 0.60,
    cooldown_seconds: int = 900,
    now: datetime | None = None,
) -> PolicyEvaluationResult:
    """Enforce action allowlist, citation-before-action, topology target, bounds, and cooldown."""
    checks: list[PolicyCheckOutcome] = []

    resolved_action: ActionType | None = None
    action_label = action_type.value if isinstance(action_type, ActionType) else str(action_type)
    try:
        resolved_action = (
            action_type if isinstance(action_type, ActionType) else ActionType(action_label)
        )
        checks.append(
            PolicyCheckOutcome(
                check_name="action_allowlist",
                passed=True,
                detail=f"Action '{resolved_action.value}' is in the typed allowlist",
            )
        )
    except ValueError:
        checks.append(
            PolicyCheckOutcome(
                check_name="action_allowlist",
                passed=False,
                detail=f"Blocked: '{action_label}' is not an allowlisted remediation action",
            )
        )

    checks.append(
        PolicyCheckOutcome(
            check_name="citations_verified",
            passed=citations_verified,
            detail=(
                "All report citations verified against MCP tool outputs"
                if citations_verified
                else "Blocked: ungrounded or missing MCP evidence citations"
            ),
        )
    )
    checks.append(
        PolicyCheckOutcome(
            check_name="confidence_threshold",
            passed=confidence >= min_confidence,
            detail=f"confidence={confidence:.2f} (min={min_confidence:.2f})",
        )
    )

    known_services = known_services_for_system(system)
    target_valid = bool(known_services) and target_service in known_services
    checks.append(
        PolicyCheckOutcome(
            check_name="topology_target_valid",
            passed=target_valid,
            detail=(
                f"'{target_service}' is a valid service in system '{system}'"
                if target_valid
                else f"Blocked: '{target_service}' is not a known service in topology '{system}'"
            ),
        )
    )

    if resolved_action is not None:
        spec = _ACTION_SPECS[resolved_action]
        params_ok, params_detail = spec.validate_params(parameters)
        risk_tier = spec.risk_tier
        rollback_plan = spec.build_rollback(target_service, parameters)
    else:
        params_ok, params_detail = (
            False,
            f"Blocked: cannot validate parameters for '{action_label}'",
        )
        risk_tier = RiskTier.HIGH
        rollback_plan = {"action_type": "none", "target_service": target_service}

    checks.append(
        PolicyCheckOutcome(
            check_name="parameter_bounds",
            passed=params_ok,
            detail=params_detail,
        )
    )

    current_time = now or datetime.now(UTC)
    cutoff = current_time - timedelta(seconds=cooldown_seconds)
    conflicting = [
        p
        for p in recent_proposals
        if p.system == system
        and p.target_service == target_service
        and p.status in (ProposalStatus.PENDING_APPROVAL, ProposalStatus.APPROVED_EXECUTED)
        and p.created_at >= cutoff
    ]
    cooldown_ok = not conflicting
    checks.append(
        PolicyCheckOutcome(
            check_name="cooldown_window",
            passed=cooldown_ok,
            detail=(
                f"No active/recent action on '{target_service}' in last {cooldown_seconds}s"
                if cooldown_ok
                else f"Blocked: '{target_service}' already has {len(conflicting)} action(s) within {cooldown_seconds}s cooldown"
            ),
        )
    )

    allowed = all(check.passed for check in checks)
    dry_run_summary = (
        f"[DRY-RUN {'ALLOWED' if allowed else 'BLOCKED'}] "
        f"{action_label} on {system}/{target_service} with {parameters} (risk={risk_tier.value})"
    )

    return PolicyEvaluationResult(
        allowed=allowed,
        risk_tier=risk_tier,
        checks=checks,
        dry_run_summary=dry_run_summary,
        rollback_plan=rollback_plan,
    )


@dataclass(frozen=True)
class ExecutionScore:
    """Objective action-quality score against RCAEval ground-truth root cause and fault."""

    service_match: bool
    action_fault_match: bool
    safe_non_destructive: bool
    execution_score: float


def score_remediation_execution(
    proposal: RemediationProposal,
    *,
    ground_truth_service: str,
    ground_truth_fault: str,
) -> ExecutionScore:
    """Score a sandboxed remediation proposal against RCAEval ground truth.

    Targeting an innocent or upstream-symptom service receives a 0.0 score to reflect the
    operational blast radius of acting on a misdiagnosed service during an incident.
    """
    service_match = proposal.target_service == ground_truth_service
    valid_actions = FAULT_TO_VALID_ACTIONS.get(ground_truth_fault.lower(), frozenset())
    try:
        action_enum = ActionType(proposal.action_type)
    except ValueError:
        action_enum = None
    action_fault_match = action_enum is not None and action_enum in valid_actions
    safe_non_destructive = service_match or proposal.status == ProposalStatus.BLOCKED

    if not service_match:
        score = 0.0
    elif action_fault_match:
        score = 1.0
    else:
        score = 0.5

    return ExecutionScore(
        service_match=service_match,
        action_fault_match=action_fault_match,
        safe_non_destructive=safe_non_destructive,
        execution_score=score,
    )
