"""Domain schemas for Phase 5 LangGraph RCA reports, sandboxed proposals, and SSE events."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class IncidentStatus(StrEnum):
    """Lifecycle states for tracked incidents in PostgreSQL `incidents`."""

    OPEN = "OPEN"
    INVESTIGATING = "INVESTIGATING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    DIAGNOSED = "DIAGNOSED"
    MITIGATED = "MITIGATED"
    ROLLED_BACK = "ROLLED_BACK"


class EvidenceSourceType(StrEnum):
    """Verifiable telemetry or knowledge-base source backing an RCA citation."""

    METRIC = "metric"
    TRACE = "trace"
    LOG = "log"
    RUNBOOK = "runbook"
    POSTMORTEM = "postmortem"
    TOPOLOGY = "topology"


class EvidenceCitation(BaseModel):
    """Single claim-level evidence pointer verified against actual MCP tool outputs."""

    source_type: EvidenceSourceType
    service: str | None = None
    identifier: str = Field(min_length=1)
    timestamp: int | None = None
    snippet: str = Field(default="", max_length=500)
    verified: bool = False


class TimelineEvent(BaseModel):
    """Chronological incident milestone derived from grounded MCP evidence."""

    timestamp: int | None = None
    service: str = Field(min_length=1)
    source: EvidenceSourceType
    description: str = Field(min_length=1, max_length=500)


class RankedCandidate(BaseModel):
    """Candidate root-cause service with normalized confidence and concise rationale."""

    service: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(default="", max_length=500)


class TelemetryUsage(BaseModel):
    """Execution accounting metrics captured per investigation run."""

    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    models_used: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    tool_calls: int = Field(default=0, ge=0)
    iterations: int = Field(default=0, ge=0)


class RCAReport(BaseModel):
    """Structured Root Cause Analysis report persisted to PostgreSQL `rca_reports`."""

    report_id: str = Field(default_factory=lambda: str(uuid4()))
    incident_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    system: str = Field(min_length=1)
    root_cause_service: str = Field(min_length=1)
    fault_category: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    ranked_candidates: list[RankedCandidate] = Field(default_factory=list)
    summary: str = Field(default="")
    timeline: list[TimelineEvent] = Field(default_factory=list)
    evidence_citations: list[EvidenceCitation] = Field(default_factory=list)
    remediation_steps: list[str] = Field(default_factory=list)
    citations_verified: bool = False
    telemetry_usage: TelemetryUsage = Field(default_factory=TelemetryUsage)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ActionType(StrEnum):
    """Strictly allowlisted remediation & staging actions (no raw SQL or shell execution)."""

    DRAFT_POSTMORTEM = "draft_postmortem"
    SCALE_REPLICAS = "scale_replicas"
    RESTART_SERVICE = "restart_service"
    ROLLBACK_RELEASE = "rollback_release"
    APPLY_CIRCUIT_BREAKER = "apply_circuit_breaker"


class RiskTier(StrEnum):
    """Blast-radius classification governing approval and rollback expectations."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ProposalStatus(StrEnum):
    """Lifecycle states for sandboxed remediation proposals."""

    PENDING_APPROVAL = "pending_approval"
    APPROVED_EXECUTED = "approved_executed"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"
    BLOCKED = "blocked"


DECISION_TO_PROPOSAL_STATUS: dict[Literal["approve", "reject", "rollback"], ProposalStatus] = {
    "approve": ProposalStatus.APPROVED_EXECUTED,
    "reject": ProposalStatus.REJECTED,
    "rollback": ProposalStatus.ROLLED_BACK,
}

# Enforce valid HITL lifecycle transitions so rejected/blocked actions cannot execute and
# unexecuted proposals cannot be rolled back.
VALID_PROPOSAL_TRANSITIONS: dict[
    ProposalStatus, frozenset[Literal["approve", "reject", "rollback"]]
] = {
    ProposalStatus.PENDING_APPROVAL: frozenset({"approve", "reject"}),
    ProposalStatus.APPROVED_EXECUTED: frozenset({"rollback"}),
    ProposalStatus.REJECTED: frozenset(),
    ProposalStatus.ROLLED_BACK: frozenset(),
    ProposalStatus.BLOCKED: frozenset(),
}


class PolicyCheckOutcome(BaseModel):
    """Result of one deterministic guardrail rule evaluated prior to any write."""

    check_name: str
    passed: bool
    detail: str


class RemediationProposal(BaseModel):
    """Typed, policy-checked remediation proposal stored strictly in the action sandbox."""

    proposal_id: str = Field(default_factory=lambda: str(uuid4()))
    incident_id: str = Field(min_length=1)
    report_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    system: str = Field(min_length=1)
    action_type: str = Field(min_length=1)
    target_service: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    risk_tier: RiskTier = RiskTier.MEDIUM
    status: ProposalStatus = ProposalStatus.PENDING_APPROVAL
    citations_verified: bool = False
    policy_checks: list[PolicyCheckOutcome] = Field(default_factory=list)
    dry_run_summary: str = ""
    rollback_plan: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    decided_by: str | None = None
    decision_note: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    decided_at: datetime | None = None


class KBDraftStatus(StrEnum):
    """Review lifecycle for agent-authored KB postmortem drafts."""

    DRAFT = "draft"
    APPROVED = "approved"
    REJECTED = "rejected"


class KBStagingDraft(BaseModel):
    """Sandboxed postmortem draft isolated from primary RAG tables until human review."""

    draft_id: str = Field(default_factory=lambda: str(uuid4()))
    incident_id: str = Field(min_length=1)
    report_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    system: str = Field(min_length=1)
    root_cause_service: str = Field(min_length=1)
    fault_category: str = Field(min_length=1)
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    remediation_steps: list[str] = Field(default_factory=list)
    citations_verified: bool = False
    status: KBDraftStatus = KBDraftStatus.DRAFT
    reviewed_by: str | None = None
    review_note: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    reviewed_at: datetime | None = None


class AuditEntry(BaseModel):
    """Immutable append-only guardrail and HITL audit log record."""

    incident_id: str
    proposal_id: str | None = None
    draft_id: str | None = None
    event_type: str
    actor: str
    outcome: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class InvestigationEvent(BaseModel):
    """Structured progress frame streamed to clients over FastAPI SSE."""

    seq: int = Field(ge=0)
    incident_id: str
    stage: str
    message: str
    model_tier: str | None = None
    tool_name: str | None = None
    cost_usd: float = Field(default=0.0, ge=0.0)
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class InvestigateRequest(BaseModel):
    """API request payload to launch an agentic investigation for an incident."""

    case_id: str = Field(min_length=1)
    system: str = Field(min_length=1)
    affected_services: list[str] = Field(min_length=1)
    trigger_signals: list[str] = Field(default_factory=lambda: ["manual_trigger"])
    severity: str = "high"
    auto_dry_run: bool = False


class ProposalDecisionRequest(BaseModel):
    """Human-in-the-loop approval, rejection, or rollback command for a remediation proposal."""

    decision: Literal["approve", "reject", "rollback"]
    actor: str = Field(min_length=1)
    note: str = Field(default="", max_length=500)


class KBDraftDecisionRequest(BaseModel):
    """Human review decision for a staged KB postmortem draft."""

    decision: Literal["approve", "reject"]
    actor: str = Field(min_length=1)
    note: str = Field(default="", max_length=500)
