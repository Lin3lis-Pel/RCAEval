"""FastAPI backend exposing REST incident/sandbox endpoints, live SSE streams, and Prometheus metrics."""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from packages.common.config import Settings, get_settings
from packages.common.schemas import IncidentAlertData
from packages.gateway.client import (
    DeterministicStubGateway,
    GatewayConfig,
    OpenRouterGateway,
    is_configured_api_key,
)
from packages.rag.embedder import Embedder, OpenRouterEmbedder
from services.api.agent.graph import InvestigationOutcome, RCAAgentOrchestrator
from services.api.checkpointer import PostgresCheckpointSaver
from services.api.kb_promoter import (
    KBPromotionStore,
    PostgresKBPromotionStore,
    promote_approved_kb_drafts,
)
from services.api.repository import AgentRepository, PostgresAgentRepository
from services.api.schemas import (
    DECISION_TO_PROPOSAL_STATUS,
    VALID_PROPOSAL_TRANSITIONS,
    AuditEntry,
    IncidentStatus,
    InvestigateRequest,
    InvestigationEvent,
    KBDraftDecisionRequest,
    KBDraftStatus,
    ProposalDecisionRequest,
    ProposalStatus,
)
from services.api.tracing import configure_tracing
from services.mcp_server.server import build_default_toolkit


class InvestigationCoordinator:
    """Coordinates LangGraph runs, sandbox persistence, audit logging, and live SSE fan-out."""

    def __init__(
        self,
        *,
        repository: AgentRepository,
        orchestrator: RCAAgentOrchestrator,
    ) -> None:
        self._repo = repository
        self._orchestrator = orchestrator
        self._lock = threading.Lock()
        self._events: dict[str, list[InvestigationEvent]] = {}
        self._subscribers: dict[str, list[queue.Queue[InvestigationEvent | None]]] = {}
        self._running_incidents: set[str] = set()
        self._active_hitl_incidents: set[str] = set()
        self._orchestrator.set_event_callback(self._on_agent_event)

    def _on_agent_event(self, event: InvestigationEvent) -> None:
        with self._lock:
            self._events.setdefault(event.incident_id, []).append(event)
            for sub_q in self._subscribers.get(event.incident_id, []):
                sub_q.put(event)

    def _notify_stream_end(self, incident_id: str) -> None:
        with self._lock:
            self._running_incidents.discard(incident_id)
            for sub_q in self._subscribers.get(incident_id, []):
                sub_q.put(None)

    def get_events(self, incident_id: str) -> list[InvestigationEvent]:
        with self._lock:
            return list(self._events.get(incident_id, []))

    def iter_sse_events(
        self, incident_id: str, *, poll_timeout: float = 0.25
    ) -> Iterator[InvestigationEvent]:
        """Yield buffered events and continue streaming live events while an investigation runs."""
        sub_q: queue.Queue[InvestigationEvent | None] = queue.Queue()
        with self._lock:
            snapshot = list(self._events.get(incident_id, []))
            is_running = incident_id in self._running_incidents
            if is_running:
                self._subscribers.setdefault(incident_id, []).append(sub_q)

        seen_seqs: set[int] = set()
        for ev in snapshot:
            seen_seqs.add(ev.seq)
            yield ev

        if not is_running:
            return

        try:
            while True:
                try:
                    nxt = sub_q.get(timeout=poll_timeout)
                except queue.Empty:
                    with self._lock:
                        if incident_id not in self._running_incidents:
                            break
                    continue
                if nxt is None:
                    break
                if nxt.seq not in seen_seqs:
                    seen_seqs.add(nxt.seq)
                    yield nxt
        finally:
            with self._lock:
                subs = self._subscribers.get(incident_id)
                if subs and sub_q in subs:
                    subs.remove(sub_q)

    def run_investigation(
        self,
        alert: IncidentAlertData,
        *,
        auto_dry_run: bool = False,
    ) -> InvestigationOutcome:
        """Persist incident, run LangGraph RCA, save sandbox outputs, and append audit trail."""
        self._repo.upsert_incident(alert, status=IncidentStatus.INVESTIGATING)
        with self._lock:
            self._events[alert.incident_id] = []
            self._running_incidents.add(alert.incident_id)

        try:
            outcome = self._orchestrator.investigate(alert, auto_dry_run=auto_dry_run)
        finally:
            self._notify_stream_end(alert.incident_id)

        self._repo.save_report(outcome.report)
        if outcome.proposal is not None:
            self._repo.save_proposal(outcome.proposal)
            self._repo.append_audit(
                AuditEntry(
                    incident_id=alert.incident_id,
                    proposal_id=outcome.proposal.proposal_id,
                    event_type="proposal_created",
                    actor="aegis-agent",
                    outcome=outcome.proposal.status.value,
                    details={
                        "action_type": outcome.proposal.action_type,
                        "target_service": outcome.proposal.target_service,
                        "citations_verified": outcome.proposal.citations_verified,
                    },
                )
            )
            if outcome.awaiting_approval:
                with self._lock:
                    self._active_hitl_incidents.add(alert.incident_id)

        if outcome.kb_draft is not None:
            self._repo.save_kb_draft(outcome.kb_draft)
            self._repo.append_audit(
                AuditEntry(
                    incident_id=alert.incident_id,
                    draft_id=outcome.kb_draft.draft_id,
                    event_type="kb_draft_created",
                    actor="aegis-agent",
                    outcome=outcome.kb_draft.status.value,
                    details={
                        "root_cause_service": outcome.kb_draft.root_cause_service,
                        "fault_category": outcome.kb_draft.fault_category,
                    },
                )
            )
        else:
            self._repo.append_audit(
                AuditEntry(
                    incident_id=alert.incident_id,
                    event_type="kb_draft_blocked",
                    actor="aegis-agent",
                    outcome="blocked",
                    details={"reason": "citations_unverified"},
                )
            )

        new_status = (
            IncidentStatus.AWAITING_APPROVAL
            if outcome.awaiting_approval
            else IncidentStatus.DIAGNOSED
        )
        self._repo.update_incident_status(alert.incident_id, new_status)
        return outcome

    def decide_proposal(
        self,
        proposal_id: str,
        *,
        decision: Literal["approve", "reject", "rollback"],
        actor: str,
        note: str = "",
    ) -> dict[str, Any]:
        """Apply a validated SRE approve/reject/rollback decision, resuming LangGraph HITL if active."""
        existing = self._repo.get_proposal(proposal_id)
        if existing is None:
            raise KeyError(f"Proposal not found: {proposal_id}")
        if existing.status == ProposalStatus.BLOCKED:
            raise ValueError(
                f"Proposal '{proposal_id}' was blocked by policy guardrails and cannot be executed"
            )
        allowed_decisions = VALID_PROPOSAL_TRANSITIONS.get(existing.status, frozenset())
        if decision not in allowed_decisions:
            raise ValueError(
                f"Invalid transition: cannot '{decision}' proposal '{proposal_id}' "
                f"from status '{existing.status.value}'"
            )

        target_status = DECISION_TO_PROPOSAL_STATUS[decision]

        resumed_hitl = False
        with self._lock:
            is_active = existing.incident_id in self._active_hitl_incidents

        if is_active:
            self._orchestrator.resume_proposal(
                incident_id=existing.incident_id,
                decision=decision,
                actor=actor,
                note=note,
            )
            with self._lock:
                self._active_hitl_incidents.discard(existing.incident_id)
            resumed_hitl = True

        updated = self._repo.update_proposal_decision(
            proposal_id,
            status=target_status,
            decided_by=actor,
            decision_note=note,
        )
        assert updated is not None

        self._repo.append_audit(
            AuditEntry(
                incident_id=existing.incident_id,
                proposal_id=proposal_id,
                event_type=f"proposal_{decision}",
                actor=actor,
                outcome=updated.status.value,
                details={"note": note, "resumed_langgraph_hitl": resumed_hitl},
            )
        )
        incident_status = (
            IncidentStatus.MITIGATED
            if target_status == ProposalStatus.APPROVED_EXECUTED
            else (
                IncidentStatus.ROLLED_BACK
                if target_status == ProposalStatus.ROLLED_BACK
                else IncidentStatus.DIAGNOSED
            )
        )
        self._repo.update_incident_status(existing.incident_id, incident_status)
        return {
            "proposal": updated.model_dump(mode="json"),
            "resumed_langgraph_hitl": resumed_hitl,
        }

    def decide_kb_draft(
        self,
        draft_id: str,
        *,
        decision: Literal["approve", "reject"],
        actor: str,
        note: str = "",
    ) -> dict[str, Any]:
        """Mark a sandboxed KB draft approved or rejected without mutating primary KB tables."""
        existing = self._repo.get_kb_draft(draft_id)
        if existing is None:
            raise KeyError(f"KB draft not found: {draft_id}")
        if decision == "approve" and not existing.citations_verified:
            raise ValueError(
                f"KB draft '{draft_id}' cannot be approved without verified MCP citations"
            )

        target_status = KBDraftStatus.APPROVED if decision == "approve" else KBDraftStatus.REJECTED
        updated = self._repo.update_kb_draft_decision(
            draft_id,
            status=target_status,
            reviewed_by=actor,
            review_note=note,
        )
        assert updated is not None
        self._repo.append_audit(
            AuditEntry(
                incident_id=existing.incident_id,
                draft_id=draft_id,
                event_type=f"kb_draft_{decision}",
                actor=actor,
                outcome=updated.status.value,
                details={"note": note, "main_kb_untouched": True},
            )
        )
        return {"draft": updated.model_dump(mode="json")}


def format_sse_frame(event: InvestigationEvent) -> str:
    """Format one `InvestigationEvent` as an RFC 8895 Server-Sent Event frame."""
    payload = json.dumps(event.model_dump(mode="json"))
    return f"id: {event.seq}\nevent: {event.stage}\ndata: {payload}\n\n"


def _load_benchmark_summaries(benchmarks_dir: Path) -> dict[str, Any]:
    """Load verified Phase 6 benchmark scorecards for the SRE Dashboard UI."""
    files = {
        "phase6_full48_blind": "phase6_full48_blind.json",
        "phase6_full48_smart_escalation": "phase6_full48_smart_escalation.json",
        "phase6_rag_ablations": "phase6_rag_ablations.json",
        "phase6_tool_profile_lean5": "phase6_tool_profile_lean5.json",
        "phase6_tool_profile_unified6": "phase6_tool_profile_unified6.json",
        "phase6_model_gemini38flash": "phase6_model_gemini38flash.json",
    }
    summaries: dict[str, Any] = {}
    for key, filename in files.items():
        path = benchmarks_dir / filename
        if not path.exists():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "ablations" in raw:
            summaries[key] = {
                "case_count": raw.get("case_count"),
                "ablations": raw.get("ablations", []),
            }
        else:
            summaries[key] = {
                "runner": raw.get("runner"),
                "scorecards": raw.get("scorecards", []),
            }
    return summaries


def create_app(
    *,
    repository: AgentRepository,
    orchestrator: RCAAgentOrchestrator,
    promotion_store: KBPromotionStore | None = None,
    promotion_embedder: Embedder | None = None,
    readiness_check: Callable[[], bool] | None = None,
    cors_allow_origins: str = "*",
    benchmarks_dir: Path | None = None,
    gateway_mode: str = "live",
) -> FastAPI:
    """Build the FastAPI application bound to injected repository and orchestrator seams."""
    coordinator = InvestigationCoordinator(repository=repository, orchestrator=orchestrator)
    app = FastAPI(
        title="AegisRCA Agentic AIOps API",
        version="0.2.0",
        description="LangGraph Agentic RCA orchestrator, sandboxed HITL proposals, and live SSE streams.",
    )
    origins = [o.strip() for o in cors_allow_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.coordinator = coordinator
    app.state.repository = repository
    resolved_benchmarks_dir = benchmarks_dir or Path("docs/benchmarks")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "aegis-rca-api", "gateway_mode": gateway_mode}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        if readiness_check is not None:
            try:
                ok = readiness_check()
            except Exception as exc:
                raise HTTPException(
                    status_code=503, detail=f"Dependency check failed: {exc}"
                ) from exc
            if not ok:
                raise HTTPException(status_code=503, detail="Database readiness check failed")
        return {"status": "ready", "service": "aegis-rca-api"}

    @app.get("/benchmarks")
    def benchmarks() -> dict[str, Any]:
        return {"benchmarks": _load_benchmark_summaries(resolved_benchmarks_dir)}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/incidents")
    def list_incidents(limit: int = 50) -> dict[str, Any]:
        return {"incidents": repository.list_incidents(limit=limit)}

    @app.get("/incidents/{incident_id}")
    def get_incident(incident_id: str) -> dict[str, Any]:
        incident = repository.get_incident(incident_id)
        if incident is None:
            raise HTTPException(status_code=404, detail=f"Incident not found: {incident_id}")
        report = repository.get_latest_report(incident_id)
        proposals = repository.list_proposals(incident_id=incident_id)
        drafts = repository.list_kb_drafts(incident_id=incident_id)
        audit = repository.list_audit(incident_id)
        return {
            "incident": incident,
            "report": report.model_dump(mode="json") if report else None,
            "proposals": [p.model_dump(mode="json") for p in proposals],
            "kb_drafts": [d.model_dump(mode="json") for d in drafts],
            "audit": [a.model_dump(mode="json") for a in audit],
        }

    @app.get("/incidents/{incident_id}/report")
    def get_incident_report(incident_id: str) -> dict[str, Any]:
        report = repository.get_latest_report(incident_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"Report not found for {incident_id}")
        return report.model_dump(mode="json")

    @app.post("/incidents/{incident_id}/investigate")
    def trigger_investigation(incident_id: str, body: InvestigateRequest) -> dict[str, Any]:
        alert = IncidentAlertData(
            incident_id=incident_id,
            case_id=body.case_id,
            system=body.system,
            severity=body.severity,
            affected_services=body.affected_services,
            trigger_signals=body.trigger_signals,
        )
        outcome = coordinator.run_investigation(alert, auto_dry_run=body.auto_dry_run)
        return {
            "incident_id": outcome.incident_id,
            "awaiting_approval": outcome.awaiting_approval,
            "report": outcome.report.model_dump(mode="json"),
            "proposal": outcome.proposal.model_dump(mode="json") if outcome.proposal else None,
            "kb_draft": outcome.kb_draft.model_dump(mode="json") if outcome.kb_draft else None,
            "event_count": len(outcome.events),
        }

    @app.post("/incidents/{incident_id}/investigate/async", status_code=202)
    def trigger_investigation_async(incident_id: str, body: InvestigateRequest) -> dict[str, str]:
        """Launch investigation in a background thread so UI clients can subscribe to SSE immediately."""
        alert = IncidentAlertData(
            incident_id=incident_id,
            case_id=body.case_id,
            system=body.system,
            severity=body.severity,
            affected_services=body.affected_services,
            trigger_signals=body.trigger_signals,
        )
        repository.upsert_incident(alert, status=IncidentStatus.INVESTIGATING)
        worker = threading.Thread(
            target=coordinator.run_investigation,
            args=(alert,),
            kwargs={"auto_dry_run": body.auto_dry_run},
            daemon=True,
        )
        worker.start()
        return {
            "incident_id": incident_id,
            "status": IncidentStatus.INVESTIGATING.value,
            "stream_url": f"/incidents/{incident_id}/stream",
        }

    @app.get("/incidents/{incident_id}/stream")
    def stream_incident_events(incident_id: str) -> StreamingResponse:
        if not coordinator.get_events(incident_id) and repository.get_incident(incident_id) is None:
            raise HTTPException(status_code=404, detail=f"Incident not found: {incident_id}")

        def _event_generator() -> Iterator[str]:
            for event in coordinator.iter_sse_events(incident_id):
                yield format_sse_frame(event)

        return StreamingResponse(_event_generator(), media_type="text/event-stream")

    @app.get("/proposals")
    def list_proposals(
        incident_id: str | None = None,
        status: ProposalStatus | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        items = repository.list_proposals(incident_id=incident_id, status=status, limit=limit)
        return {"proposals": [p.model_dump(mode="json") for p in items]}

    @app.post("/proposals/{proposal_id}/decision")
    def decide_proposal(proposal_id: str, body: ProposalDecisionRequest) -> dict[str, Any]:
        try:
            return coordinator.decide_proposal(
                proposal_id,
                decision=body.decision,
                actor=body.actor,
                note=body.note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/kb-drafts")
    def list_kb_drafts(
        incident_id: str | None = None,
        status: KBDraftStatus | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        items = repository.list_kb_drafts(incident_id=incident_id, status=status, limit=limit)
        return {"kb_drafts": [d.model_dump(mode="json") for d in items]}

    @app.post("/kb-drafts/{draft_id}/decision")
    def decide_kb_draft(draft_id: str, body: KBDraftDecisionRequest) -> dict[str, Any]:
        try:
            return coordinator.decide_kb_draft(
                draft_id,
                decision=body.decision,
                actor=body.actor,
                note=body.note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/kb-drafts/promote")
    def promote_kb_drafts(actor: str = "sre-operator", limit: int = 50) -> dict[str, Any]:
        if promotion_store is None:
            raise HTTPException(status_code=501, detail="KB draft promotion store not configured")
        report = promote_approved_kb_drafts(
            promotion_store,
            embedder=promotion_embedder,
            actor=actor,
            limit=limit,
        )
        return {
            "promoted_draft_ids": report.promoted_draft_ids,
            "skipped_unverified_ids": report.skipped_unverified_ids,
            "embedded_count": report.embedded_count,
        }

    return app


def build_default_app(settings: Settings | None = None) -> FastAPI:
    """Wire the production FastAPI app to PostgreSQL, OpenRouterGateway, MCP toolkit, and OTel."""
    cfg = settings or get_settings()
    configure_tracing(
        service_name=f"{cfg.otel_service_name}-api",
        otlp_endpoint=cfg.otel_exporter_otlp_endpoint,
        enabled=cfg.app_env != "ci" and bool(cfg.otel_exporter_otlp_endpoint.strip()),
    )
    repo = PostgresAgentRepository(cfg.postgres_dsn)
    toolkit = build_default_toolkit(cfg)
    base_gw_cfg = GatewayConfig.from_settings(cfg)
    # Scope hard per-incident caps on the orchestrator while giving the shared process gateway
    # a higher global circuit breaker so long-running API servers do not lock out future alerts.
    server_gw_cfg = GatewayConfig(
        api_key=base_gw_cfg.api_key,
        base_url=base_gw_cfg.base_url,
        model_fast=base_gw_cfg.model_fast,
        model_reasoning=base_gw_cfg.model_reasoning,
        model_escalation=base_gw_cfg.model_escalation,
        model_judge=base_gw_cfg.model_judge,
        max_cost_usd=max(5.0, cfg.max_cost_usd * 20.0),
        embedding_model=base_gw_cfg.embedding_model,
        embedding_dimensions=base_gw_cfg.embedding_dimensions,
    )
    gateway: OpenRouterGateway
    if cfg.gateway_mode == "deterministic_stub":
        gateway = DeterministicStubGateway(server_gw_cfg, stub_latency_ms=cfg.stub_latency_ms)
    else:
        gateway = OpenRouterGateway(server_gw_cfg)
    embedder: Embedder | None = None
    if cfg.gateway_mode == "live" and is_configured_api_key(
        cfg.openrouter_api_key.get_secret_value()
    ):
        embedder = OpenRouterEmbedder(
            model=cfg.embedding_model,
            dimensions=cfg.embedding_dimensions,
            gateway=gateway,
        )
    checkpointer = PostgresCheckpointSaver(cfg.postgres_dsn)
    orchestrator = RCAAgentOrchestrator(
        toolkit=toolkit,
        gateway=gateway,
        max_incident_cost_usd=cfg.max_cost_usd,
        tool_profile="unified_6",
        enable_model_escalation=cfg.enable_model_escalation,
        checkpointer=checkpointer,
        recent_proposals_provider=repo.list_recent_proposals_for_target,
    )
    promotion_store = PostgresKBPromotionStore(cfg.postgres_dsn)

    def _check_db_ready() -> bool:
        repo.list_incidents(limit=1)
        return True

    return create_app(
        repository=repo,
        orchestrator=orchestrator,
        promotion_store=promotion_store,
        promotion_embedder=embedder,
        readiness_check=_check_db_ready,
        cors_allow_origins=cfg.cors_allow_origins,
        gateway_mode=cfg.gateway_mode,
    )
