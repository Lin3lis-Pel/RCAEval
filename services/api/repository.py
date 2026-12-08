"""Persistence seam for incidents, RCA reports, sandboxed proposals, KB drafts, and audit logs.

Strict architectural invariant: this repository NEVER mutates primary knowledge-base or
baseline tables (`service_baselines`, `historical_postmortems`, `kb_documents`, `log_templates`).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Protocol

import psycopg

from packages.common.schemas import CloudEventAlert, IncidentAlertData
from services.api.schemas import (
    AuditEntry,
    KBDraftStatus,
    KBStagingDraft,
    ProposalStatus,
    RCAReport,
    RemediationProposal,
)


class AgentRepository(Protocol):
    """Persistence contract separating FastAPI/agent state from PostgreSQL connections."""

    def upsert_incident(self, alert: IncidentAlertData, *, status: str = "OPEN") -> None: ...

    def update_incident_status(self, incident_id: str, status: str) -> None: ...

    def get_incident(self, incident_id: str) -> dict[str, Any] | None: ...

    def list_incidents(self, *, limit: int = 50) -> list[dict[str, Any]]: ...

    def save_report(self, report: RCAReport) -> None: ...

    def get_latest_report(self, incident_id: str) -> RCAReport | None: ...

    def save_proposal(self, proposal: RemediationProposal) -> None: ...

    def get_proposal(self, proposal_id: str) -> RemediationProposal | None: ...

    def list_proposals(
        self,
        *,
        incident_id: str | None = None,
        status: ProposalStatus | None = None,
        limit: int = 50,
    ) -> list[RemediationProposal]: ...

    def list_recent_proposals_for_target(
        self, system: str, target_service: str, *, limit: int = 20
    ) -> list[RemediationProposal]: ...

    def update_proposal_decision(
        self,
        proposal_id: str,
        *,
        status: ProposalStatus,
        decided_by: str,
        decision_note: str,
    ) -> RemediationProposal | None: ...

    def save_kb_draft(self, draft: KBStagingDraft) -> None: ...

    def get_kb_draft(self, draft_id: str) -> KBStagingDraft | None: ...

    def list_kb_drafts(
        self,
        *,
        incident_id: str | None = None,
        status: KBDraftStatus | None = None,
        limit: int = 50,
    ) -> list[KBStagingDraft]: ...

    def update_kb_draft_decision(
        self,
        draft_id: str,
        *,
        status: KBDraftStatus,
        reviewed_by: str,
        review_note: str,
    ) -> KBStagingDraft | None: ...

    def append_audit(self, entry: AuditEntry) -> None: ...

    def list_audit(self, incident_id: str, *, limit: int = 100) -> list[AuditEntry]: ...


class InMemoryAgentRepository:
    """Fast deterministic in-memory store for unit tests."""

    def __init__(self) -> None:
        self._incidents: dict[str, dict[str, Any]] = {}
        self._reports: dict[str, list[RCAReport]] = {}
        self._proposals: dict[str, RemediationProposal] = {}
        self._kb_drafts: dict[str, KBStagingDraft] = {}
        self._audits: list[AuditEntry] = []

    def upsert_incident(self, alert: IncidentAlertData, *, status: str = "OPEN") -> None:
        existing = self._incidents.get(alert.incident_id)
        if existing is not None:
            return
        cloudevent = CloudEventAlert(data=alert).model_dump(mode="json")
        self._incidents[alert.incident_id] = {
            "incident_id": alert.incident_id,
            "case_id": alert.case_id,
            "system": alert.system,
            "status": status,
            "severity": alert.severity,
            "detected_at": alert.detected_at.isoformat(),
            "affected_services": list(alert.affected_services),
            "trigger_signals": list(alert.trigger_signals),
            "cloudevent": cloudevent,
            "created_at": datetime.now(UTC).isoformat(),
        }

    def update_incident_status(self, incident_id: str, status: str) -> None:
        if incident_id in self._incidents:
            self._incidents[incident_id]["status"] = status

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        row = self._incidents.get(incident_id)
        return dict(row) if row is not None else None

    def list_incidents(self, *, limit: int = 50) -> list[dict[str, Any]]:
        rows = list(self._incidents.values())
        rows.sort(key=lambda r: str(r["created_at"]), reverse=True)
        return rows[:limit]

    def save_report(self, report: RCAReport) -> None:
        self._reports.setdefault(report.incident_id, []).append(report)

    def get_latest_report(self, incident_id: str) -> RCAReport | None:
        items = self._reports.get(incident_id, [])
        return items[-1] if items else None

    def save_proposal(self, proposal: RemediationProposal) -> None:
        self._proposals[proposal.proposal_id] = proposal

    def get_proposal(self, proposal_id: str) -> RemediationProposal | None:
        return self._proposals.get(proposal_id)

    def list_proposals(
        self,
        *,
        incident_id: str | None = None,
        status: ProposalStatus | None = None,
        limit: int = 50,
    ) -> list[RemediationProposal]:
        items = list(self._proposals.values())
        if incident_id is not None:
            items = [p for p in items if p.incident_id == incident_id]
        if status is not None:
            items = [p for p in items if p.status == status]
        items.sort(key=lambda p: p.created_at, reverse=True)
        return items[:limit]

    def list_recent_proposals_for_target(
        self, system: str, target_service: str, *, limit: int = 20
    ) -> list[RemediationProposal]:
        items = [
            p
            for p in self._proposals.values()
            if p.system == system and p.target_service == target_service
        ]
        items.sort(key=lambda p: p.created_at, reverse=True)
        return items[:limit]

    def update_proposal_decision(
        self,
        proposal_id: str,
        *,
        status: ProposalStatus,
        decided_by: str,
        decision_note: str,
    ) -> RemediationProposal | None:
        existing = self._proposals.get(proposal_id)
        if existing is None:
            return None
        updated = existing.model_copy(
            update={
                "status": status,
                "decided_by": decided_by,
                "decision_note": decision_note,
                "decided_at": datetime.now(UTC),
            }
        )
        self._proposals[proposal_id] = updated
        return updated

    def save_kb_draft(self, draft: KBStagingDraft) -> None:
        self._kb_drafts[draft.draft_id] = draft

    def get_kb_draft(self, draft_id: str) -> KBStagingDraft | None:
        return self._kb_drafts.get(draft_id)

    def list_kb_drafts(
        self,
        *,
        incident_id: str | None = None,
        status: KBDraftStatus | None = None,
        limit: int = 50,
    ) -> list[KBStagingDraft]:
        items = list(self._kb_drafts.values())
        if incident_id is not None:
            items = [d for d in items if d.incident_id == incident_id]
        if status is not None:
            items = [d for d in items if d.status == status]
        items.sort(key=lambda d: d.created_at, reverse=True)
        return items[:limit]

    def update_kb_draft_decision(
        self,
        draft_id: str,
        *,
        status: KBDraftStatus,
        reviewed_by: str,
        review_note: str,
    ) -> KBStagingDraft | None:
        existing = self._kb_drafts.get(draft_id)
        if existing is None:
            return None
        updated = existing.model_copy(
            update={
                "status": status,
                "reviewed_by": reviewed_by,
                "review_note": review_note,
                "reviewed_at": datetime.now(UTC),
            }
        )
        self._kb_drafts[draft_id] = updated
        return updated

    def append_audit(self, entry: AuditEntry) -> None:
        self._audits.append(entry)

    def list_audit(self, incident_id: str, *, limit: int = 100) -> list[AuditEntry]:
        items = [a for a in self._audits if a.incident_id == incident_id]
        return list(reversed(items))[:limit]


class PostgresAgentRepository:
    """Parameterized PostgreSQL repository writing strictly to incident & sandbox tables."""

    def __init__(self, dsn: str, *, connect_timeout: int = 5) -> None:
        self._dsn = dsn
        self._connect_timeout = connect_timeout

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self._dsn, connect_timeout=self._connect_timeout)

    def upsert_incident(self, alert: IncidentAlertData, *, status: str = "OPEN") -> None:
        cloudevent_json = json.dumps(CloudEventAlert(data=alert).model_dump(mode="json"))
        sql = """
        INSERT INTO incidents (
            incident_id, case_id, system, status, severity,
            detected_at, affected_services, trigger_signals, cloudevent
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
        ON CONFLICT (incident_id) DO NOTHING
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    alert.incident_id,
                    alert.case_id,
                    alert.system,
                    status,
                    alert.severity,
                    alert.detected_at,
                    list(alert.affected_services),
                    list(alert.trigger_signals),
                    cloudevent_json,
                ),
            )

    def update_incident_status(self, incident_id: str, status: str) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE incidents SET status = %s WHERE incident_id = %s",
                (status, incident_id),
            )

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        sql = """
        SELECT incident_id, case_id, system, status, severity,
               detected_at, affected_services, trigger_signals, cloudevent, created_at
        FROM incidents
        WHERE incident_id = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (incident_id,))
            row = cur.fetchone()
        if row is None:
            return None
        return {
            "incident_id": row[0],
            "case_id": row[1],
            "system": row[2],
            "status": row[3],
            "severity": row[4],
            "detected_at": row[5].isoformat() if hasattr(row[5], "isoformat") else str(row[5]),
            "affected_services": list(row[6] or []),
            "trigger_signals": list(row[7] or []),
            "cloudevent": row[8],
            "created_at": row[9].isoformat() if hasattr(row[9], "isoformat") else str(row[9]),
        }

    def list_incidents(self, *, limit: int = 50) -> list[dict[str, Any]]:
        sql = """
        SELECT incident_id, case_id, system, status, severity,
               detected_at, affected_services, trigger_signals, cloudevent, created_at
        FROM incidents
        ORDER BY created_at DESC
        LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (limit,))
            rows = cur.fetchall()
        return [
            {
                "incident_id": r[0],
                "case_id": r[1],
                "system": r[2],
                "status": r[3],
                "severity": r[4],
                "detected_at": r[5].isoformat() if hasattr(r[5], "isoformat") else str(r[5]),
                "affected_services": list(r[6] or []),
                "trigger_signals": list(r[7] or []),
                "cloudevent": r[8],
                "created_at": r[9].isoformat() if hasattr(r[9], "isoformat") else str(r[9]),
            }
            for r in rows
        ]

    def save_report(self, report: RCAReport) -> None:
        sql = """
        INSERT INTO rca_reports (
            report_id, incident_id, case_id, root_cause_service, fault_category,
            confidence, ranked_candidates, report_payload, models_used,
            total_tokens, cost_usd, latency_ms, created_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s)
        ON CONFLICT (report_id) DO NOTHING
        """
        payload = report.model_dump(mode="json")
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    report.report_id,
                    report.incident_id,
                    report.case_id,
                    report.root_cause_service,
                    report.fault_category,
                    report.confidence,
                    json.dumps(payload["ranked_candidates"]),
                    json.dumps(payload),
                    list(report.telemetry_usage.models_used),
                    report.telemetry_usage.total_tokens,
                    report.telemetry_usage.cost_usd,
                    report.telemetry_usage.latency_ms,
                    report.created_at,
                ),
            )

    def get_latest_report(self, incident_id: str) -> RCAReport | None:
        sql = """
        SELECT report_payload
        FROM rca_reports
        WHERE incident_id = %s
        ORDER BY created_at DESC
        LIMIT 1
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (incident_id,))
            row = cur.fetchone()
        if row is None:
            return None
        return RCAReport.model_validate(row[0])

    @staticmethod
    def _row_to_proposal(row: tuple[Any, ...]) -> RemediationProposal:
        return RemediationProposal.model_validate(
            {
                "proposal_id": row[0],
                "incident_id": row[1],
                "report_id": row[2],
                "case_id": row[3],
                "system": row[4],
                "action_type": row[5],
                "target_service": row[6],
                "parameters": row[7] or {},
                "risk_tier": row[8],
                "status": row[9],
                "citations_verified": bool(row[10]),
                "policy_checks": row[11] or [],
                "dry_run_summary": row[12] or "",
                "rollback_plan": row[13] or {},
                "rationale": row[14] or "",
                "decided_by": row[15],
                "decision_note": row[16],
                "created_at": row[17],
                "decided_at": row[18],
            }
        )

    def save_proposal(self, proposal: RemediationProposal) -> None:
        sql = """
        INSERT INTO remediation_proposals (
            proposal_id, incident_id, report_id, case_id, system,
            action_type, target_service, parameters, risk_tier, status,
            citations_verified, policy_checks, dry_run_summary, rollback_plan,
            rationale, decided_by, decision_note, created_at, decided_at
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s::jsonb, %s, %s,
            %s, %s::jsonb, %s, %s::jsonb,
            %s, %s, %s, %s, %s
        )
        ON CONFLICT (proposal_id) DO UPDATE SET
            status = EXCLUDED.status,
            decided_by = EXCLUDED.decided_by,
            decision_note = EXCLUDED.decision_note,
            decided_at = EXCLUDED.decided_at
        """
        payload = proposal.model_dump(mode="json")
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    proposal.proposal_id,
                    proposal.incident_id,
                    proposal.report_id,
                    proposal.case_id,
                    proposal.system,
                    proposal.action_type.value,
                    proposal.target_service,
                    json.dumps(payload["parameters"]),
                    proposal.risk_tier.value,
                    proposal.status.value,
                    proposal.citations_verified,
                    json.dumps(payload["policy_checks"]),
                    proposal.dry_run_summary,
                    json.dumps(payload["rollback_plan"]),
                    proposal.rationale,
                    proposal.decided_by,
                    proposal.decision_note,
                    proposal.created_at,
                    proposal.decided_at,
                ),
            )

    def get_proposal(self, proposal_id: str) -> RemediationProposal | None:
        sql = """
        SELECT proposal_id, incident_id, report_id, case_id, system,
               action_type, target_service, parameters, risk_tier, status,
               citations_verified, policy_checks, dry_run_summary, rollback_plan,
               rationale, decided_by, decision_note, created_at, decided_at
        FROM remediation_proposals
        WHERE proposal_id = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (proposal_id,))
            row = cur.fetchone()
        return self._row_to_proposal(row) if row is not None else None

    def list_proposals(
        self,
        *,
        incident_id: str | None = None,
        status: ProposalStatus | None = None,
        limit: int = 50,
    ) -> list[RemediationProposal]:
        clauses: list[str] = []
        params: list[Any] = []
        if incident_id is not None:
            clauses.append("incident_id = %s")
            params.append(incident_id)
        if status is not None:
            clauses.append("status = %s")
            params.append(status.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
        SELECT proposal_id, incident_id, report_id, case_id, system,
               action_type, target_service, parameters, risk_tier, status,
               citations_verified, policy_checks, dry_run_summary, rollback_plan,
               rationale, decided_by, decision_note, created_at, decided_at
        FROM remediation_proposals
        {where_sql}
        ORDER BY created_at DESC
        LIMIT %s
        """
        params.append(limit)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [self._row_to_proposal(r) for r in rows]

    def list_recent_proposals_for_target(
        self, system: str, target_service: str, *, limit: int = 20
    ) -> list[RemediationProposal]:
        sql = """
        SELECT proposal_id, incident_id, report_id, case_id, system,
               action_type, target_service, parameters, risk_tier, status,
               citations_verified, policy_checks, dry_run_summary, rollback_plan,
               rationale, decided_by, decision_note, created_at, decided_at
        FROM remediation_proposals
        WHERE system = %s AND target_service = %s
        ORDER BY created_at DESC
        LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (system, target_service, limit))
            rows = cur.fetchall()
        return [self._row_to_proposal(r) for r in rows]

    def update_proposal_decision(
        self,
        proposal_id: str,
        *,
        status: ProposalStatus,
        decided_by: str,
        decision_note: str,
    ) -> RemediationProposal | None:
        now = datetime.now(UTC)
        sql = """
        UPDATE remediation_proposals
        SET status = %s, decided_by = %s, decision_note = %s, decided_at = %s
        WHERE proposal_id = %s
        RETURNING proposal_id, incident_id, report_id, case_id, system,
                  action_type, target_service, parameters, risk_tier, status,
                  citations_verified, policy_checks, dry_run_summary, rollback_plan,
                  rationale, decided_by, decision_note, created_at, decided_at
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (status.value, decided_by, decision_note, now, proposal_id))
            row = cur.fetchone()
        return self._row_to_proposal(row) if row is not None else None

    @staticmethod
    def _row_to_draft(row: tuple[Any, ...]) -> KBStagingDraft:
        return KBStagingDraft.model_validate(
            {
                "draft_id": row[0],
                "incident_id": row[1],
                "report_id": row[2],
                "case_id": row[3],
                "system": row[4],
                "root_cause_service": row[5],
                "fault_category": row[6],
                "title": row[7],
                "summary": row[8],
                "remediation_steps": row[9] or [],
                "citations_verified": bool(row[10]),
                "status": row[11],
                "reviewed_by": row[12],
                "review_note": row[13],
                "created_at": row[14],
                "reviewed_at": row[15],
            }
        )

    def save_kb_draft(self, draft: KBStagingDraft) -> None:
        sql = """
        INSERT INTO kb_staging_drafts (
            draft_id, incident_id, report_id, case_id, system,
            root_cause_service, fault_category, title, summary,
            remediation_steps, citations_verified, status,
            reviewed_by, review_note, created_at, reviewed_at
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s::jsonb, %s, %s,
            %s, %s, %s, %s
        )
        ON CONFLICT (draft_id) DO UPDATE SET
            status = EXCLUDED.status,
            reviewed_by = EXCLUDED.reviewed_by,
            review_note = EXCLUDED.review_note,
            reviewed_at = EXCLUDED.reviewed_at
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    draft.draft_id,
                    draft.incident_id,
                    draft.report_id,
                    draft.case_id,
                    draft.system,
                    draft.root_cause_service,
                    draft.fault_category,
                    draft.title,
                    draft.summary,
                    json.dumps(draft.remediation_steps),
                    draft.citations_verified,
                    draft.status.value,
                    draft.reviewed_by,
                    draft.review_note,
                    draft.created_at,
                    draft.reviewed_at,
                ),
            )

    def get_kb_draft(self, draft_id: str) -> KBStagingDraft | None:
        sql = """
        SELECT draft_id, incident_id, report_id, case_id, system,
               root_cause_service, fault_category, title, summary,
               remediation_steps, citations_verified, status,
               reviewed_by, review_note, created_at, reviewed_at
        FROM kb_staging_drafts
        WHERE draft_id = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (draft_id,))
            row = cur.fetchone()
        return self._row_to_draft(row) if row is not None else None

    def list_kb_drafts(
        self,
        *,
        incident_id: str | None = None,
        status: KBDraftStatus | None = None,
        limit: int = 50,
    ) -> list[KBStagingDraft]:
        clauses: list[str] = []
        params: list[Any] = []
        if incident_id is not None:
            clauses.append("incident_id = %s")
            params.append(incident_id)
        if status is not None:
            clauses.append("status = %s")
            params.append(status.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
        SELECT draft_id, incident_id, report_id, case_id, system,
               root_cause_service, fault_category, title, summary,
               remediation_steps, citations_verified, status,
               reviewed_by, review_note, created_at, reviewed_at
        FROM kb_staging_drafts
        {where_sql}
        ORDER BY created_at DESC
        LIMIT %s
        """
        params.append(limit)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [self._row_to_draft(r) for r in rows]

    def update_kb_draft_decision(
        self,
        draft_id: str,
        *,
        status: KBDraftStatus,
        reviewed_by: str,
        review_note: str,
    ) -> KBStagingDraft | None:
        now = datetime.now(UTC)
        sql = """
        UPDATE kb_staging_drafts
        SET status = %s, reviewed_by = %s, review_note = %s, reviewed_at = %s
        WHERE draft_id = %s
        RETURNING draft_id, incident_id, report_id, case_id, system,
                  root_cause_service, fault_category, title, summary,
                  remediation_steps, citations_verified, status,
                  reviewed_by, review_note, created_at, reviewed_at
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (status.value, reviewed_by, review_note, now, draft_id))
            row = cur.fetchone()
        return self._row_to_draft(row) if row is not None else None

    def append_audit(self, entry: AuditEntry) -> None:
        sql = """
        INSERT INTO agent_action_audit (
            incident_id, proposal_id, draft_id, event_type, actor, outcome, details, created_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    entry.incident_id,
                    entry.proposal_id,
                    entry.draft_id,
                    entry.event_type,
                    entry.actor,
                    entry.outcome,
                    json.dumps(entry.details),
                    entry.created_at,
                ),
            )

    def list_audit(self, incident_id: str, *, limit: int = 100) -> list[AuditEntry]:
        sql = """
        SELECT incident_id, proposal_id, draft_id, event_type, actor, outcome, details, created_at
        FROM agent_action_audit
        WHERE incident_id = %s
        ORDER BY created_at DESC, audit_id DESC
        LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (incident_id, limit))
            rows = cur.fetchall()
        return [
            AuditEntry(
                incident_id=r[0],
                proposal_id=r[1],
                draft_id=r[2],
                event_type=r[3],
                actor=r[4],
                outcome=r[5],
                details=r[6] or {},
                created_at=r[7],
            )
            for r in rows
        ]
