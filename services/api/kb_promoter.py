"""Safe human-approved KB draft promoter closing the continuous-learning loop.

Only drafts that are explicitly `status = 'approved'` AND `citations_verified = TRUE` AND
not yet promoted (`promoted_at IS NULL`) are eligible for promotion into `historical_postmortems`.
Promoted rows use a `promoted_<draft_id>` key so they never collide with or leak held-out
benchmark `test_cases` into the 80% training corpus.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import psycopg
import structlog

from packages.rag.embedder import Embedder

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class ApprovedKBDraftRow:
    """Eligible human-approved KB staging draft ready for promotion."""

    draft_id: str
    incident_id: str
    system: str
    root_cause_service: str
    fault_category: str
    title: str
    summary: str
    remediation_steps: list[str]
    citations_verified: bool
    reviewed_by: str | None


@dataclass(frozen=True)
class PromotionReport:
    """Summary of a KB draft promotion batch."""

    promoted_draft_ids: list[str] = field(default_factory=list)
    skipped_unverified_ids: list[str] = field(default_factory=list)
    embedded_count: int = 0


class KBPromotionStore(Protocol):
    """Persistence seam decoupling promotion logic from live PostgreSQL."""

    def fetch_approved_unpromoted_drafts(self, *, limit: int = 50) -> list[ApprovedKBDraftRow]: ...

    def upsert_promoted_postmortem(
        self,
        draft: ApprovedKBDraftRow,
        *,
        promoted_case_id: str,
        summary_text: str,
        embedding_literal: str | None,
        actor: str,
    ) -> None: ...


def _vector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


class PostgresKBPromotionStore:
    """PostgreSQL adapter implementing `KBPromotionStore`."""

    def __init__(self, dsn: str, *, connect_timeout: int = 5) -> None:
        self._dsn = dsn
        self._connect_timeout = connect_timeout

    def fetch_approved_unpromoted_drafts(self, *, limit: int = 50) -> list[ApprovedKBDraftRow]:
        sql = """
            SELECT draft_id, incident_id, system, root_cause_service, fault_category,
                   title, summary, remediation_steps, citations_verified, reviewed_by
            FROM kb_staging_drafts
            WHERE status = 'approved' AND promoted_at IS NULL
            ORDER BY reviewed_at ASC NULLS LAST, created_at ASC
            LIMIT %s
        """
        with (
            psycopg.connect(self._dsn, connect_timeout=self._connect_timeout) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(sql, (max(1, limit),))
            rows: list[ApprovedKBDraftRow] = []
            for r in cur.fetchall():
                raw_steps = r[7] if isinstance(r[7], list) else json.loads(str(r[7] or "[]"))
                rows.append(
                    ApprovedKBDraftRow(
                        draft_id=str(r[0]),
                        incident_id=str(r[1]),
                        system=str(r[2]),
                        root_cause_service=str(r[3]),
                        fault_category=str(r[4]),
                        title=str(r[5]),
                        summary=str(r[6]),
                        remediation_steps=[str(s) for s in raw_steps],
                        citations_verified=bool(r[8]),
                        reviewed_by=str(r[9]) if r[9] is not None else None,
                    )
                )
            return rows

    def upsert_promoted_postmortem(
        self,
        draft: ApprovedKBDraftRow,
        *,
        promoted_case_id: str,
        summary_text: str,
        embedding_literal: str | None,
        actor: str,
    ) -> None:
        fingerprint = json.dumps(
            {
                "source": "hitl_promoted",
                "draft_id": draft.draft_id,
                "incident_id": draft.incident_id,
                "reviewed_by": draft.reviewed_by,
            }
        )
        with (
            psycopg.connect(self._dsn, connect_timeout=self._connect_timeout) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                """
                INSERT INTO historical_postmortems (
                    case_id, system, root_cause_service, fault, fault_description,
                    summary, symptom_fingerprint, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                ON CONFLICT (case_id) DO UPDATE SET
                    summary = EXCLUDED.summary,
                    symptom_fingerprint = EXCLUDED.symptom_fingerprint,
                    embedding = COALESCE(EXCLUDED.embedding, historical_postmortems.embedding)
                """,
                (
                    promoted_case_id,
                    draft.system,
                    draft.root_cause_service,
                    draft.fault_category,
                    draft.title,
                    summary_text,
                    fingerprint,
                    embedding_literal,
                ),
            )
            cur.execute(
                "UPDATE kb_staging_drafts SET promoted_at = NOW() WHERE draft_id = %s",
                (draft.draft_id,),
            )
            cur.execute(
                """
                INSERT INTO agent_action_audit (
                    incident_id, draft_id, event_type, actor, outcome, details
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    draft.incident_id,
                    draft.draft_id,
                    "kb_draft_promoted",
                    actor,
                    "promoted",
                    json.dumps(
                        {
                            "promoted_case_id": promoted_case_id,
                            "embedded": embedding_literal is not None,
                        }
                    ),
                ),
            )
            conn.commit()


def promote_approved_kb_drafts(
    store: KBPromotionStore,
    *,
    embedder: Embedder | None = None,
    actor: str = "aegis-kb-promoter",
    limit: int = 50,
) -> PromotionReport:
    """Promote human-approved, citation-verified KB drafts into `historical_postmortems`."""
    candidates = store.fetch_approved_unpromoted_drafts(limit=limit)
    eligible: list[ApprovedKBDraftRow] = []
    skipped: list[str] = []
    for draft in candidates:
        if not draft.citations_verified:
            skipped.append(draft.draft_id)
            continue
        eligible.append(draft)

    if not eligible:
        return PromotionReport(promoted_draft_ids=[], skipped_unverified_ids=skipped)

    summaries = [
        f"{d.title}\nRoot cause: {d.root_cause_service} ({d.fault_category}).\n"
        f"{d.summary}\nRemediation: {'; '.join(d.remediation_steps)}"
        for d in eligible
    ]

    vectors: list[list[float]] | None = None
    if embedder is not None:
        vectors = embedder.embed_texts(summaries)

    promoted_ids: list[str] = []
    embedded_count = 0
    for idx, (draft, summary_text) in enumerate(zip(eligible, summaries, strict=True)):
        vec_lit: str | None = None
        if vectors is not None and idx < len(vectors):
            vec_lit = _vector_literal(vectors[idx])
            embedded_count += 1
        promoted_case_id = f"promoted_{draft.draft_id}"
        store.upsert_promoted_postmortem(
            draft,
            promoted_case_id=promoted_case_id,
            summary_text=summary_text,
            embedding_literal=vec_lit,
            actor=actor,
        )
        promoted_ids.append(draft.draft_id)
        logger.info(
            "kb_draft_promoted",
            draft_id=draft.draft_id,
            promoted_case_id=promoted_case_id,
            embedded=vec_lit is not None,
        )

    return PromotionReport(
        promoted_draft_ids=promoted_ids,
        skipped_unverified_ids=skipped,
        embedded_count=embedded_count,
    )
