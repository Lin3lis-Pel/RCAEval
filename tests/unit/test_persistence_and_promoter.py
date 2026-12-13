"""Unit tests for the human-approved KB draft promoter and FastAPI promotion endpoint."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from services.api.kb_promoter import (
    ApprovedKBDraftRow,
    promote_approved_kb_drafts,
)


class _FakePromotionStore:
    def __init__(self, drafts: list[ApprovedKBDraftRow]) -> None:
        self._drafts = list(drafts)
        self.promoted: list[dict[str, object]] = []

    def fetch_approved_unpromoted_drafts(self, *, limit: int = 50) -> list[ApprovedKBDraftRow]:
        promoted_ids = {p["draft_id"] for p in self.promoted}
        return [d for d in self._drafts if d.draft_id not in promoted_ids][:limit]

    def upsert_promoted_postmortem(
        self,
        draft: ApprovedKBDraftRow,
        *,
        promoted_case_id: str,
        summary_text: str,
        embedding_literal: str | None,
        actor: str,
    ) -> None:
        self.promoted.append(
            {
                "draft_id": draft.draft_id,
                "promoted_case_id": promoted_case_id,
                "summary_text": summary_text,
                "embedding_literal": embedding_literal,
                "actor": actor,
            }
        )


class _FakeEmbedder:
    @property
    def model_name(self) -> str:
        return "fake-384"

    @property
    def dimensions(self) -> int:
        return 4

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        _ = text
        return [0.5, 0.5, 0.5, 0.5]


@pytest.mark.unit
def test_promote_approved_kb_drafts_skips_unverified_and_is_idempotent() -> None:
    store = _FakePromotionStore(
        [
            ApprovedKBDraftRow(
                draft_id="draft-verified-1",
                incident_id="inc-1",
                system="ob",
                root_cause_service="emailservice",
                fault_category="cpu",
                title="[ob] emailservice CPU spike",
                summary="CPU hit 96.5%.",
                remediation_steps=["Scale replicas to 3."],
                citations_verified=True,
                reviewed_by="sre-alice",
            ),
            ApprovedKBDraftRow(
                draft_id="draft-unverified-2",
                incident_id="inc-2",
                system="ob",
                root_cause_service="adservice",
                fault_category="f3",
                title="[ob] ungrounded draft",
                summary="Hallucinated claim.",
                remediation_steps=[],
                citations_verified=False,
                reviewed_by="sre-bob",
            ),
        ]
    )

    first = promote_approved_kb_drafts(store, embedder=_FakeEmbedder(), actor="sre-ops")
    assert first.promoted_draft_ids == ["draft-verified-1"]
    assert first.skipped_unverified_ids == ["draft-unverified-2"]
    assert first.embedded_count == 1
    assert store.promoted[0]["promoted_case_id"] == "promoted_draft-verified-1"
    assert str(store.promoted[0]["embedding_literal"]).startswith("[0.50000000")

    # Second run must be idempotent and not re-promote already promoted drafts.
    second = promote_approved_kb_drafts(store, embedder=_FakeEmbedder(), actor="sre-ops")
    assert second.promoted_draft_ids == []
    assert second.skipped_unverified_ids == ["draft-unverified-2"]
