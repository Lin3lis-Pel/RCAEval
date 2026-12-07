"""Seam tests for Reciprocal Rank Fusion, Recall@k/MRR retrieval quality, and reranker promotion."""

from __future__ import annotations

import pytest

from packages.rag.retriever import (
    SearchHit,
    build_lexical_tsquery,
    combine_candidates,
    reciprocal_rank_fusion,
)


def _hit(item_id: str, score: float, collection: str = "kb_documents") -> SearchHit:
    return SearchHit(
        collection=collection,  # type: ignore[arg-type]
        item_id=item_id,
        title=item_id,
        content=f"content for {item_id}",
        score=score,
    )


def _recall_at_k(retrieved: list[SearchHit], relevant: set[str], k: int) -> float:
    top_ids = {h.item_id for h in retrieved[:k]}
    return len(top_ids & relevant) / len(relevant)


def _reciprocal_rank(retrieved: list[SearchHit], relevant: set[str]) -> float:
    for rank, hit in enumerate(retrieved, start=1):
        if hit.item_id in relevant:
            return 1.0 / rank
    return 0.0


@pytest.mark.unit
def test_reciprocal_rank_fusion_promotes_items_appearing_in_both_lists() -> None:
    dense = [_hit("doc-a", 0.92), _hit("doc-b", 0.85), _hit("doc-c", 0.70)]
    lexical = [_hit("doc-b", 0.90), _hit("doc-d", 0.80)]

    fused = reciprocal_rank_fusion([dense, lexical], k=60, top_k=3)

    assert [h.item_id for h in fused] == ["doc-b", "doc-a", "doc-d"]
    assert fused[0].score > fused[1].score


@pytest.mark.unit
def test_hybrid_rrf_improves_recall_at_5_and_mrr_over_single_stage_lists() -> None:
    relevant = {"rb-network", "pm-socket-1"}
    # Dense captures semantic runbook near top, misses exact error-code postmortem.
    dense = [
        _hit("noise-1", 0.95),
        _hit("rb-network", 0.88),
        _hit("noise-2", 0.80),
        _hit("noise-3", 0.75),
        _hit("noise-4", 0.70),
    ]
    # Lexical catches exact keyword postmortem and shared runbook.
    lexical = [
        _hit("pm-socket-1", 0.91),
        _hit("rb-network", 0.82),
        _hit("noise-5", 0.60),
    ]

    dense_only = combine_candidates(
        query="socket exhaustion",
        mode="dense",
        dense_hits=dense,
        lexical_hits=lexical,
        top_k=5,
        candidate_limit=15,
    )
    hybrid = combine_candidates(
        query="socket exhaustion",
        mode="hybrid",
        dense_hits=dense,
        lexical_hits=lexical,
        top_k=5,
        candidate_limit=15,
    )

    assert _recall_at_k(dense_only, relevant, 5) == 0.5
    assert _recall_at_k(hybrid, relevant, 5) == 1.0
    assert _reciprocal_rank(hybrid, relevant) == 1.0
    assert _reciprocal_rank(hybrid, relevant) > _reciprocal_rank(dense_only, relevant)


@pytest.mark.unit
def test_combine_candidates_passes_full_candidate_pool_to_reranker_before_top_k_slice() -> None:
    class _PromotingReranker:
        def __init__(self) -> None:
            self.seen_count = 0

        def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
            self.seen_count = len(hits)
            # Promote the candidate initially ranked #4 to rank #1.
            promoted = sorted(hits, key=lambda h: (h.item_id != "target-rank-4", -h.score))
            return promoted[:top_k]

    dense = [
        _hit("rank-1", 0.99),
        _hit("rank-2", 0.95),
        _hit("rank-3", 0.90),
        _hit("target-rank-4", 0.85),
    ]
    reranker = _PromotingReranker()

    results = combine_candidates(
        query="promote rank 4",
        mode="dense",
        dense_hits=dense,
        lexical_hits=[],
        top_k=2,
        candidate_limit=6,
        reranker=reranker,
        rerank=True,
    )

    assert reranker.seen_count == 4
    assert [h.item_id for h in results] == ["target-rank-4", "rank-1"]


@pytest.mark.unit
def test_build_lexical_tsquery_produces_deduplicated_or_terms_without_punctuation() -> None:
    query = "checkoutservice_cpu (z=18.2) & failed: rpc error! timeout from checkoutservice"

    tsq = build_lexical_tsquery(query, max_terms=6)

    assert tsq == "checkoutservice | cpu | 18 | failed | rpc | error"
