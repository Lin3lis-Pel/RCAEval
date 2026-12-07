"""Seam tests for Reciprocal Rank Fusion and retrieval mode behavior."""

import pytest

from packages.rag.retriever import SearchHit, reciprocal_rank_fusion


@pytest.mark.unit
def test_reciprocal_rank_fusion_promotes_documents_matching_both_dense_and_lexical() -> None:
    dense_hits = [
        SearchHit("kb_documents", "doc-a", "A", "semantic match", score=0.92, metadata={}),
        SearchHit("kb_documents", "doc-b", "B", "both match", score=0.88, metadata={}),
    ]
    lexical_hits = [
        SearchHit("kb_documents", "doc-b", "B", "both match", score=0.75, metadata={}),
        SearchHit("kb_documents", "doc-c", "C", "keyword match", score=0.60, metadata={}),
    ]

    fused = reciprocal_rank_fusion([dense_hits, lexical_hits], k=60, top_k=3)

    assert [h.item_id for h in fused] == ["doc-b", "doc-a", "doc-c"]
    assert fused[0].score == pytest.approx((1 / 62) + (1 / 61))
    assert fused[1].score == pytest.approx(1 / 61)
    assert fused[2].score == pytest.approx(1 / 62)


@pytest.mark.unit
def test_reciprocal_rank_fusion_respects_top_k_and_empty_inputs() -> None:
    assert reciprocal_rank_fusion([], top_k=5) == []
    hits = [
        SearchHit("kb_documents", f"doc-{i}", f"T{i}", "body", score=1.0 / (i + 1), metadata={})
        for i in range(5)
    ]
    fused = reciprocal_rank_fusion([hits], top_k=2)
    assert [h.item_id for h in fused] == ["doc-0", "doc-1"]
