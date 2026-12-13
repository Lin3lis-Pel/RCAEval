"""Unit tests for Phase 6 RAG & embedding ablation helpers."""

from __future__ import annotations

import pytest

from evals.rag_ablations import (
    LexicalSymptomReranker,
    _local_hash_embed,
    _rank_in_memory,
    _score_ranked_hits,
)
from packages.rag.retriever import SearchHit


@pytest.mark.unit
def test_lexical_symptom_reranker_promotes_exact_service_and_symptom_match() -> None:
    reranker = LexicalSymptomReranker()
    hits = [
        SearchHit(
            collection="historical_postmortems",
            item_id="pm_1",
            title="frontend (delay)",
            content="Generic slow checkout response.",
            score=0.90,
            metadata={"root_cause_service": "frontend", "fault": "delay"},
        ),
        SearchHit(
            collection="historical_postmortems",
            item_id="pm_2",
            title="adservice (f3)",
            content="adservice gRPC UNIMPLEMENTED code bug rollback_release.",
            score=0.75,
            metadata={"root_cause_service": "adservice", "fault": "f3"},
        ),
    ]
    ranked = reranker.rerank("ob adservice code bug UNIMPLEMENTED rollback", hits, top_k=2)
    assert ranked[0].item_id == "pm_2"


@pytest.mark.unit
def test_in_memory_ranking_and_ablation_scoring_compute_hit_mrr_and_ndcg() -> None:
    docs = [
        "emailservice cpu saturation high utilization scale replicas",
        "adservice grpc unimplemented code bug rollback release",
        "ts-train-service cpu overload jvm saturation",
    ]
    doc_meta = [
        ("ob", "emailservice", "cpu"),
        ("ob", "adservice", "f3"),
        ("tt", "ts-train-service", "cpu"),
    ]
    queries = [
        "adservice grpc unimplemented code bug",
        "emailservice cpu saturation",
    ]
    q_meta = [
        ("ob", "adservice", "f3"),
        ("ob", "emailservice", "cpu"),
    ]
    d_vecs = _local_hash_embed(docs, dim=128)
    q_vecs = _local_hash_embed(queries, dim=128)

    ranked, lats = _rank_in_memory(
        doc_vecs=d_vecs,
        doc_meta=doc_meta,
        query_vecs=q_vecs,
        query_meta=q_meta,
        metric="cosine",
        l2_normalize=True,
    )
    score = _score_ranked_hits(
        ranked_lists=ranked,
        group="geometry_and_provider",
        experiment="local-hash-test",
        latencies_ms=lats,
    )
    assert score.service_hit_at_1 == 1.0
    assert score.service_hit_at_5 == 1.0
    assert score.fault_hit_at_5 == 1.0
    assert score.mrr == 1.0
    assert score.ndcg_at_5 == 1.0
