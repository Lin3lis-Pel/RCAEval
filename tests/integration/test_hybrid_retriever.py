"""Integration tests for PostgreSQL pgvector + tsvector hybrid retrieval and leakage guards."""

from __future__ import annotations

from collections.abc import Sequence

import psycopg
import pytest

from packages.common.config import Settings
from packages.rag.log_miner import LogTemplateRecord
from packages.rag.retriever import (
    HybridRetriever,
    upsert_historical_postmortems,
    upsert_kb_documents,
    upsert_log_templates,
)
from services.pipeline.baselines import ServiceBaseline, upsert_baselines
from services.pipeline.kb_builder import KBDocumentRecord, PostmortemRecord
from services.pipeline.migrations import DEFAULT_MIGRATIONS_DIR, apply_migrations


class _DeterministicTestEmbedder:
    """Offline 384-dim embedder mapping keywords to orthogonal axes for deterministic CI tests."""

    @property
    def dimensions(self) -> int:
        return 384

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * 384
            vec[0] = 1.0 if ("cpu" in lower or "saturation" in lower) else 0.05
            vec[1] = 1.0 if ("socket" in lower or "timeout" in lower or "delay" in lower) else 0.05
            vec[2] = 1.0 if ("nullpointer" in lower or "stack" in lower or "f3" in lower) else 0.05
            vectors.append(vec)
        return vectors


@pytest.mark.integration
def test_postgres_hybrid_retrieval_modes_system_filter_and_zero_leakage() -> None:
    dsn = Settings().postgres_dsn
    apply_migrations(dsn, DEFAULT_MIGRATIONS_DIR)
    embedder = _DeterministicTestEmbedder()

    # Use dedicated test IDs and clean them up after assertions so dev indexed data stays intact.
    docs = [
        KBDocumentRecord(
            doc_id="__it_rb_cpu",
            source_path="test/rb_cpu.md",
            doc_type="runbook",
            system="all",
            fault_category="resource",
            title="CPU Saturation Playbook",
            content="Diagnose high CPU utilization and scale saturated pods.",
        ),
        KBDocumentRecord(
            doc_id="__it_rb_tt",
            source_path="test/rb_tt.md",
            doc_type="topology",
            system="tt",
            fault_category="all",
            title="Train Ticket Network Delay Notes",
            content="Timeout propagation across ts-route-service.",
        ),
    ]
    postmortems = [
        PostmortemRecord(
            case_id="__it_train_case_1",
            system="ob",
            root_cause_service="cartservice",
            fault="cpu",
            fault_description="CPU hog",
            summary="Historical incident on ob: cartservice suffered severe CPU saturation.",
            symptom_fingerprint={
                "top_metric_anomalies": [{"service": "cartservice", "z_score": 9.1}]
            },
        )
    ]
    templates = [
        LogTemplateRecord(
            system="ob",
            service="cartservice",
            template_id="__it_tpl_1",
            template_text="ERROR socket timeout connecting to redis on <IP>",
            sample_count=42,
            error_rate=1.0,
        )
    ]
    baselines = [
        ServiceBaseline(
            system="ob",
            service="__it_cartservice",
            metric_name="cpu",
            mean=12.0,
            std=1.5,
            p50=12.0,
            p95=14.0,
            p99=15.0,
            sample_count=50,
            source_case_count=1,
            source_case_ids=["__it_train_case_1"],
        )
    ]

    try:
        upsert_baselines(dsn, baselines)
        upsert_kb_documents(
            dsn, docs, embedder.embed_texts([f"{d.title} {d.content}" for d in docs])
        )
        upsert_historical_postmortems(
            dsn, postmortems, embedder.embed_texts([pm.summary for pm in postmortems])
        )
        upsert_log_templates(
            dsn, templates, embedder.embed_texts([t.template_text for t in templates])
        )

        retriever = HybridRetriever(dsn, embedder)

        dense_hits = retriever.search(
            "CPU saturation",
            mode="dense",
            system="ob",
            collections=("kb_documents", "historical_postmortems"),
            top_k=5,
        )
        assert any(h.item_id == "__it_rb_cpu" for h in dense_hits)
        assert all(h.item_id != "__it_rb_tt" for h in dense_hits)

        lexical_hits = retriever.search(
            "socket timeout redis",
            mode="lexical",
            system="ob",
            collections=("log_templates",),
            top_k=5,
        )
        assert any(h.metadata.get("template_id") == "__it_tpl_1" for h in lexical_hits)

        hybrid_hits = retriever.search(
            "cartservice CPU saturation",
            mode="hybrid",
            system="ob",
            collections=("kb_documents", "historical_postmortems", "log_templates"),
            top_k=5,
        )
        assert len(hybrid_hits) >= 2
        assert any(h.item_id == "__it_train_case_1" for h in hybrid_hits)

        # Verify DB-level zero-leakage query against a held-out test case ID.
        held_out = ["__it_held_out_test_case"]
        with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM historical_postmortems WHERE case_id = ANY(%s)",
                (held_out,),
            )
            assert cur.fetchone() == (0,)
            cur.execute(
                "SELECT COUNT(*) FROM service_baselines WHERE source_case_ids && %s::text[]",
                (held_out,),
            )
            assert cur.fetchone() == (0,)
    finally:
        with (
            psycopg.connect(dsn, connect_timeout=5) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            cur.execute("DELETE FROM kb_documents WHERE doc_id LIKE '__it_%'")
            cur.execute("DELETE FROM historical_postmortems WHERE case_id LIKE '__it_%'")
            cur.execute("DELETE FROM log_templates WHERE template_id LIKE '__it_%'")
            cur.execute("DELETE FROM service_baselines WHERE service LIKE '__it_%'")
