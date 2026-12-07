"""Integration tests for end-to-end indexing zero-leakage and Postgres hybrid retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import psycopg
import pytest

from packages.common.config import Settings
from packages.common.schemas import DatasetProfile, SplitManifest
from packages.rag.retriever import HybridRetriever
from services.pipeline.indexer import index_training_knowledge
from services.pipeline.migrations import DEFAULT_MIGRATIONS_DIR, apply_migrations
from services.pipeline.splitter import save_manifest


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
def test_end_to_end_indexing_enforces_zero_leakage_and_serves_hybrid_search(
    tmp_path: Path,
) -> None:
    dsn = Settings().postgres_dsn
    apply_migrations(dsn, DEFAULT_MIGRATIONS_DIR)
    embedder = _DeterministicTestEmbedder()

    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    runbooks_dir = tmp_path / "runbooks"
    raw_dir.mkdir(parents=True)
    runbooks_dir.mkdir(parents=True)

    train_case = "__it_train_ob_cpu_1"
    held_out_case = "__it_test_ob_cpu_2"

    manifest = SplitManifest(
        profile=DatasetProfile.DEV,
        train_cases=[train_case],
        test_cases=[held_out_case],
    )
    save_manifest(manifest, data_dir / "manifests" / "split_manifest.json")

    pd.DataFrame(
        [
            {
                "case": train_case,
                "system": "__it_ob",
                "root_cause_service": "__it_cartservice",
                "fault": "cpu",
                "fault_description": "CPU hog on cartservice",
                "inject_time": 1002,
            },
            {
                "case": held_out_case,
                "system": "__it_ob",
                "root_cause_service": "__it_checkoutservice",
                "fault": "cpu",
                "fault_description": "Held-out case that must never be indexed",
                "inject_time": 2002,
            },
        ]
    ).to_parquet(raw_dir / "cases.parquet", index=False)

    for case_id, svc, inject in (
        (train_case, "__it_cartservice", 1002),
        (held_out_case, "__it_checkoutservice", 2002),
    ):
        case_dir = raw_dir / case_id
        case_dir.mkdir(parents=True)
        pd.DataFrame(
            [
                {"time": inject - 2, f"{svc}_cpu": 10.0},
                {"time": inject - 1, f"{svc}_cpu": 12.0},
                {"time": inject + 1, f"{svc}_cpu": 98.0},
            ]
        ).to_parquet(case_dir / "metrics.parquet", index=False)
        pd.DataFrame(
            [
                {
                    "timestamp": inject + 1,
                    "container_name": svc,
                    "message": "ERROR socket timeout connecting to redis on 10.0.0.5:6379",
                }
            ]
        ).to_parquet(case_dir / "logs.parquet", index=False)

    (runbooks_dir / "rb-cpu.md").write_text(
        "---\n"
        "doc_id: __it_rb_cpu\n"
        "doc_type: runbook\n"
        "system: __it_ob\n"
        "fault_category: resource\n"
        "title: CPU Saturation Playbook\n"
        "---\n\n"
        "Scale saturated pods when CPU z-score spikes above baseline.\n",
        encoding="utf-8",
    )
    (runbooks_dir / "rb-tt.md").write_text(
        "---\n"
        "doc_id: __it_rb_tt\n"
        "doc_type: topology\n"
        "system: __it_tt\n"
        "fault_category: all\n"
        "title: Train Ticket Network Notes\n"
        "---\n\n"
        "Timeout propagation across ts-route-service.\n",
        encoding="utf-8",
    )

    try:
        summary = index_training_knowledge(
            data_dir=data_dir,
            dsn=dsn,
            embedder=embedder,
            runbooks_dir=runbooks_dir,
        )
        assert summary.baselines_upserted == 1
        assert summary.runbooks_upserted == 2
        assert summary.postmortems_upserted == 1
        assert summary.log_templates_upserted == 1

        # Verify held-out test case never leaked into PostgreSQL baselines or postmortems.
        with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM historical_postmortems WHERE case_id = ANY(%s)",
                ([held_out_case],),
            )
            assert cur.fetchone() == (0,)
            cur.execute(
                "SELECT COUNT(*) FROM service_baselines WHERE source_case_ids && %s::text[]",
                ([held_out_case],),
            )
            assert cur.fetchone() == (0,)
            cur.execute(
                "SELECT COUNT(*) FROM log_templates WHERE service = %s",
                ("__it_checkoutservice",),
            )
            assert cur.fetchone() == (0,)

        retriever = HybridRetriever(dsn, embedder)

        dense_hits = retriever.search(
            "CPU saturation",
            mode="dense",
            system="__it_ob",
            collections=("kb_documents", "historical_postmortems"),
            top_k=5,
        )
        assert any(h.item_id == "__it_rb_cpu" for h in dense_hits)
        assert all(h.item_id != "__it_rb_tt" for h in dense_hits)

        lexical_retriever = HybridRetriever(dsn, embedder=None)
        lexical_hits = lexical_retriever.search(
            "socket timeout redis",
            mode="lexical",
            system="__it_ob",
            collections=("log_templates",),
            top_k=5,
        )
        assert len(lexical_hits) == 1
        assert lexical_hits[0].metadata["service"] == "__it_cartservice"

        hybrid_hits = retriever.search(
            "cartservice CPU saturation",
            mode="hybrid",
            system="__it_ob",
            collections=("kb_documents", "historical_postmortems", "log_templates"),
            top_k=5,
        )
        assert any(h.item_id == train_case for h in hybrid_hits)
    finally:
        with (
            psycopg.connect(dsn, connect_timeout=5) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            cur.execute("DELETE FROM kb_documents WHERE doc_id LIKE '__it_%'")
            cur.execute("DELETE FROM historical_postmortems WHERE case_id LIKE '__it_%'")
            cur.execute("DELETE FROM log_templates WHERE system LIKE '__it_%'")
            cur.execute("DELETE FROM service_baselines WHERE system LIKE '__it_%'")
