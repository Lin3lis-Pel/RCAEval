"""Integration tests verifying SQL migrations against a live PostgreSQL + pgvector instance."""

from __future__ import annotations

import psycopg
import pytest

from packages.common.config import Settings
from services.pipeline.migrations import DEFAULT_MIGRATIONS_DIR, apply_migrations

EXPECTED_TABLES: frozenset[str] = frozenset(
    {
        "schema_migrations",
        "service_baselines",
        "live_metrics",
        "live_logs",
        "live_traces",
        "incidents",
        "rca_reports",
        "kb_documents",
        "historical_postmortems",
        "log_templates",
        "eval_runs",
        "eval_case_results",
    }
)

EXPECTED_RAG_INDEXES: frozenset[str] = frozenset(
    {
        "idx_kb_documents_embedding",
        "idx_kb_documents_tsv",
        "idx_hist_postmortems_embedding",
        "idx_hist_postmortems_tsv",
        "idx_log_templates_embedding",
        "idx_log_templates_tsv",
        "idx_live_logs_message_tsv",
    }
)


@pytest.mark.integration
def test_migrations_apply_idempotently_and_create_rag_indexes() -> None:
    dsn = Settings().postgres_dsn

    apply_migrations(dsn, DEFAULT_MIGRATIONS_DIR)
    second_run = apply_migrations(dsn, DEFAULT_MIGRATIONS_DIR)
    assert second_run == []

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
            """
        )
        tables = {row[0] for row in cur.fetchall()}

        cur.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE schemaname = 'public'
            """
        )
        indexes = {row[0] for row in cur.fetchall()}

        cur.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
            """
        )
        columns = {(row[0], row[1]) for row in cur.fetchall()}

    assert EXPECTED_TABLES.issubset(tables)
    assert EXPECTED_RAG_INDEXES.issubset(indexes)
    assert ("service_baselines", "source_case_ids") in columns
    assert ("log_templates", "template_id") in columns
