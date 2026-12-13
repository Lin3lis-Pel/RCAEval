"""Offline 80%-split indexing workflow: baselines, Drain3 log templates, postmortems, runbooks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import psycopg
import structlog

from packages.rag.embedder import Embedder
from packages.rag.log_miner import LogTemplateRecord, merge_template_records, mine_log_templates
from packages.rag.retriever import (
    upsert_historical_postmortems,
    upsert_kb_documents,
    upsert_log_templates,
)
from services.pipeline.baselines import compute_service_baselines, upsert_baselines
from services.pipeline.kb_builder import (
    DEFAULT_RUNBOOKS_DIR,
    build_historical_postmortems,
    load_runbook_documents,
)
from services.pipeline.splitter import load_manifest

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class IndexSummary:
    """Counts of records persisted into PostgreSQL during offline indexing."""

    baselines_upserted: int
    runbooks_upserted: int
    postmortems_upserted: int
    log_templates_upserted: int


def _select_templates_for_embedding(
    templates: list[LogTemplateRecord],
    *,
    max_templates: int = 500,
) -> list[LogTemplateRecord]:
    """Prioritize error/warning Drain3 templates over benign INFO noise before embedding.

    Benign high-volume healthcheck/request templates dilute vector recall and consume
    embedding RPM quota. Selecting all error-bearing templates first (plus highest-volume
    context templates up to `max_templates`) keeps indexing fast and high-signal.
    """
    ordered = sorted(
        templates,
        key=lambda t: (t.error_rate == 0.0, -t.error_rate, -t.sample_count, t.template_id),
    )
    return ordered[:max_templates]


def index_training_knowledge(
    *,
    data_dir: Path,
    dsn: str,
    embedder: Embedder,
    runbooks_dir: Path = DEFAULT_RUNBOOKS_DIR,
    max_log_rows_per_service: int = 2000,
    max_templates: int = 500,
) -> IndexSummary:
    """Populate PostgreSQL baselines and hybrid RAG tables strictly from the 80% train split."""
    raw_dir = data_dir / "raw"
    manifest_path = data_dir / "manifests" / "split_manifest.json"
    manifest = load_manifest(manifest_path)
    cases_df = pd.read_parquet(raw_dir / "cases.parquet")

    baselines = compute_service_baselines(manifest, cases_df, raw_dir)
    baselines_count = upsert_baselines(dsn, baselines)

    runbooks = load_runbook_documents(runbooks_dir)
    runbook_vecs = embedder.embed_texts([f"{d.title}\n\n{d.content}" for d in runbooks])
    runbooks_count = upsert_kb_documents(dsn, runbooks, runbook_vecs)

    postmortems = build_historical_postmortems(
        manifest,
        cases_df,
        raw_dir,
        baselines,
        max_log_rows_per_service=max_log_rows_per_service,
    )
    postmortem_vecs = embedder.embed_texts([pm.summary for pm in postmortems])
    postmortems_count = upsert_historical_postmortems(dsn, postmortems, postmortem_vecs)

    # Prune any held-out `manifest.test_cases` lingering from a prior split profile (e.g. dev -> full)
    # without disturbing unrelated systems or synthetic integration-test namespaces.
    if manifest.test_cases:
        with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM historical_postmortems
                WHERE case_id NOT LIKE %s
                  AND case_id = ANY(%s)
                """,
                ("promoted_%", list(manifest.test_cases)),
            )
            cur.execute(
                """
                DELETE FROM service_baselines
                WHERE source_case_ids && %s::text[]
                """,
                (list(manifest.test_cases),),
            )
            conn.commit()

    meta_by_case = cases_df.set_index("case")[["system"]].to_dict("index")
    raw_templates: list[LogTemplateRecord] = []
    for case_id in manifest.train_cases:
        logs_path = raw_dir / case_id / "logs.parquet"
        if not logs_path.exists():
            continue
        system = str(meta_by_case[case_id]["system"])
        logs_df = pd.read_parquet(logs_path)
        raw_templates.extend(
            mine_log_templates(
                logs_df,
                system=system,
                max_rows_per_service=max_log_rows_per_service,
            )
        )

    merged_templates = _select_templates_for_embedding(
        merge_template_records(raw_templates),
        max_templates=max_templates,
    )
    template_vecs = embedder.embed_texts(
        [f"[{t.system}/{t.service}] {t.template_text[:512]}" for t in merged_templates]
    )
    templates_count = upsert_log_templates(dsn, merged_templates, template_vecs)

    summary = IndexSummary(
        baselines_upserted=baselines_count,
        runbooks_upserted=runbooks_count,
        postmortems_upserted=postmortems_count,
        log_templates_upserted=templates_count,
    )
    logger.info(
        "offline_indexing_complete",
        baselines=summary.baselines_upserted,
        runbooks=summary.runbooks_upserted,
        postmortems=summary.postmortems_upserted,
        log_templates=summary.log_templates_upserted,
    )
    return summary
