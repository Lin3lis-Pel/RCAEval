"""CLI dispatcher for pipeline workflows (sync, migrate, index, and hybrid RAG query)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import structlog

from packages.common.config import Settings, get_settings
from packages.common.logging import configure_logging
from packages.common.schemas import DatasetProfile
from packages.rag.embedder import OpenRouterEmbedder
from packages.rag.retriever import ALL_COLLECTIONS, CollectionName, HybridRetriever
from services.pipeline.indexer import index_training_knowledge
from services.pipeline.kb_builder import DEFAULT_RUNBOOKS_DIR
from services.pipeline.migrations import DEFAULT_MIGRATIONS_DIR, apply_migrations
from services.pipeline.splitter import DEFAULT_DEV_MAX_CASES
from services.pipeline.sync import sync_dataset

logger = structlog.get_logger(__name__)


def _build_embedder(settings: Settings) -> OpenRouterEmbedder:
    return OpenRouterEmbedder(
        api_key=settings.openrouter_api_key.get_secret_value(),
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        base_url=settings.openrouter_base_url,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch pipeline subcommands."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, json_logs=settings.app_env != "local")

    parser = argparse.ArgumentParser(prog="aegis-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sync_parser = subparsers.add_parser(
        "sync", help="Download RCAEval Parquet files and build the deterministic 80/20 manifest."
    )
    sync_parser.add_argument(
        "--profile",
        choices=[p.value for p in DatasetProfile],
        default=settings.rca_profile,
        help="Dataset sizing profile: 'dev' (50 cases) or 'full' (all 239 3-modality RE2+RE3 cases).",
    )
    sync_parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    sync_parser.add_argument("--seed", type=int, default=42)
    sync_parser.add_argument("--dev-max-cases", type=int, default=DEFAULT_DEV_MAX_CASES)
    sync_parser.add_argument("--force", action="store_true")

    migrate_parser = subparsers.add_parser(
        "migrate", help="Apply pending PostgreSQL schema migrations idempotently."
    )
    migrate_parser.add_argument("--migrations-dir", type=Path, default=DEFAULT_MIGRATIONS_DIR)

    index_parser = subparsers.add_parser(
        "index", help="Index 80% baselines, Drain3 log templates, postmortems, and SRE runbooks."
    )
    index_parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    index_parser.add_argument("--runbooks-dir", type=Path, default=DEFAULT_RUNBOOKS_DIR)
    index_parser.add_argument("--max-log-rows-per-service", type=int, default=2000)

    search_parser = subparsers.add_parser(
        "search", help="Run a smoke query against PostgreSQL hybrid RAG (dense, lexical, hybrid)."
    )
    search_parser.add_argument("query", type=str)
    search_parser.add_argument("--mode", choices=["dense", "lexical", "hybrid"], default="hybrid")
    search_parser.add_argument("--system", type=str, default=None)
    search_parser.add_argument(
        "--collections",
        nargs="+",
        choices=list(ALL_COLLECTIONS),
        default=list(ALL_COLLECTIONS),
        help="Restrict search to specific PostgreSQL RAG tables.",
    )
    search_parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args(argv)
    if args.command == "sync":
        sync_dataset(
            profile=DatasetProfile(args.profile),
            data_dir=args.data_dir,
            seed=args.seed,
            dev_max_cases=args.dev_max_cases,
            force=args.force,
        )
    elif args.command == "migrate":
        applied = apply_migrations(settings.postgres_dsn, args.migrations_dir)
        logger.info("migrations_complete", newly_applied=applied)
    elif args.command == "index":
        index_training_knowledge(
            data_dir=args.data_dir,
            dsn=settings.postgres_dsn,
            embedder=_build_embedder(settings),
            runbooks_dir=args.runbooks_dir,
            max_log_rows_per_service=args.max_log_rows_per_service,
        )
    elif args.command == "search":
        embedder = None if args.mode == "lexical" else _build_embedder(settings)
        retriever = HybridRetriever(settings.postgres_dsn, embedder)
        selected_collections = cast(list[CollectionName], args.collections)
        hits = retriever.search(
            args.query,
            mode=args.mode,
            system=args.system,
            collections=selected_collections,
            top_k=args.top_k,
        )
        for rank, hit in enumerate(hits, start=1):
            print(f"{rank}. [{hit.collection}] {hit.title} (score={hit.score:.4f})")
            print(f"   {hit.content[:160].replace(chr(10), ' ')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
