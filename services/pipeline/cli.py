"""CLI dispatcher for pipeline workflows (dataset sync and PostgreSQL migrations)."""

from __future__ import annotations

import argparse
from pathlib import Path

import structlog

from packages.common.config import get_settings
from packages.common.logging import configure_logging
from packages.common.schemas import DatasetProfile
from services.pipeline.migrations import DEFAULT_MIGRATIONS_DIR, apply_migrations
from services.pipeline.splitter import DEFAULT_DEV_MAX_CASES
from services.pipeline.sync import sync_dataset

logger = structlog.get_logger(__name__)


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
    sync_parser.add_argument(
        "--data-dir",
        type=Path,
        default=settings.data_dir,
        help="Root directory for raw Parquet files and split manifests.",
    )
    sync_parser.add_argument("--seed", type=int, default=42)
    sync_parser.add_argument("--dev-max-cases", type=int, default=DEFAULT_DEV_MAX_CASES)
    sync_parser.add_argument("--force", action="store_true")

    migrate_parser = subparsers.add_parser(
        "migrate", help="Apply pending PostgreSQL schema migrations idempotently."
    )
    migrate_parser.add_argument(
        "--migrations-dir",
        type=Path,
        default=DEFAULT_MIGRATIONS_DIR,
    )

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
