"""CLI dispatcher for Kafka topic bootstrap, 20% telemetry replay, and live anomaly consumer."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
import structlog
from prometheus_client import start_http_server

from packages.common.config import get_settings
from packages.common.logging import configure_logging
from services.pipeline.baselines import load_baselines
from services.pipeline.splitter import load_manifest
from services.streaming.consumer import StreamingIngestor
from services.streaming.detector import AnomalyDetector
from services.streaming.replay_producer import make_kafka_publisher, replay_case
from services.streaming.topics import ensure_topics

logger = structlog.get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch Kafka streaming subcommands."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, json_logs=settings.app_env != "local")

    parser = argparse.ArgumentParser(prog="aegis-streaming")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("topics", help="Ensure core Kafka topics exist idempotently.")

    replay_parser = subparsers.add_parser(
        "replay", help="Replay held-out 20% RCAEval case(s) into Kafka telemetry topics."
    )
    replay_group = replay_parser.add_mutually_exclusive_group(required=True)
    replay_group.add_argument("--case", dest="case_id", help="Single held-out case ID.")
    replay_group.add_argument(
        "--all-test",
        action="store_true",
        help="Replay all held-out test_cases from split_manifest.json.",
    )
    replay_parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip cases already ingested into PostgreSQL live_metrics.",
    )
    replay_parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    replay_parser.add_argument("--speed", type=float, default=20.0)
    replay_parser.add_argument("--full-raw", action="store_true")

    consume_parser = subparsers.add_parser(
        "consume", help="Run the live Kafka anomaly detector and Postgres telemetry ingestor."
    )
    consume_parser.add_argument("--group-id", default="aegis-anomaly-detector")
    consume_parser.add_argument("--idle-timeout", type=float, default=None)
    consume_parser.add_argument("--metrics-port", type=int, default=None)
    consume_parser.add_argument(
        "--offset-reset", choices=["earliest", "latest"], default="earliest"
    )

    args = parser.parse_args(argv)
    if args.command == "topics":
        created = ensure_topics(settings.kafka_bootstrap_servers)
        logger.info("kafka_topics_ready", newly_created=created)
    elif args.command == "replay":
        ensure_topics(settings.kafka_bootstrap_servers)
        manifest = load_manifest(args.data_dir / "manifests" / "split_manifest.json")
        cases_df = pd.read_parquet(args.data_dir / "raw" / "cases.parquet").set_index("case")
        target_cases = list(manifest.test_cases) if args.all_test else [args.case_id]
        if args.skip_existing:
            with (
                psycopg.connect(settings.postgres_dsn, connect_timeout=5) as conn,
                conn.cursor() as cur,
            ):
                cur.execute("SELECT DISTINCT case_id FROM live_metrics")
                existing = {str(r[0]) for r in cur.fetchall()}
            target_cases = [c for c in target_cases if c not in existing]
            logger.info("kafka_replay_filtered", remaining=len(target_cases), skipped=len(existing))

        publisher, flush = make_kafka_publisher(
            settings.kafka_bootstrap_servers, settings.kafka_client_id
        )
        for cid in target_cases:
            row: Any = cases_df.loc[cid]
            replay_case(
                case_id=cid,
                system=str(row["system"]),
                raw_dir=args.data_dir / "raw",
                manifest=manifest,
                inject_time=int(row["inject_time"]),
                speed=args.speed,
                full_raw=args.full_raw,
                publisher=publisher,
                flush=flush,
            )
    elif args.command == "consume":
        ensure_topics(settings.kafka_bootstrap_servers)
        if args.metrics_port:
            start_http_server(args.metrics_port)
        baselines = load_baselines(settings.postgres_dsn)
        detector = AnomalyDetector(baselines)
        ingestor = StreamingIngestor(
            bootstrap_servers=settings.kafka_bootstrap_servers,
            dsn=settings.postgres_dsn,
            detector=detector,
            group_id=args.group_id,
        )
        stats = ingestor.run(
            idle_timeout_seconds=args.idle_timeout,
            auto_offset_reset=args.offset_reset,
        )
        logger.info("streaming_consumer_stopped", **stats.__dict__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
