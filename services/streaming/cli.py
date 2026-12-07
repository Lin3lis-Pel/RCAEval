"""CLI dispatcher for Kafka topic bootstrap, 20% telemetry replay, and live anomaly consumer."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import structlog
from prometheus_client import start_http_server

from packages.common.config import get_settings
from packages.common.logging import configure_logging
from services.pipeline.splitter import load_manifest
from services.streaming.consumer import StreamingIngestor
from services.streaming.detector import AnomalyDetector, load_baselines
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
        "replay", help="Replay a held-out 20% RCAEval case into Kafka telemetry topics."
    )
    replay_parser.add_argument("--case", required=True, dest="case_id", help="Held-out case ID.")
    replay_parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    replay_parser.add_argument("--speed", type=float, default=20.0)
    replay_parser.add_argument("--full-raw", action="store_true")
    replay_parser.add_argument("--allow-train", action="store_true")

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
        row = cases_df.loc[args.case_id]
        publisher, flush = make_kafka_publisher(
            settings.kafka_bootstrap_servers, settings.kafka_client_id
        )
        replay_case(
            case_id=args.case_id,
            system=str(row["system"]),
            raw_dir=args.data_dir / "raw",
            manifest=manifest,
            inject_time=int(row["inject_time"]),
            speed=args.speed,
            full_raw=args.full_raw,
            allow_train=args.allow_train,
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
