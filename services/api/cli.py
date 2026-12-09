"""CLI entrypoint for launching the AegisRCA FastAPI SSE server and Kafka alert consumer."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import uvicorn

from packages.common.config import get_settings
from packages.common.logging import configure_logging
from services.api.app import build_default_app
from services.api.consumer import AlertConsumerService


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the AegisRCA FastAPI SSE + Agent server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--with-kafka-consumer",
        action="store_true",
        help="Start background Kafka consumer subscribed to `incidents.alerts`.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    app = build_default_app(settings)

    consumer: AlertConsumerService | None = None
    if args.with_kafka_consumer:
        consumer = AlertConsumerService(
            run_investigation=app.state.coordinator.run_investigation,
            bootstrap_servers=settings.kafka_bootstrap_servers,
        )
        consumer.start_background()

    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        if consumer is not None:
            consumer.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
