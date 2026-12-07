"""Idempotent Apache Kafka topic bootstrap for telemetry and CloudEvents alert streams."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from confluent_kafka import KafkaError
from confluent_kafka.admin import AdminClient
from confluent_kafka.cimpl import NewTopic

TOPIC_METRICS = "telemetry.metrics"
TOPIC_LOGS = "telemetry.logs"
TOPIC_TRACES = "telemetry.traces"
TOPIC_ALERTS = "incidents.alerts"

DEFAULT_RETENTION_MS = 86_400_000  # 24 hours for local/dev replay windows


@dataclass(frozen=True)
class TopicSpec:
    """Partition, replication, and retention configuration for a Kafka topic."""

    name: str
    num_partitions: int = 3
    replication_factor: int = 1
    retention_ms: int = DEFAULT_RETENTION_MS


CORE_TOPICS: tuple[TopicSpec, ...] = (
    TopicSpec(name=TOPIC_METRICS),
    TopicSpec(name=TOPIC_LOGS),
    TopicSpec(name=TOPIC_TRACES),
    TopicSpec(name=TOPIC_ALERTS, retention_ms=7 * DEFAULT_RETENTION_MS),
)

AdminFactory = Callable[[dict[str, Any]], Any]


def _is_already_exists_error(exc: Exception) -> bool:
    if exc.args and hasattr(exc.args[0], "code"):
        return int(exc.args[0].code()) == int(KafkaError.TOPIC_ALREADY_EXISTS)
    return "TOPIC_ALREADY_EXISTS" in str(exc)


def ensure_topics(
    bootstrap_servers: str,
    *,
    topics: tuple[TopicSpec, ...] = CORE_TOPICS,
    admin_factory: AdminFactory | None = None,
) -> list[str]:
    """Create missing Kafka topics idempotently with retention and partition configuration."""
    factory = admin_factory or AdminClient
    admin = factory({"bootstrap.servers": bootstrap_servers})
    new_topics = [
        NewTopic(
            topic=spec.name,
            num_partitions=spec.num_partitions,
            replication_factor=spec.replication_factor,
            config={"retention.ms": str(spec.retention_ms)},
        )
        for spec in topics
    ]
    futures = admin.create_topics(new_topics)

    created: list[str] = []
    for topic_name, future in futures.items():
        try:
            future.result()
            created.append(str(topic_name))
        except Exception as exc:
            if _is_already_exists_error(exc):
                continue
            raise
    return created
