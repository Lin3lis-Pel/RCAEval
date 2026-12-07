"""Seam tests for idempotent Apache Kafka topic creation."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any

import pytest

from services.streaming.topics import ensure_topics


class _FakeKafkaError:
    def __init__(self, code_val: int) -> None:
        self._code = code_val

    def code(self) -> int:
        return self._code


class _FakeKafkaRuntimeError(Exception):
    def __init__(self, code_val: int) -> None:
        super().__init__(f"kafka error {code_val}")
        self.args = (_FakeKafkaError(code_val),)


class _FakeAdminClient:
    def __init__(self, existing: set[str]) -> None:
        self.existing = existing
        self.requested: list[tuple[str, int, int, dict[str, str]]] = []

    def create_topics(self, new_topics: list[Any]) -> dict[str, Future[None]]:
        futures: dict[str, Future[None]] = {}
        for spec in new_topics:
            self.requested.append(
                (spec.topic, spec.num_partitions, spec.replication_factor, dict(spec.config or {}))
            )
            fut: Future[None] = Future()
            if spec.topic in self.existing:
                # 36 == KafkaError.TOPIC_ALREADY_EXISTS in librdkafka
                fut.set_exception(_FakeKafkaRuntimeError(36))
            else:
                self.existing.add(spec.topic)
                fut.set_result(None)
            futures[spec.topic] = fut
        return futures


@pytest.mark.unit
def test_ensure_topics_creates_all_four_core_topics_and_is_idempotent() -> None:
    existing: set[str] = {"telemetry.metrics"}
    admin = _FakeAdminClient(existing)

    created = ensure_topics("localhost:9092", admin_factory=lambda _cfg: admin)

    assert created == ["telemetry.logs", "telemetry.traces", "incidents.alerts"]
    assert existing == {
        "telemetry.metrics",
        "telemetry.logs",
        "telemetry.traces",
        "incidents.alerts",
    }
    assert all(
        parts == 3 and rf == 1 and "retention.ms" in cfg for _, parts, rf, cfg in admin.requested
    )
