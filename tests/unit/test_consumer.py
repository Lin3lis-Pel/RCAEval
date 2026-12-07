"""Seam tests for StreamingIngestor batch consumption, DB writes, and CloudEvents alerts."""

from __future__ import annotations

import json
from typing import Any

import pytest

from services.pipeline.baselines import BaselineKey, ServiceBaseline
from services.streaming.consumer import StreamingIngestor
from services.streaming.detector import AnomalyDetector
from services.streaming.topics import TOPIC_ALERTS, TOPIC_LOGS, TOPIC_METRICS, TOPIC_TRACES


class _FakeKafkaMessage:
    def __init__(self, topic: str, payload: dict[str, Any]) -> None:
        self._topic = topic
        self._value = json.dumps(payload).encode("utf-8")

    def error(self) -> None:
        return None

    def topic(self) -> str:
        return self._topic

    def value(self) -> bytes:
        return self._value


class _FakeConsumer:
    def __init__(self, batches: list[list[_FakeKafkaMessage]]) -> None:
        self._batches = list(batches)
        self.subscribed: list[str] = []
        self.closed = False

    def subscribe(self, topics: list[str]) -> None:
        self.subscribed = list(topics)

    def consume(self, num_messages: int = 1, timeout: float = 0.5) -> list[_FakeKafkaMessage]:
        _ = (num_messages, timeout)
        return self._batches.pop(0) if self._batches else []

    def close(self) -> None:
        self.closed = True


class _FakeProducer:
    def __init__(self) -> None:
        self.produced: list[tuple[str, bytes, bytes]] = []
        self.flushed = False

    def produce(self, *, topic: str, key: bytes, value: bytes) -> None:
        self.produced.append((topic, key, value))

    def poll(self, _timeout: float) -> None:
        return None

    def flush(self, _timeout: float) -> None:
        self.flushed = True


class _FakeCursor:
    def __init__(self, written: list[tuple[str, int]]) -> None:
        self._written = written

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def executemany(self, sql: str, rows: list[Any]) -> None:
        self._written.append((sql.strip().splitlines()[0], len(rows)))


class _FakeConn:
    def __init__(self, written: list[tuple[str, int]]) -> None:
        self._written = written

    def __enter__(self) -> _FakeConn:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def transaction(self) -> _FakeConn:
        return self

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._written)


@pytest.mark.unit
def test_streaming_ingestor_batches_telemetry_persists_rows_and_publishes_cloudevent() -> None:
    baselines = {
        BaselineKey("ob", "cartservice", "cpu"): ServiceBaseline(
            system="ob",
            service="cartservice",
            metric_name="cpu",
            mean=10.0,
            std=1.0,
            p50=10.0,
            p95=12.0,
            p99=13.0,
            sample_count=100,
            source_case_count=1,
            source_case_ids=["train_1"],
        )
    }
    detector = AnomalyDetector(baselines, z_threshold=5.0, min_consecutive_breaches=2)

    batch = [
        _FakeKafkaMessage(
            TOPIC_METRICS,
            {
                "case_id": "test_1",
                "system": "ob",
                "timestamp": 1000,
                "service": "cartservice",
                "metrics": {"cpu": 90.0},
            },
        ),
        _FakeKafkaMessage(
            TOPIC_METRICS,
            {
                "case_id": "test_1",
                "system": "ob",
                "timestamp": 1001,
                "service": "cartservice",
                "metrics": {"cpu": 92.0},
            },
        ),
        _FakeKafkaMessage(
            TOPIC_LOGS,
            {
                "case_id": "test_1",
                "system": "ob",
                "timestamp": 1001,
                "container_name": "cartservice",
                "message": "INFO ok",
            },
        ),
        _FakeKafkaMessage(
            TOPIC_TRACES,
            {
                "case_id": "test_1",
                "system": "ob",
                "timestamp": 1001000,
                "trace_id": "t1",
                "span_id": "s1",
                "service_name": "cartservice",
                "duration_ms": 12.0,
                "status_code": 0,
            },
        ),
    ]

    fake_consumer = _FakeConsumer([batch])
    fake_producer = _FakeProducer()
    written_tables: list[tuple[str, int]] = []

    ingestor = StreamingIngestor(
        bootstrap_servers="localhost:9092",
        dsn="postgresql://fake",
        detector=detector,
        consumer_factory=lambda _cfg: fake_consumer,
        producer_factory=lambda _cfg: fake_producer,
        db_connect=lambda _dsn: _FakeConn(written_tables),
    )

    stats = ingestor.run(idle_timeout_seconds=0.0)

    assert stats.metrics_ingested == 2
    assert stats.logs_ingested == 1
    assert stats.traces_ingested == 1
    assert stats.alerts_emitted == 1
    assert fake_consumer.closed is True
    assert fake_producer.flushed is True

    assert len(fake_producer.produced) == 1
    alert_topic, _, alert_bytes = fake_producer.produced[0]
    assert alert_topic == TOPIC_ALERTS
    alert_json = json.loads(alert_bytes.decode("utf-8"))
    assert alert_json["specversion"] == "1.0"
    assert alert_json["data"]["case_id"] == "test_1"

    assert ("INSERT INTO live_metrics (case_id, system, ts, service, metrics)", 2) in written_tables
    assert (
        "INSERT INTO live_logs (case_id, system, ts, container_name, message)",
        1,
    ) in written_tables
    assert ("INSERT INTO incidents (", 1) in written_tables
