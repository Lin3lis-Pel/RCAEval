"""Kafka telemetry consumer persisting rolling windows to Postgres and publishing CloudEvents."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import psycopg
import structlog
from confluent_kafka import Consumer, Producer
from prometheus_client import Counter
from psycopg.types.json import Jsonb

from packages.common.schemas import CloudEventAlert, LogEvent, MetricEvent, TraceSpanEvent
from services.streaming.detector import AnomalyDetector
from services.streaming.topics import TOPIC_ALERTS, TOPIC_LOGS, TOPIC_METRICS, TOPIC_TRACES

logger = structlog.get_logger(__name__)

STREAMING_EVENTS_TOTAL = Counter(
    "aegis_streaming_events_total",
    "Total Kafka telemetry events consumed and persisted to PostgreSQL.",
    ["topic"],
)

_INSERT_METRIC_SQL = """
INSERT INTO live_metrics (case_id, system, ts, service, metrics)
VALUES (%s, %s, %s, %s, %s)
"""

_INSERT_LOG_SQL = """
INSERT INTO live_logs (case_id, system, ts, container_name, message)
VALUES (%s, %s, %s, %s, %s)
"""

_INSERT_TRACE_SQL = """
INSERT INTO live_traces (
    case_id, system, start_time_ms, trace_id, span_id, parent_span_id,
    service_name, method_name, operation_name, duration_ms, status_code
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_UPSERT_INCIDENT_SQL = """
INSERT INTO incidents (
    incident_id, case_id, system, status, severity, detected_at,
    affected_services, trigger_signals, cloudevent
)
VALUES (%s, %s, %s, 'OPEN', %s, %s, %s, %s, %s)
ON CONFLICT (incident_id) DO NOTHING
"""


@dataclass(frozen=True)
class ConsumerStats:
    """Summary of telemetry persisted and alerts emitted by one consumer run."""

    metrics_ingested: int
    logs_ingested: int
    traces_ingested: int
    alerts_emitted: int


class StreamingIngestor:
    """Consumes Kafka telemetry topics, writes batches to Postgres, and emits CloudEvents alerts."""

    def __init__(
        self,
        *,
        bootstrap_servers: str,
        dsn: str,
        detector: AnomalyDetector,
        group_id: str = "aegis-anomaly-detector",
        batch_size: int = 200,
    ) -> None:
        self._bootstrap_servers = bootstrap_servers
        self._dsn = dsn
        self._detector = detector
        self._group_id = group_id
        self._batch_size = batch_size

        self._metric_buf: list[tuple[Any, ...]] = []
        self._log_buf: list[tuple[Any, ...]] = []
        self._trace_buf: list[tuple[Any, ...]] = []
        self._incident_buf: list[tuple[Any, ...]] = []

    def _flush_buffers(self, conn: psycopg.Connection[Any]) -> None:
        if not (self._metric_buf or self._log_buf or self._trace_buf or self._incident_buf):
            return
        with conn.transaction(), conn.cursor() as cur:
            if self._metric_buf:
                cur.executemany(_INSERT_METRIC_SQL, self._metric_buf)
                self._metric_buf.clear()
            if self._log_buf:
                cur.executemany(_INSERT_LOG_SQL, self._log_buf)
                self._log_buf.clear()
            if self._trace_buf:
                cur.executemany(_INSERT_TRACE_SQL, self._trace_buf)
                self._trace_buf.clear()
            if self._incident_buf:
                cur.executemany(_UPSERT_INCIDENT_SQL, self._incident_buf)
                self._incident_buf.clear()

    def _publish_alert(self, producer: Producer, alert: CloudEventAlert) -> None:
        payload = alert.model_dump(mode="json")
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        producer.produce(
            topic=TOPIC_ALERTS,
            key=alert.data.incident_id.encode("utf-8"),
            value=encoded,
        )
        producer.poll(0)
        self._incident_buf.append(
            (
                alert.data.incident_id,
                alert.data.case_id,
                alert.data.system,
                alert.data.severity,
                alert.data.detected_at,
                alert.data.affected_services,
                alert.data.trigger_signals,
                Jsonb(payload),
            )
        )
        logger.info(
            "incident_alert_emitted",
            incident_id=alert.data.incident_id,
            case_id=alert.data.case_id,
            services=alert.data.affected_services,
            signals=alert.data.trigger_signals,
        )

    def run(
        self,
        *,
        idle_timeout_seconds: float | None = None,
        auto_offset_reset: str = "earliest",
    ) -> ConsumerStats:
        """Consume telemetry topics until idle timeout expires (or indefinitely if None)."""
        consumer = Consumer(
            {
                "bootstrap.servers": self._bootstrap_servers,
                "group.id": self._group_id,
                "auto.offset.reset": auto_offset_reset,
                "enable.auto.commit": True,
            }
        )
        alert_producer = Producer(
            {"bootstrap.servers": self._bootstrap_servers, "client.id": f"{self._group_id}-alerts"}
        )
        consumer.subscribe([TOPIC_METRICS, TOPIC_LOGS, TOPIC_TRACES])

        counts = {"metrics": 0, "logs": 0, "traces": 0, "alerts": 0}
        last_msg_at = time.monotonic()

        try:
            with psycopg.connect(self._dsn, connect_timeout=5) as conn:
                while True:
                    msg = consumer.poll(timeout=0.5)
                    if msg is None:
                        self._flush_buffers(conn)
                        if (
                            idle_timeout_seconds is not None
                            and (time.monotonic() - last_msg_at) >= idle_timeout_seconds
                        ):
                            break
                        continue

                    if msg.error():
                        logger.warning("kafka_consumer_error", error=str(msg.error()))
                        continue

                    last_msg_at = time.monotonic()
                    topic = str(msg.topic())
                    raw_value = msg.value()
                    if raw_value is None:
                        continue
                    data = json.loads(raw_value.decode("utf-8"))
                    alert: CloudEventAlert | None = None

                    if topic == TOPIC_METRICS:
                        metric_ev = MetricEvent.model_validate(data)
                        self._metric_buf.append(
                            (
                                metric_ev.case_id,
                                metric_ev.system,
                                metric_ev.timestamp,
                                metric_ev.service,
                                Jsonb(metric_ev.metrics),
                            )
                        )
                        counts["metrics"] += 1
                        alert = self._detector.evaluate_metric(metric_ev)
                    elif topic == TOPIC_LOGS:
                        log_ev = LogEvent.model_validate(data)
                        self._log_buf.append(
                            (
                                log_ev.case_id,
                                log_ev.system,
                                log_ev.timestamp,
                                log_ev.container_name,
                                log_ev.message,
                            )
                        )
                        counts["logs"] += 1
                        alert = self._detector.evaluate_log(log_ev)
                    elif topic == TOPIC_TRACES:
                        trace_ev = TraceSpanEvent.model_validate(data)
                        self._trace_buf.append(
                            (
                                trace_ev.case_id,
                                trace_ev.system,
                                trace_ev.timestamp,
                                trace_ev.trace_id,
                                trace_ev.span_id,
                                trace_ev.parent_span_id,
                                trace_ev.service_name,
                                trace_ev.method_name,
                                trace_ev.operation_name,
                                trace_ev.duration_ms,
                                trace_ev.status_code,
                            )
                        )
                        counts["traces"] += 1
                        alert = self._detector.evaluate_trace(trace_ev)

                    STREAMING_EVENTS_TOTAL.labels(topic=topic).inc()

                    if alert is not None:
                        self._publish_alert(alert_producer, alert)
                        counts["alerts"] += 1
                        self._flush_buffers(conn)
                    elif (
                        len(self._metric_buf) + len(self._log_buf) + len(self._trace_buf)
                        >= self._batch_size
                    ):
                        self._flush_buffers(conn)

                self._flush_buffers(conn)
        finally:
            alert_producer.flush(10.0)
            consumer.close()

        return ConsumerStats(
            metrics_ingested=counts["metrics"],
            logs_ingested=counts["logs"],
            traces_ingested=counts["traces"],
            alerts_emitted=counts["alerts"],
        )
