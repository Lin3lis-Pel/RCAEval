"""Kafka alert consumer auto-triggering LangGraph RCA investigations on `incidents.alerts`."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import structlog
from confluent_kafka import Consumer

from packages.common.schemas import CloudEventAlert, IncidentAlertData
from services.api.agent.graph import InvestigationOutcome
from services.streaming.topics import TOPIC_ALERTS

logger = structlog.get_logger(__name__)

InvestigationRunner = Callable[[IncidentAlertData], InvestigationOutcome]


class AlertConsumerService:
    """Consumes CloudEvents v1.0 alerts from Kafka and dispatches deduplicated investigations."""

    def __init__(
        self,
        *,
        run_investigation: InvestigationRunner,
        bootstrap_servers: str = "localhost:9092",
        group_id: str = "aegis-rca-agent-worker",
        topic: str = TOPIC_ALERTS,
    ) -> None:
        self._run_investigation = run_investigation
        self._bootstrap_servers = bootstrap_servers
        self._group_id = group_id
        self._topic = topic
        self._seen_incidents: set[str] = set()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def handle_cloudevent_bytes(self, raw_payload: bytes | str) -> InvestigationOutcome | None:
        """Validate a CloudEvent alert message and trigger investigation once per incident_id."""
        text = raw_payload.decode("utf-8") if isinstance(raw_payload, bytes) else raw_payload
        event = CloudEventAlert.model_validate_json(text)
        alert = event.data

        if alert.incident_id in self._seen_incidents:
            logger.info("alert_duplicate_skipped", incident_id=alert.incident_id)
            return None

        logger.info(
            "alert_investigation_started",
            incident_id=alert.incident_id,
            case_id=alert.case_id,
            system=alert.system,
        )
        # Mark seen only after investigation completes so transient failures remain retryable.
        outcome = self._run_investigation(alert)
        self._seen_incidents.add(alert.incident_id)
        return outcome

    def poll_once(
        self, consumer: Any, *, timeout_seconds: float = 1.0
    ) -> InvestigationOutcome | None:
        """Poll one message from a confluent-kafka Consumer and commit offset only after success."""
        msg = consumer.poll(timeout_seconds)
        if msg is None or msg.error():
            return None
        value = msg.value()
        if not value:
            return None
        outcome = self.handle_cloudevent_bytes(value)
        if hasattr(consumer, "commit"):
            consumer.commit(message=msg, asynchronous=False)
        return outcome

    def _run_loop(self) -> None:
        consumer = Consumer(
            {
                "bootstrap.servers": self._bootstrap_servers,
                "group.id": self._group_id,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
                "max.poll.interval.ms": 600_000,
            }
        )
        consumer.subscribe([self._topic])
        try:
            while not self._stop_event.is_set():
                try:
                    self.poll_once(consumer, timeout_seconds=1.0)
                except Exception as exc:
                    logger.warning("alert_consumer_poll_error", error=str(exc))
        finally:
            consumer.close()

    def start_background(self) -> None:
        """Start the Kafka consumer loop on a daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="aegis-alert-consumer",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the background consumer loop to exit cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
