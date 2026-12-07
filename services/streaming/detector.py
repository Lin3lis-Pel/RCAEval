"""Multi-signal streaming anomaly detector emitting CNCF CloudEvents v1.0 incident alerts."""

from __future__ import annotations

import re
from collections import deque
from datetime import UTC, datetime

import psycopg
from prometheus_client import Counter

from packages.common.schemas import (
    CloudEventAlert,
    IncidentAlertData,
    LogEvent,
    MetricEvent,
    TraceSpanEvent,
)
from services.pipeline.baselines import BaselineKey, ServiceBaseline

INCIDENTS_DETECTED_TOTAL = Counter(
    "aegis_incidents_detected_total",
    "Total incident alerts emitted by the streaming anomaly detector.",
    ["system", "signal_type"],
)

# Stricter than Drain3's template error pattern: excludes generic WARN to avoid pre-fault noise.
_STRICT_LOG_ERROR_RE = re.compile(
    r"\b(?:error|fatal|exception|traceback|deadlineexceeded|unavailable|refused|"
    r"oomkilled|panic|segfault|500|502|503|504)\b",
    re.IGNORECASE,
)

_MIN_ROBUST_STD = 1e-3


def load_baselines(dsn: str) -> dict[BaselineKey, ServiceBaseline]:
    """Load 80%-split normal service baselines from PostgreSQL `service_baselines`."""
    baselines: dict[BaselineKey, ServiceBaseline] = {}
    with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT system, service, metric_name, mean, std, p50, p95, p99,
                   sample_count, source_case_count, source_case_ids
            FROM service_baselines
            """
        )
        for row in cur.fetchall():
            baseline = ServiceBaseline(
                system=str(row[0]),
                service=str(row[1]),
                metric_name=str(row[2]),
                mean=float(row[3]),
                std=float(row[4]),
                p50=float(row[5]),
                p95=float(row[6]),
                p99=float(row[7]),
                sample_count=int(row[8]),
                source_case_count=int(row[9]),
                source_case_ids=list(row[10] or []),
            )
            baselines[BaselineKey(baseline.system, baseline.service, baseline.metric_name)] = (
                baseline
            )
    return baselines


class AnomalyDetector:
    """Stateful 3-signal anomaly detector covering both RE2 infra and RE3 code-level faults.

    Combines sustained metric z-score spikes (guarded by `p99` and a robust dispersion floor
    so zero-inflated metrics do not false-alarm), trace gRPC/HTTP error bursts, and container
    error-log bursts, deduplicated per `case_id` via an event-time cooldown window.
    """

    def __init__(
        self,
        baselines: dict[BaselineKey, ServiceBaseline],
        *,
        z_threshold: float = 5.0,
        min_consecutive_breaches: int = 3,
        trace_error_threshold: int = 5,
        log_error_threshold: int = 20,
        window_seconds: int = 30,
        cooldown_seconds: int = 600,
    ) -> None:
        self._baselines = baselines
        self._z_threshold = z_threshold
        self._min_consecutive = min_consecutive_breaches
        self._trace_error_threshold = trace_error_threshold
        self._log_error_threshold = log_error_threshold
        self._window_seconds = window_seconds
        self._cooldown_seconds = cooldown_seconds

        self._metric_streaks: dict[tuple[str, str, str], int] = {}
        self._trace_errors: dict[tuple[str, str], deque[float]] = {}
        self._log_errors: dict[tuple[str, str], deque[float]] = {}
        self._last_alert_ts: dict[str, float] = {}

    def _in_cooldown(self, case_id: str, event_ts: float) -> bool:
        prev = self._last_alert_ts.get(case_id)
        # Use abs() so slightly out-of-order timestamps across Kafka partitions stay deduplicated.
        return prev is not None and abs(event_ts - prev) < self._cooldown_seconds

    def _emit_alert(
        self,
        *,
        case_id: str,
        system: str,
        event_ts: float,
        service: str,
        signal_type: str,
        trigger_signal: str,
    ) -> CloudEventAlert:
        self._last_alert_ts[case_id] = event_ts
        INCIDENTS_DETECTED_TOTAL.labels(system=system, signal_type=signal_type).inc()
        detected_dt = datetime.fromtimestamp(event_ts, tz=UTC)
        return CloudEventAlert(
            time=detected_dt,
            data=IncidentAlertData(
                case_id=case_id,
                system=system,
                detected_at=detected_dt,
                severity="high",
                affected_services=[service],
                trigger_signals=[trigger_signal],
            ),
        )

    def evaluate_metric(self, event: MetricEvent) -> CloudEventAlert | None:
        """Evaluate one service metric tick against 80% normal baselines."""
        event_ts = float(event.timestamp)
        if self._in_cooldown(event.case_id, event_ts):
            return None

        best_signal: tuple[float, str] | None = None
        for metric_name, value in event.metrics.items():
            baseline = self._baselines.get(BaselineKey(event.system, event.service, metric_name))
            if baseline is None:
                continue

            streak_key = (event.case_id, event.service, metric_name)
            # Floor dispersion with (p95 - p50) so zero-inflated metrics do not explode on tiny jitter.
            robust_scale = max(baseline.std, baseline.p95 - baseline.p50, _MIN_ROBUST_STD)
            z_score = (value - baseline.mean) / robust_scale

            if value > baseline.p99 and z_score >= self._z_threshold:
                streak = self._metric_streaks.get(streak_key, 0) + 1
                self._metric_streaks[streak_key] = streak
                if streak >= self._min_consecutive and (
                    best_signal is None or z_score > best_signal[0]
                ):
                    best_signal = (
                        z_score,
                        f"{event.service}.{metric_name} z={z_score:.1f} "
                        f"(val={value:.2f}, p99={baseline.p99:.2f})",
                    )
            else:
                self._metric_streaks[streak_key] = 0

        if best_signal is None:
            return None

        return self._emit_alert(
            case_id=event.case_id,
            system=event.system,
            event_ts=event_ts,
            service=event.service,
            signal_type="metric_zscore",
            trigger_signal=best_signal[1],
        )

    def evaluate_trace(self, event: TraceSpanEvent) -> CloudEventAlert | None:
        """Evaluate one trace span for gRPC/HTTP error bursts within the sliding window."""
        if event.status_code is None or event.status_code in (0, 200):
            return None

        event_ts = event.timestamp / 1000.0
        if self._in_cooldown(event.case_id, event_ts):
            return None

        key = (event.case_id, event.service_name)
        window = self._trace_errors.setdefault(key, deque())
        window.append(event_ts)
        cutoff = event_ts - self._window_seconds
        while window and window[0] < cutoff:
            window.popleft()

        if len(window) < self._trace_error_threshold:
            return None

        return self._emit_alert(
            case_id=event.case_id,
            system=event.system,
            event_ts=event_ts,
            service=event.service_name,
            signal_type="trace_errors",
            trigger_signal=(
                f"trace_errors:{event.service_name} count={len(window)}/{self._window_seconds}s "
                f"(status_code={event.status_code})"
            ),
        )

    def evaluate_log(self, event: LogEvent) -> CloudEventAlert | None:
        """Evaluate one container log line for strict error bursts within the sliding window."""
        if not _STRICT_LOG_ERROR_RE.search(event.message):
            return None

        event_ts = float(event.timestamp)
        if self._in_cooldown(event.case_id, event_ts):
            return None

        key = (event.case_id, event.container_name)
        window = self._log_errors.setdefault(key, deque())
        window.append(event_ts)
        cutoff = event_ts - self._window_seconds
        while window and window[0] < cutoff:
            window.popleft()

        if len(window) < self._log_error_threshold:
            return None

        return self._emit_alert(
            case_id=event.case_id,
            system=event.system,
            event_ts=event_ts,
            service=event.container_name,
            signal_type="log_errors",
            trigger_signal=(
                f"log_errors:{event.container_name} count={len(window)}/{self._window_seconds}s"
            ),
        )
