"""Multi-signal streaming anomaly detector emitting CNCF CloudEvents v1.0 incident alerts."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import NamedTuple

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


class _MetricBreach(NamedTuple):
    z_score: float
    signal_text: str


def _is_trace_error_code(status_code: int | None) -> bool:
    """Match gRPC non-OK error codes (1..16) or HTTP 5xx server faults without flagging 2xx/3xx/4xx."""
    if status_code is None:
        return False
    return (1 <= status_code <= 16) or status_code >= 500


class AnomalyDetector:
    """Stateful 3-signal anomaly detector covering both RE2 infra and RE3 code-level faults.

    Combines sustained metric z-score spikes (guarded by `p99` and a robust dispersion floor
    so zero-inflated metrics do not false-alarm), trace gRPC/HTTP-5xx error bursts, and
    container error-log bursts. Cooldown is scoped per `(case_id, signal_type)` so a noisy
    secondary signal never masks an independent metric or trace alert.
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
        self._trace_errors: dict[tuple[str, str], list[float]] = {}
        self._log_errors: dict[tuple[str, str], list[float]] = {}
        self._last_alert_ts: dict[tuple[str, str], float] = {}

    def _in_cooldown(self, case_id: str, signal_type: str, event_ts: float) -> bool:
        prev = self._last_alert_ts.get((case_id, signal_type))
        # Use abs() so slightly out-of-order timestamps across Kafka partitions stay deduplicated.
        return prev is not None and abs(event_ts - prev) < self._cooldown_seconds

    def _record_burst_event(
        self,
        store: dict[tuple[str, str], list[float]],
        key: tuple[str, str],
        event_ts: float,
    ) -> int:
        """Append `event_ts` and retain timestamps within `window_seconds` of the latest watermark.

        Evicting relative to the watermark (max timestamp) rather than FIFO head preserves
        accurate burst counts even when spans arrive out of order across Kafka partitions.
        """
        bucket = store.setdefault(key, [])
        bucket.append(event_ts)
        watermark = max(bucket)
        cutoff = watermark - self._window_seconds
        pruned = [ts for ts in bucket if ts >= cutoff]
        store[key] = pruned
        return len(pruned)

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
        self._last_alert_ts[(case_id, signal_type)] = event_ts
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
        if self._in_cooldown(event.case_id, "metric_zscore", event_ts):
            return None

        best: _MetricBreach | None = None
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
                if streak >= self._min_consecutive and (best is None or z_score > best.z_score):
                    best = _MetricBreach(
                        z_score=z_score,
                        signal_text=(
                            f"{event.service}.{metric_name} z={z_score:.1f} "
                            f"(val={value:.2f}, p99={baseline.p99:.2f})"
                        ),
                    )
            else:
                self._metric_streaks[streak_key] = 0

        if best is None:
            return None

        return self._emit_alert(
            case_id=event.case_id,
            system=event.system,
            event_ts=event_ts,
            service=event.service,
            signal_type="metric_zscore",
            trigger_signal=best.signal_text,
        )

    def evaluate_trace(self, event: TraceSpanEvent) -> CloudEventAlert | None:
        """Evaluate one trace span for gRPC (1..16) or HTTP 5xx error bursts."""
        if not _is_trace_error_code(event.status_code):
            return None

        event_ts = event.timestamp / 1000.0
        if self._in_cooldown(event.case_id, "trace_errors", event_ts):
            return None

        count = self._record_burst_event(
            self._trace_errors, (event.case_id, event.service_name), event_ts
        )
        if count < self._trace_error_threshold:
            return None

        return self._emit_alert(
            case_id=event.case_id,
            system=event.system,
            event_ts=event_ts,
            service=event.service_name,
            signal_type="trace_errors",
            trigger_signal=(
                f"trace_errors:{event.service_name} count={count}/{self._window_seconds}s "
                f"(status_code={event.status_code})"
            ),
        )

    def evaluate_log(self, event: LogEvent) -> CloudEventAlert | None:
        """Evaluate one container log line for strict error bursts within the sliding window."""
        if not _STRICT_LOG_ERROR_RE.search(event.message):
            return None

        event_ts = float(event.timestamp)
        if self._in_cooldown(event.case_id, "log_errors", event_ts):
            return None

        count = self._record_burst_event(
            self._log_errors, (event.case_id, event.container_name), event_ts
        )
        if count < self._log_error_threshold:
            return None

        return self._emit_alert(
            case_id=event.case_id,
            system=event.system,
            event_ts=event_ts,
            service=event.container_name,
            signal_type="log_errors",
            trigger_signal=(
                f"log_errors:{event.container_name} count={count}/{self._window_seconds}s"
            ),
        )
