"""Chronological Kafka telemetry replay producer strictly scoped to the 20% held-out split."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import structlog
from confluent_kafka import Producer

from packages.common.schemas import LogEvent, MetricEvent, SplitManifest, TraceSpanEvent
from packages.rag.log_miner import _ERROR_PATTERN
from services.pipeline.baselines import parse_metric_column
from services.streaming.topics import TOPIC_LOGS, TOPIC_METRICS, TOPIC_TRACES

logger = structlog.get_logger(__name__)

DEFAULT_PRE_WINDOW_SEC = 120
DEFAULT_POST_WINDOW_SEC = 300
DEFAULT_MAX_NORMAL_LOGS = 800
DEFAULT_MAX_NORMAL_TRACES = 1500
_SLOW_SPAN_US_THRESHOLD = 200_000.0  # 200 ms

EventPublisher = Callable[[str, str, dict[str, Any]], None]


@dataclass(frozen=True)
class ReplayEnvelope:
    """Single chronological event ready for publication to Kafka."""

    event_time_sec: float
    topic: str
    key: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class ReplaySummary:
    """Counts of telemetry events emitted during a case replay."""

    case_id: str
    metrics_sent: int
    logs_sent: int
    traces_sent: int
    elapsed_seconds: float


def _is_finite_number(val: Any) -> bool:
    if val is None or pd.isna(val):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _load_metric_envelopes(
    *,
    case_id: str,
    system: str,
    metrics_path: Path,
    window_start: int | None,
    window_end: int | None,
) -> list[ReplayEnvelope]:
    df = pd.read_parquet(metrics_path)
    if window_start is not None:
        df = df[df["time"] >= window_start]
    if window_end is not None:
        df = df[df["time"] <= window_end]

    service_cols: dict[str, list[tuple[str, str]]] = {}
    for col in df.columns:
        parsed = parse_metric_column(str(col))
        if parsed is not None:
            service, metric_name = parsed
            service_cols.setdefault(service, []).append((str(col), metric_name))

    envelopes: list[ReplayEnvelope] = []
    rows: list[dict[Any, Any]] = df.to_dict(orient="records")
    for row_dict in rows:
        ts = int(row_dict["time"])
        for service, col_pairs in service_cols.items():
            metrics = {
                metric_name: float(row_dict[col_name])
                for col_name, metric_name in col_pairs
                if _is_finite_number(row_dict[col_name])
            }
            if not metrics:
                continue
            event = MetricEvent(
                case_id=case_id,
                system=system,
                timestamp=ts,
                service=service,
                metrics=metrics,
            )
            envelopes.append(
                ReplayEnvelope(
                    event_time_sec=float(ts),
                    topic=TOPIC_METRICS,
                    key=f"{case_id}:{service}",
                    payload=event.model_dump(mode="json"),
                )
            )
    return envelopes


def _load_log_envelopes(
    *,
    case_id: str,
    system: str,
    logs_path: Path,
    window_start: int | None,
    window_end: int | None,
    full_raw: bool,
    max_normal_logs: int,
) -> list[ReplayEnvelope]:
    if not logs_path.exists():
        return []
    df = pd.read_parquet(logs_path)
    if window_start is not None:
        df = df[df["timestamp"] >= window_start]
    if window_end is not None:
        df = df[df["timestamp"] <= window_end]
    if df.empty:
        return []

    if not full_raw:
        messages = df["message"].fillna("").astype(str)
        is_error = messages.str.contains(_ERROR_PATTERN, na=False)
        error_df = df[is_error]
        normal_df = df[~is_error]
        if len(normal_df) > max_normal_logs:
            # Uniform stride sampling keeps pre- and post-fault normal cadence representative.
            step = max(1, len(normal_df) // max_normal_logs)
            normal_df = normal_df.iloc[::step].head(max_normal_logs)
        df = pd.concat([error_df, normal_df], ignore_index=True)

    envelopes: list[ReplayEnvelope] = []
    rows: list[dict[Any, Any]] = df.to_dict(orient="records")
    for row in rows:
        ts = int(row["timestamp"])
        container = str(row["container_name"])
        message = str(row.get("message") or "")
        event = LogEvent(
            case_id=case_id,
            system=system,
            timestamp=ts,
            container_name=container,
            message=message,
        )
        envelopes.append(
            ReplayEnvelope(
                event_time_sec=float(ts),
                topic=TOPIC_LOGS,
                key=f"{case_id}:{container}",
                payload=event.model_dump(mode="json"),
            )
        )
    return envelopes


def _load_trace_envelopes(
    *,
    case_id: str,
    system: str,
    traces_path: Path,
    window_start: int | None,
    window_end: int | None,
    full_raw: bool,
    max_normal_traces: int,
) -> list[ReplayEnvelope]:
    if not traces_path.exists():
        return []
    df = pd.read_parquet(traces_path)
    if window_start is not None:
        df = df[df["startTimeMillis"] >= window_start * 1000]
    if window_end is not None:
        df = df[df["startTimeMillis"] <= window_end * 1000]
    if df.empty:
        return []

    if not full_raw:
        status_col = df["statusCode"]
        is_error = status_col.notna() & (~status_col.isin([0, 200]))
        is_slow = (
            pd.to_numeric(df["duration"], errors="coerce").fillna(0) >= _SLOW_SPAN_US_THRESHOLD
        )
        important_df = df[is_error | is_slow]
        normal_df = df[~(is_error | is_slow)]
        if len(normal_df) > max_normal_traces:
            step = max(1, len(normal_df) // max_normal_traces)
            normal_df = normal_df.iloc[::step].head(max_normal_traces)
        df = pd.concat([important_df, normal_df], ignore_index=True)

    envelopes: list[ReplayEnvelope] = []
    rows: list[dict[Any, Any]] = df.to_dict(orient="records")
    for row in rows:
        start_ms = int(row["startTimeMillis"])
        duration_us = float(row.get("duration") or 0.0)
        raw_status = row.get("statusCode")
        status_code = None if (raw_status is None or pd.isna(raw_status)) else int(raw_status)
        raw_parent = row.get("parentSpanID")
        parent_id = None if (raw_parent is None or pd.isna(raw_parent)) else str(raw_parent)
        raw_method = row.get("methodName")
        method_name = None if (raw_method is None or pd.isna(raw_method)) else str(raw_method)
        raw_op = row.get("operationName")
        operation_name = None if (raw_op is None or pd.isna(raw_op)) else str(raw_op)
        trace_id = str(row["traceID"])

        event = TraceSpanEvent(
            case_id=case_id,
            system=system,
            timestamp=start_ms,
            trace_id=trace_id,
            span_id=str(row["spanID"]),
            parent_span_id=parent_id,
            service_name=str(row["serviceName"]),
            method_name=method_name,
            operation_name=operation_name,
            duration_ms=max(0.0, duration_us / 1000.0),
            status_code=status_code,
        )
        envelopes.append(
            ReplayEnvelope(
                event_time_sec=start_ms / 1000.0,
                topic=TOPIC_TRACES,
                key=f"{case_id}:{trace_id}",
                payload=event.model_dump(mode="json"),
            )
        )
    return envelopes


def build_replay_events(
    *,
    case_id: str,
    system: str,
    raw_dir: Path,
    inject_time: int | None = None,
    full_raw: bool = False,
    pre_window_sec: int = DEFAULT_PRE_WINDOW_SEC,
    post_window_sec: int = DEFAULT_POST_WINDOW_SEC,
    max_normal_logs: int = DEFAULT_MAX_NORMAL_LOGS,
    max_normal_traces: int = DEFAULT_MAX_NORMAL_TRACES,
) -> list[ReplayEnvelope]:
    """Load and chronologically interleave metrics, logs, and traces for one RCAEval case."""
    case_dir = raw_dir / case_id
    if not case_dir.exists():
        raise FileNotFoundError(f"Case directory not found: {case_dir}")

    # Keep all metrics in focused mode (only ~1,441 rows) while focusing high-volume logs/traces
    # around `inject_time` so interactive local Kafka replays finish in seconds without dropping faults.
    win_start = (
        (inject_time - pre_window_sec) if (inject_time is not None and not full_raw) else None
    )
    win_end = (
        (inject_time + post_window_sec) if (inject_time is not None and not full_raw) else None
    )

    envelopes: list[ReplayEnvelope] = []
    envelopes.extend(
        _load_metric_envelopes(
            case_id=case_id,
            system=system,
            metrics_path=case_dir / "metrics.parquet",
            window_start=None,
            window_end=None,
        )
    )
    envelopes.extend(
        _load_log_envelopes(
            case_id=case_id,
            system=system,
            logs_path=case_dir / "logs.parquet",
            window_start=win_start,
            window_end=win_end,
            full_raw=full_raw,
            max_normal_logs=max_normal_logs,
        )
    )
    envelopes.extend(
        _load_trace_envelopes(
            case_id=case_id,
            system=system,
            traces_path=case_dir / "traces.parquet",
            window_start=win_start,
            window_end=win_end,
            full_raw=full_raw,
            max_normal_traces=max_normal_traces,
        )
    )
    envelopes.sort(key=lambda e: (e.event_time_sec, e.topic, e.key))
    return envelopes


def make_kafka_publisher(
    bootstrap_servers: str, client_id: str
) -> tuple[EventPublisher, Callable[[], None]]:
    """Create a librdkafka JSON publisher and matching flush callback."""
    producer = Producer({"bootstrap.servers": bootstrap_servers, "client.id": client_id})

    def _publish(topic: str, key: str, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        try:
            producer.produce(topic=topic, key=key.encode("utf-8"), value=encoded)
        except BufferError:
            producer.poll(0.1)
            producer.produce(topic=topic, key=key.encode("utf-8"), value=encoded)
        producer.poll(0)

    def _flush() -> None:
        producer.flush(15.0)

    return _publish, _flush


def replay_case(
    *,
    case_id: str,
    system: str,
    raw_dir: Path,
    manifest: SplitManifest,
    inject_time: int | None = None,
    speed: float = 20.0,
    full_raw: bool = False,
    allow_train: bool = False,
    publisher: EventPublisher,
    flush: Callable[[], None] | None = None,
) -> ReplaySummary:
    """Replay a held-out 20% incident's telemetry chronologically via `publisher`.

    Refuses cases outside `manifest.test_cases` by default so live replay demos and
    streaming benchmarks strictly exercise unseen incidents.
    """
    if not allow_train and case_id not in set(manifest.test_cases):
        raise ValueError(
            f"Case '{case_id}' is not in held-out test_cases (pass allow_train=True to override)"
        )

    envelopes = build_replay_events(
        case_id=case_id,
        system=system,
        raw_dir=raw_dir,
        inject_time=inject_time,
        full_raw=full_raw,
    )

    start_wall = time.perf_counter()
    prev_event_time: float | None = None
    counts = {TOPIC_METRICS: 0, TOPIC_LOGS: 0, TOPIC_TRACES: 0}

    for env in envelopes:
        if speed > 0 and prev_event_time is not None:
            delta = env.event_time_sec - prev_event_time
            if delta > 0:
                # Cap individual inter-event sleeps so sparse gaps never stall interactive demos.
                time.sleep(min(delta / speed, 0.25))
        publisher(env.topic, env.key, env.payload)
        counts[env.topic] += 1
        prev_event_time = env.event_time_sec

    if flush is not None:
        flush()

    elapsed = time.perf_counter() - start_wall
    summary = ReplaySummary(
        case_id=case_id,
        metrics_sent=counts[TOPIC_METRICS],
        logs_sent=counts[TOPIC_LOGS],
        traces_sent=counts[TOPIC_TRACES],
        elapsed_seconds=round(elapsed, 3),
    )
    logger.info(
        "kafka_replay_complete",
        case_id=summary.case_id,
        metrics=summary.metrics_sent,
        logs=summary.logs_sent,
        traces=summary.traces_sent,
        elapsed_s=summary.elapsed_seconds,
    )
    return summary
