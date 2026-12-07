"""Seam tests for chronological 20%-split Kafka telemetry replay producer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from packages.common.schemas import DatasetProfile, SplitManifest
from services.streaming.replay_producer import replay_case


def _write_synthetic_case(raw_dir: Path, case_id: str) -> None:
    case_dir = raw_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {"time": 1000, "cartservice_cpu": 10.0, "cartservice_mem": 200.0},
            {"time": 1005, "cartservice_cpu": 95.0, "cartservice_mem": 210.0},
        ]
    ).to_parquet(case_dir / "metrics.parquet", index=False)

    pd.DataFrame(
        [
            {"timestamp": 1001, "container_name": "cartservice", "message": "INFO healthcheck ok"},
            {
                "timestamp": 1006,
                "container_name": "cartservice",
                "message": "ERROR DeadlineExceeded talking to redis",
            },
        ]
    ).to_parquet(case_dir / "logs.parquet", index=False)

    # Note RCAEval traces store `time` as "HH:MM", Unix ms in `startTimeMillis`, and duration in us.
    pd.DataFrame(
        [
            {
                "time": "12:00",
                "traceID": "t-1",
                "spanID": "s-1",
                "serviceName": "checkoutservice",
                "methodName": "POST",
                "operationName": "/checkout",
                "parentSpanID": None,
                "startTimeMillis": 1002500,
                "startTime": 1002500000,
                "duration": 15000,
                "statusCode": None,
            },
            {
                "time": "12:00",
                "traceID": "t-2",
                "spanID": "s-2",
                "serviceName": "cartservice",
                "methodName": "GetCart",
                "operationName": "hipstershop.CartService/GetCart",
                "parentSpanID": "s-1",
                "startTimeMillis": 1005500,
                "startTime": 1005500000,
                "duration": 2500000,
                "statusCode": 4,
            },
        ]
    ).to_parquet(case_dir / "traces.parquet", index=False)


@pytest.mark.unit
def test_replay_case_orders_events_chronologically_and_normalizes_traces(tmp_path: Path) -> None:
    case_id = "re2ob_cartservice_cpu_2"
    _write_synthetic_case(tmp_path, case_id)
    manifest = SplitManifest(
        profile=DatasetProfile.DEV,
        train_cases=["re2ob_cartservice_cpu_1"],
        test_cases=[case_id],
    )

    published: list[tuple[str, str, dict[str, object]]] = []

    def fake_publisher(topic: str, key: str, payload: dict[str, object]) -> None:
        published.append((topic, key, payload))

    summary = replay_case(
        case_id=case_id,
        system="ob",
        raw_dir=tmp_path,
        manifest=manifest,
        inject_time=1004,
        speed=0.0,
        publisher=fake_publisher,
    )

    assert summary.metrics_sent == 2
    assert summary.logs_sent == 2
    assert summary.traces_sent == 2
    assert len(published) == 6

    topics_in_order = [t for t, _, _ in published]
    assert topics_in_order == [
        "telemetry.metrics",
        "telemetry.logs",
        "telemetry.traces",
        "telemetry.metrics",
        "telemetry.traces",
        "telemetry.logs",
    ]

    # Verify microsecond -> millisecond duration conversion and nullable statusCode handling.
    first_trace = published[2][2]
    second_trace = published[4][2]
    assert first_trace["duration_ms"] == pytest.approx(15.0)
    assert first_trace["status_code"] is None
    assert second_trace["duration_ms"] == pytest.approx(2500.0)
    assert second_trace["status_code"] == 4
    assert published[0][1] == f"{case_id}:cartservice"
    assert published[4][1] == f"{case_id}:t-2"


@pytest.mark.unit
def test_replay_case_refuses_train_cases_by_default(tmp_path: Path) -> None:
    manifest = SplitManifest(
        profile=DatasetProfile.DEV,
        train_cases=["re2ob_cartservice_cpu_1"],
        test_cases=["re2ob_cartservice_cpu_2"],
    )

    with pytest.raises(ValueError, match="held-out test_cases"):
        replay_case(
            case_id="re2ob_cartservice_cpu_1",
            system="ob",
            raw_dir=tmp_path,
            manifest=manifest,
            speed=0.0,
            publisher=lambda _t, _k, _p: None,
        )
