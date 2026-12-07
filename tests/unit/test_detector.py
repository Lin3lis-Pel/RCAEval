"""Seam tests for multi-signal streaming anomaly detection and CloudEvents v1.0 alerting."""

from __future__ import annotations

import pytest

from packages.common.schemas import LogEvent, MetricEvent, TraceSpanEvent
from services.pipeline.baselines import BaselineKey, ServiceBaseline
from services.streaming.detector import AnomalyDetector


def _make_baselines() -> dict[BaselineKey, ServiceBaseline]:
    return {
        BaselineKey("ob", "cartservice", "cpu"): ServiceBaseline(
            system="ob",
            service="cartservice",
            metric_name="cpu",
            mean=10.0,
            std=1.5,
            p50=10.0,
            p95=12.5,
            p99=14.0,
            sample_count=500,
            source_case_count=5,
            source_case_ids=["train_1"],
        )
    }


@pytest.mark.unit
def test_detector_suppresses_normal_traffic_fires_once_on_sustained_spike_and_cools_down() -> None:
    detector = AnomalyDetector(
        _make_baselines(),
        z_threshold=5.0,
        min_consecutive_breaches=3,
        cooldown_seconds=300,
    )

    # Normal pre-fault ticks plus one isolated blip must not trigger an alert.
    pre_values = [10.0, 11.2, 13.5, 40.0, 10.5, 11.0]
    for i, val in enumerate(pre_values):
        alert = detector.evaluate_metric(
            MetricEvent(
                case_id="re2ob_cart_cpu_2",
                system="ob",
                timestamp=1000 + i,
                service="cartservice",
                metrics={"cpu": val},
            )
        )
        assert alert is None

    # Sustained post-fault spike triggers a single CloudEvents v1.0 alert on the 3rd breach.
    alerts = []
    for i in range(6):
        alert = detector.evaluate_metric(
            MetricEvent(
                case_id="re2ob_cart_cpu_2",
                system="ob",
                timestamp=1010 + i,
                service="cartservice",
                metrics={"cpu": 92.0},
            )
        )
        if alert is not None:
            alerts.append(alert)

    assert len(alerts) == 1
    ev = alerts[0]
    assert ev.specversion == "1.0"
    assert ev.type == "com.aegisrca.incident.detected.v1"
    assert ev.data.case_id == "re2ob_cart_cpu_2"
    assert ev.data.affected_services == ["cartservice"]
    assert any("cartservice.cpu" in sig for sig in ev.data.trigger_signals)


@pytest.mark.unit
def test_detector_fires_on_re3_grpc_trace_error_burst() -> None:
    detector = AnomalyDetector({}, trace_error_threshold=3, window_seconds=30)

    fired = []
    for i in range(4):
        alert = detector.evaluate_trace(
            TraceSpanEvent(
                case_id="re3ob_adservice_f3_2",
                system="ob",
                timestamp=2000_000 + i * 1000,
                trace_id=f"tr-{i}",
                span_id=f"sp-{i}",
                service_name="adservice",
                duration_ms=12.0,
                status_code=12,  # gRPC UNIMPLEMENTED
            )
        )
        if alert is not None:
            fired.append(alert)

    assert len(fired) == 1
    assert fired[0].data.affected_services == ["adservice"]
    assert any("trace_errors" in sig for sig in fired[0].data.trigger_signals)


@pytest.mark.unit
def test_detector_fires_on_train_ticket_error_log_burst_when_metrics_flat() -> None:
    detector = AnomalyDetector({}, log_error_threshold=3, window_seconds=30)

    # Normal INFO logs never trigger.
    for i in range(5):
        assert (
            detector.evaluate_log(
                LogEvent(
                    case_id="re3tt_ts-auth-service_f1_1",
                    system="tt",
                    timestamp=3000 + i,
                    container_name="ts-auth-service",
                    message="INFO LOGIN USER ok",
                )
            )
            is None
        )

    fired = []
    for i in range(4):
        alert = detector.evaluate_log(
            LogEvent(
                case_id="re3tt_ts-auth-service_f1_1",
                system="tt",
                timestamp=3010 + i,
                container_name="ts-auth-service",
                message="ERROR NullPointerException in TokenServiceImpl",
            )
        )
        if alert is not None:
            fired.append(alert)

    assert len(fired) == 1
    assert fired[0].data.affected_services == ["ts-auth-service"]
    assert any("log_errors" in sig for sig in fired[0].data.trigger_signals)


@pytest.mark.unit
def test_detector_ignores_http_2xx_3xx_4xx_and_evicts_stale_out_of_order_spans() -> None:
    detector = AnomalyDetector({}, trace_error_threshold=3, window_seconds=30)

    # HTTP 201, 204, 302, 404 must not trigger server-fault alerts.
    for idx, code in enumerate((201, 204, 302, 404)):
        assert (
            detector.evaluate_trace(
                TraceSpanEvent(
                    case_id="re3ob_web_f1",
                    system="ob",
                    timestamp=1000_000 + idx * 1000,
                    trace_id=f"tr-ok-{idx}",
                    span_id=f"sp-ok-{idx}",
                    service_name="frontend",
                    duration_ms=10.0,
                    status_code=code,
                )
            )
            is None
        )

    # Out-of-order HTTP 500 spans separated by > 30s must not accumulate into a false burst.
    timestamps_ms = [1000_000, 1005_000, 1050_000, 1002_000]
    for idx, ts_ms in enumerate(timestamps_ms):
        assert (
            detector.evaluate_trace(
                TraceSpanEvent(
                    case_id="re3ob_web_f1",
                    system="ob",
                    timestamp=ts_ms,
                    trace_id=f"tr-500-{idx}",
                    span_id=f"sp-500-{idx}",
                    service_name="frontend",
                    duration_ms=10.0,
                    status_code=500,
                )
            )
            is None
        )
