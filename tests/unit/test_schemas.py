"""Seam tests for SplitManifest leakage guards and CloudEvents v1.0 alert contracts."""

import pytest
from pydantic import ValidationError

from packages.common.schemas import (
    CloudEventAlert,
    DatasetProfile,
    IncidentAlertData,
    MetricEvent,
    SplitManifest,
    TraceSpanEvent,
)


@pytest.mark.unit
def test_split_manifest_accepts_disjoint_train_and_test_cases() -> None:
    manifest = SplitManifest(
        profile=DatasetProfile.DEV,
        train_cases=["re2_ob_cpu_1", "re2_ob_mem_1"],
        test_cases=["re2_ob_cpu_2"],
    )

    assert set(manifest.train_cases).isdisjoint(set(manifest.test_cases))


@pytest.mark.unit
def test_split_manifest_rejects_overlapping_case_ids() -> None:
    with pytest.raises(ValidationError, match="Data leakage detected"):
        SplitManifest(
            profile=DatasetProfile.DEV,
            train_cases=["re2_ob_cpu_1", "re2_ob_mem_1"],
            test_cases=["re2_ob_mem_1", "re2_ob_cpu_2"],
        )


@pytest.mark.unit
def test_split_manifest_rejects_duplicate_ids_within_split() -> None:
    with pytest.raises(ValidationError, match="Duplicate case IDs"):
        SplitManifest(
            profile=DatasetProfile.DEV,
            train_cases=["re2_ob_cpu_1", "re2_ob_cpu_1"],
            test_cases=["re2_ob_cpu_2"],
        )


@pytest.mark.unit
def test_cloud_event_alert_serializes_required_v1_attributes() -> None:
    alert = CloudEventAlert(
        data=IncidentAlertData(
            case_id="re2_ob_cart_cpu_1",
            system="online-boutique",
            affected_services=["frontend", "cartservice"],
            trigger_signals=["cartservice.cpu_usage z=6.4"],
        )
    )

    payload = alert.model_dump(mode="json")

    assert payload["specversion"] == "1.0"
    assert payload["datacontenttype"] == "application/json"
    assert payload["type"] == "com.aegisrca.incident.detected.v1"
    assert payload["data"]["case_id"] == "re2_ob_cart_cpu_1"
    assert payload["data"]["affected_services"] == ["frontend", "cartservice"]


@pytest.mark.unit
def test_telemetry_events_reject_negative_duration_and_empty_metrics() -> None:
    with pytest.raises(ValidationError):
        MetricEvent(
            case_id="c1",
            system="sock-shop",
            timestamp=1700000000,
            service="orders",
            metrics={},
        )

    with pytest.raises(ValidationError):
        TraceSpanEvent(
            case_id="c1",
            system="sock-shop",
            timestamp=1700000000,
            trace_id="t1",
            span_id="s1",
            service_name="orders",
            duration_ms=-1.5,
            status_code=500,
        )


@pytest.mark.unit
def test_trace_span_accepts_nullable_status_and_operation_metadata() -> None:
    span = TraceSpanEvent(
        case_id="re2tt_ts-auth-service_cpu_2",
        system="tt",
        timestamp=1706022891000,
        trace_id="trace-1",
        span_id="span-1",
        parent_span_id="span-0",
        service_name="ts-auth-service",
        method_name="POST",
        operation_name="/api/v1/users/login",
        duration_ms=42.5,
        status_code=None,
    )

    assert span.status_code is None
    assert span.method_name == "POST"
    assert span.operation_name == "/api/v1/users/login"
