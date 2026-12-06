"""Core domain contracts for dataset splits, Kafka telemetry, and CloudEvents alerts."""

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class DatasetProfile(StrEnum):
    """Dataset sizing profile controlling local iteration speed vs full benchmark scale."""

    DEV = "dev"
    FULL = "full"


class SplitManifest(BaseModel):
    """Deterministic stratified 80/20 split manifest with built-in leakage prevention."""

    profile: DatasetProfile
    seed: int = 42
    train_cases: list[str] = Field(min_length=1)
    test_cases: list[str] = Field(min_length=1)
    stratify_by: tuple[str, str] = ("system", "fault")

    @model_validator(mode="after")
    def validate_zero_leakage(self) -> "SplitManifest":
        """Enforce strict disjointness and uniqueness between historical and live-test cases.

        Because historical cases populate service baselines and postmortem retrieval indexes,
        any overlap with the held-out set invalidates benchmark accuracy metrics.
        """
        train_set = set(self.train_cases)
        test_set = set(self.test_cases)

        if len(train_set) != len(self.train_cases):
            raise ValueError("Duplicate case IDs detected in train_cases")
        if len(test_set) != len(self.test_cases):
            raise ValueError("Duplicate case IDs detected in test_cases")

        overlap = sorted(train_set & test_set)
        if overlap:
            raise ValueError(
                f"Data leakage detected: cases appear in both train and test splits: {overlap}"
            )
        return self


class MetricEvent(BaseModel):
    """Telemetry payload published to Kafka topic `telemetry.metrics`."""

    case_id: str = Field(min_length=1)
    system: str = Field(min_length=1)
    timestamp: int = Field(ge=0)
    service: str = Field(min_length=1)
    metrics: dict[str, float] = Field(min_length=1)


class LogEvent(BaseModel):
    """Telemetry payload published to Kafka topic `telemetry.logs`."""

    case_id: str = Field(min_length=1)
    system: str = Field(min_length=1)
    timestamp: int = Field(ge=0)
    container_name: str = Field(min_length=1)
    message: str


class TraceSpanEvent(BaseModel):
    """Telemetry payload published to Kafka topic `telemetry.traces`.

    RCAEval traces store Unix milliseconds in `startTimeMillis`, duration in microseconds
    (normalized to `duration_ms` on ingest), and nullable status codes (gRPC codes in Online
    Boutique, frequently null in Train Ticket).
    """

    case_id: str = Field(min_length=1)
    system: str = Field(min_length=1)
    timestamp: int = Field(ge=0)
    trace_id: str = Field(min_length=1)
    span_id: str = Field(min_length=1)
    parent_span_id: str | None = None
    service_name: str = Field(min_length=1)
    method_name: str | None = None
    operation_name: str | None = None
    duration_ms: float = Field(ge=0.0)
    status_code: int | None = Field(default=None, ge=0)


class IncidentAlertData(BaseModel):
    """Domain payload inside a CloudEvents v1.0 alert emitted on `incidents.alerts`."""

    incident_id: str = Field(default_factory=lambda: str(uuid4()))
    case_id: str = Field(min_length=1)
    system: str = Field(min_length=1)
    detected_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    severity: str = Field(default="high")
    affected_services: list[str] = Field(min_length=1)
    trigger_signals: list[str] = Field(min_length=1)


class CloudEventAlert(BaseModel):
    """CNCF CloudEvents v1.0 JSON envelope for incident alerts."""

    specversion: str = Field(default="1.0", pattern=r"^1\.0$")
    id: str = Field(default_factory=lambda: str(uuid4()))
    source: str = Field(default="/services/streaming/anomaly-detector")
    type: str = Field(default="com.aegisrca.incident.detected.v1")
    time: datetime = Field(default_factory=lambda: datetime.now(UTC))
    datacontenttype: str = Field(default="application/json")
    data: IncidentAlertData
