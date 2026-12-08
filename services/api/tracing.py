"""OpenTelemetry tracer initialization exporting spans to Arize Phoenix over HTTP OTLP."""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

_TRACING_CONFIGURED = False


def normalize_otlp_http_endpoint(endpoint: str) -> str:
    """Map default gRPC OTLP endpoint (:4317) to Arize Phoenix HTTP OTLP (:6006/v1/traces)."""
    cleaned = endpoint.strip().rstrip("/")
    if cleaned.endswith(":4317"):
        return f"{cleaned[:-5]}:6006/v1/traces"
    if not cleaned.endswith("/v1/traces"):
        return f"{cleaned}/v1/traces"
    return cleaned


def configure_tracing(
    *,
    service_name: str,
    otlp_endpoint: str | None,
    enabled: bool = True,
) -> bool:
    """Configure global OpenTelemetry SDK tracing once per process.

    Returns True when a new OTLP exporter was registered, or False when tracing is disabled
    or already configured.
    """
    global _TRACING_CONFIGURED
    if not enabled or _TRACING_CONFIGURED or not otlp_endpoint:
        return False

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(
        endpoint=normalize_otlp_http_endpoint(otlp_endpoint),
        timeout=3,
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _TRACING_CONFIGURED = True
    return True
