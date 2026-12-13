"""Typed read-only diagnostic tools backing the AegisRCA MCP server.

All telemetry and knowledge-base access is constrained to parameterized queries over
PostgreSQL (`live_metrics`, `live_traces`, `live_logs`, `service_baselines`, and hybrid
RAG tables) — never raw arbitrary SQL or shell execution.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import psycopg
from pydantic import BaseModel, Field

from packages.common.policies import (
    CODE_GRPC_CODES as _CODE_GRPC_CODES,
)
from packages.common.policies import (
    FAMILY_DEFAULT_ACTIONS as _FAMILY_DEFAULT_ACTIONS,
)
from packages.common.policies import (
    FAULT_FAMILY_MAP as _FAULT_FAMILY_MAP,
)
from packages.common.policies import (
    FAULT_TO_ACTION_NAMES as _FAULT_ACTION_MAP,
)
from packages.common.policies import (
    GRPC_CODE_LABELS as _GRPC_CODE_LABELS,
)
from packages.common.policies import (
    NETWORK_GRPC_CODES as _NETWORK_GRPC_CODES,
)
from packages.rag.log_miner import (
    ERROR_LOG_PATTERN,
    build_drain3_miner,
    is_error_log,
    stable_template_id,
)
from packages.rag.retriever import (
    ALL_COLLECTIONS,
    CollectionName,
    RetrievalMode,
    SearchHit,
    build_lexical_tsquery,
)
from services.pipeline.baselines import BaselineKey, ServiceBaseline, load_baselines

_MAX_TRACE_ROWS = 20_000
_MAX_LOG_ROWS = 5_000


def is_trace_error_code(status_code: int | None) -> bool:
    """Match gRPC non-OK error codes (1..16) or HTTP 5xx server faults."""
    if status_code is None:
        return False
    return (1 <= status_code <= 16) or status_code >= 500


@dataclass(frozen=True)
class LiveMetricRow:
    """One service metric tick stored in PostgreSQL `live_metrics`."""

    case_id: str
    system: str
    ts: int
    service: str
    metrics: dict[str, float]


@dataclass(frozen=True)
class LiveTraceRow:
    """One distributed trace span stored in PostgreSQL `live_traces`."""

    case_id: str
    system: str
    start_time_ms: int
    trace_id: str
    span_id: str
    parent_span_id: str | None
    service_name: str
    operation_name: str
    duration_ms: float
    status_code: int | None


@dataclass(frozen=True)
class LiveLogRow:
    """One container log line stored in PostgreSQL `live_logs`."""

    case_id: str
    system: str
    ts: int
    container_name: str
    message: str


class TelemetryRepository(Protocol):
    """Read-only persistence seam decoupling diagnostic analytics from PostgreSQL connections."""

    def fetch_baselines(self, system: str) -> dict[BaselineKey, ServiceBaseline]: ...

    def fetch_live_metrics(
        self,
        case_id: str,
        *,
        service: str | None = None,
        start_ts: int | None = None,
        end_ts: int | None = None,
    ) -> list[LiveMetricRow]: ...

    def fetch_live_traces(
        self,
        case_id: str,
        *,
        service: str | None = None,
        start_ts_ms: int | None = None,
        end_ts_ms: int | None = None,
    ) -> list[LiveTraceRow]: ...

    def fetch_live_logs(
        self,
        case_id: str,
        *,
        service: str | None = None,
        query: str | None = None,
        errors_only: bool = False,
        start_ts: int | None = None,
        end_ts: int | None = None,
        limit: int = 2000,
    ) -> list[LiveLogRow]: ...


class KnowledgeSearcher(Protocol):
    """Minimal hybrid-retrieval seam satisfied by `HybridRetriever`."""

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        system: str | None = None,
        collections: Sequence[CollectionName] = ALL_COLLECTIONS,
        top_k: int = 5,
        rerank: bool = False,
    ) -> list[SearchHit]: ...


class MetricAnomalyItem(BaseModel):
    """One anomalous `(service, metric_name)` series ranked against 80% normal baselines."""

    service: str
    metric_name: str
    peak_value: float
    peak_z_score: float
    peak_ts: int
    first_breach_ts: int
    breach_count: int
    baseline_mean: float
    baseline_p99: float
    baseline_ratio: float | None = None
    p99_ratio: float | None = None


class MetricAnomaliesResult(BaseModel):
    """Structured output of `query_metric_anomalies`."""

    case_id: str
    system: str | None
    total_rows_scanned: int
    anomalies: list[MetricAnomalyItem] = Field(default_factory=list)


class TraceOperationStat(BaseModel):
    """Latency and error statistics for one `(service, operation)` pair."""

    service: str
    operation: str
    span_count: int
    error_count: int
    error_rate: float
    p50_duration_ms: float
    p95_duration_ms: float
    max_duration_ms: float
    error_codes: list[int] = Field(default_factory=list)


class TraceErrorChain(BaseModel):
    """Propagated `parent_span_id -> span_id` error path terminating at the deepest failing leaf."""

    path: list[str]
    leaf_service: str
    leaf_operation: str
    leaf_status_code: int
    occurrences: int
    max_leaf_duration_ms: float
    sample_trace_id: str
    sample_span_id: str | None = None


class TraceBottlenecksResult(BaseModel):
    """Structured output of `query_trace_bottlenecks`."""

    case_id: str
    total_spans_scanned: int
    total_error_spans: int
    error_chains: list[TraceErrorChain] = Field(default_factory=list)
    failing_operations: list[TraceOperationStat] = Field(default_factory=list)
    slowest_operations: list[TraceOperationStat] = Field(default_factory=list)


class IncidentLogCluster(BaseModel):
    """Drain3-compressed log template cluster from live incident logs."""

    service: str
    template_id: str
    template_text: str
    count: int
    error_count: int
    error_rate: float
    first_ts: int
    last_ts: int
    sample_message: str


class IncidentLogsResult(BaseModel):
    """Structured output of `search_incident_logs`."""

    case_id: str
    total_matched_lines: int
    clusters: list[IncidentLogCluster] = Field(default_factory=list)


class KnowledgeHit(BaseModel):
    """Single hybrid-RAG hit returned by `search_knowledge_base`."""

    collection: CollectionName
    item_id: str
    title: str
    content: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeSearchResult(BaseModel):
    """Structured output of `search_knowledge_base`."""

    query: str
    mode: RetrievalMode
    system: str | None
    hits: list[KnowledgeHit] = Field(default_factory=list)


class TopologyEdge(BaseModel):
    """Directed RPC/HTTP dependency edge from `caller` to `callee`."""

    caller: str
    callee: str


class ServiceTopologyResult(BaseModel):
    """Structured output of `get_service_topology`."""

    system: str
    service: str | None = None
    services: list[str] = Field(default_factory=list)
    edges: list[TopologyEdge] = Field(default_factory=list)
    upstream_callers: list[str] = Field(default_factory=list)
    downstream_dependencies: list[str] = Field(default_factory=list)
    triage_notes: list[str] = Field(default_factory=list)


class ServiceSignalProfile(BaseModel):
    """Cross-modality signal profile for one service synthesized across metrics, traces, and logs."""

    service: str
    trace_error_count: int = 0
    grpc_error_codes: list[int] = Field(default_factory=list)
    max_trace_error_duration_ms: float = 0.0
    http_5xx_count: int = 0
    http_5xx_endpoints: list[str] = Field(default_factory=list)
    cpu_peak: float | None = None
    cpu_saturated: bool = False
    mem_peak_mb: float | None = None
    mem_ratio: float | None = None
    mem_saturated: bool = False
    disk_z: float | None = None
    disk_saturated: bool = False
    socket_z: float | None = None
    socket_saturated: bool = False
    latency_p90_s: float | None = None
    has_export_timeout: bool = False
    earliest_metric_ts: int | None = None
    is_stale_pre_fault: bool = False
    dominant_signal: str = "none"


class SignalCorrelationResult(BaseModel):
    """Structured output of `correlate_incident_signals` (Tool 6)."""

    system: str
    active_error_window_start_ts: int | None = None
    top_suspect_service: str | None = None
    likely_fault_family: Literal["code", "network", "resource", "unknown"] = "unknown"
    likely_fault_candidates: list[str] = Field(default_factory=list)
    top_suspect_margin: float = 1.0
    competing_fault_families: list[str] = Field(default_factory=list)
    modalities_present: list[str] = Field(default_factory=list)
    missing_modalities: list[str] = Field(default_factory=list)
    diagnostic_findings: list[str] = Field(default_factory=list)
    recommended_kb_query: str = ""
    service_profiles: list[ServiceSignalProfile] = Field(default_factory=list)


class HypothesisEvaluationResult(BaseModel):
    """Structured output of `evaluate_candidate_hypothesis` (Tool 7)."""

    verdict: Literal["aligned", "conflict"]
    conflicts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    suggested_service: str | None = None
    suggested_fault_family: str | None = None
    suggested_actions: list[str] = Field(default_factory=list)
    ambiguity_score: float = 0.0
    recommend_hitl: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    alternative_actions: list[str] = Field(default_factory=list)
    safe_to_write_memory: bool = True


class IncidentHypothesisAnalysisResult(BaseModel):
    """Unified output of `analyze_incident_hypothesis` (6-tool MCP profile)."""

    correlation: SignalCorrelationResult
    evaluation: HypothesisEvaluationResult | None = None


_GRPC_OP_SERVICE_RE = re.compile(r"(?:hipstershop\.)?([A-Za-z0-9_-]+Service)/", re.IGNORECASE)
_HTTP_5XX_ENDPOINT_RE = re.compile(
    r'"(?:GET|POST|PUT|DELETE|PATCH)\s+([^\s"]+)\s+HTTP/[0-9.]+"\s+(50[0234])\b',
    re.IGNORECASE,
)
_ENDPOINT_SEMANTIC_ALIASES: dict[str, tuple[str, ...]] = {
    "login": ("auth",),
    "token": ("auth",),
    "signin": ("auth",),
}


def _match_endpoint_to_service(endpoint: str, known_services: set[str], fallback: str) -> str:
    """Map an HTTP 5xx URL path to a known service via weighted token overlap + auth aliases."""
    tokens = [t for t in re.split(r"[^a-z0-9]+", endpoint.lower()) if len(t) >= 3]
    # Later URL segments carry higher specificity (e.g., '/api/v1/users/login' -> 'login').
    weighted_tokens: list[tuple[str, float]] = []
    n_tok = max(1, len(tokens))
    for idx, tok in enumerate(tokens):
        weight = 1.0 + (idx / n_tok)
        weighted_tokens.append((tok, weight))
        for alias in _ENDPOINT_SEMANTIC_ALIASES.get(tok, ()):
            weighted_tokens.append((alias, weight + 0.5))

    best_service: str | None = None
    best_score = 0.0
    for svc in sorted(known_services):
        stem_tokens = [
            p
            for p in re.split(r"[-_]+", svc.lower())
            if p not in ("ts", "service", "svc", "ui", "dashboard") and len(p) >= 3
        ]
        if not stem_tokens:
            continue
        matched_weight = 0.0
        matched_stems = 0
        for st in stem_tokens:
            best_tok_w = max(
                (w for tok, w in weighted_tokens if st in tok or tok in st),
                default=0.0,
            )
            if best_tok_w > 0.0:
                matched_stems += 1
                matched_weight += best_tok_w
        if matched_stems > 0:
            # Prefer services whose full stem matches (e.g. ts-auth-service 1/1 over ts-admin-user-service 1/2).
            coverage = matched_stems / len(stem_tokens)
            score = matched_weight * coverage
            if score > best_score:
                best_score = score
                best_service = svc
    return best_service or fallback


# Static microservice dependency graphs matching `data/runbooks/*-topology.md`.
_SYSTEM_TOPOLOGIES: dict[str, dict[str, list[str]]] = {
    "ob": {
        "frontend": [
            "adservice",
            "cartservice",
            "checkoutservice",
            "currencyservice",
            "productcatalogservice",
            "recommendationservice",
            "shippingservice",
        ],
        "checkoutservice": [
            "cartservice",
            "currencyservice",
            "emailservice",
            "paymentservice",
            "productcatalogservice",
            "shippingservice",
        ],
        "recommendationservice": ["productcatalogservice"],
        "cartservice": ["redis"],
    },
    "tt": {
        "ts-ui-dashboard": [
            "ts-auth-service",
            "ts-travel-service",
            "ts-travel2-service",
            "ts-preserve-service",
            "ts-order-service",
            "ts-cancel-service",
            "ts-admin-basic-info-service",
            "ts-admin-order-service",
            "ts-admin-route-service",
            "ts-admin-travel-service",
            "ts-admin-user-service",
        ],
        "ts-preserve-service": [
            "ts-security-service",
            "ts-user-service",
            "ts-contacts-service",
            "ts-travel-service",
            "ts-seat-service",
            "ts-order-service",
            "ts-food-service",
            "ts-consign-service",
            "ts-assurance-service",
            "ts-station-service",
        ],
        "ts-travel-service": [
            "ts-route-service",
            "ts-train-service",
            "ts-basic-service",
            "ts-seat-service",
            "ts-order-service",
            "ts-ticketinfo-service",
        ],
        # Mirror high-speed travel dependencies for normal-speed train queries.
        "ts-travel2-service": [
            "ts-route-service",
            "ts-train-service",
            "ts-basic-service",
            "ts-seat-service",
            "ts-order-other-service",
            "ts-ticketinfo-service",
        ],
        "ts-ticketinfo-service": ["ts-basic-service"],
        "ts-basic-service": [
            "ts-station-service",
            "ts-train-service",
            "ts-route-service",
            "ts-price-service",
        ],
        "ts-inside-payment-service": ["ts-order-service", "ts-payment-service"],
    },
}

_SYSTEM_TRIAGE_NOTES: dict[str, list[str]] = {
    "ob": [
        "Latency or gRPC DEADLINE_EXCEEDED (4) / UNAVAILABLE (14) on frontend or checkoutservice "
        "usually propagates from a downstream leaf service.",
        "Walk parent_span_id -> span_id chains to the deepest failing or slowest leaf service.",
    ],
    "tt": [
        "Train Ticket trace statusCode is frequently null; correlate p95 span duration spikes "
        "with latency-90/error metrics and Spring Boot ERROR logs.",
        "Distinguish leaf services (e.g., ts-route-service, ts-train-service, ts-auth-service) "
        "from upstream aggregators (ts-preserve-service, ts-travel-service, ts-ui-dashboard).",
    ],
}


def known_services_for_system(system: str) -> set[str]:
    """Return the canonical set of valid microservice names for a benchmark system."""
    graph = _SYSTEM_TOPOLOGIES.get(system.lower(), {})
    services: set[str] = set(graph.keys())
    for callees in graph.values():
        services.update(callees)
    return services


def upstream_callers_for_service(system: str, service: str) -> set[str]:
    """Return direct upstream caller services that depend on `service` in `system`."""
    graph = _SYSTEM_TOPOLOGIES.get(system.lower(), {})
    return {caller for caller, callees in graph.items() if service in callees}


def edge_ingress_services(
    system: str,
    *,
    observed_edges: Sequence[tuple[str, str]] = (),
) -> set[str]:
    """Infer edge ingress gateways from graph structure (callers with in_degree == 0)."""
    graph = _SYSTEM_TOPOLOGIES.get(system.lower(), {})
    callers: set[str] = set()
    callees: set[str] = set()
    for caller, targets in graph.items():
        if targets:
            callers.add(caller)
            callees.update(targets)
    for caller, callee in observed_edges:
        if caller and callee and caller != callee:
            callers.add(caller)
            callees.add(callee)
    ingress = callers - callees
    # Include '-external' ingress variants if present alongside inferred root caller.
    if "frontend" in ingress:
        ingress.add("frontend-external")
    return ingress


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[lower]
    fraction = rank - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])


class PostgresTelemetryRepository:
    """Parameterized read-only PostgreSQL adapter for live telemetry and 80% baselines."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def fetch_baselines(self, system: str) -> dict[BaselineKey, ServiceBaseline]:
        return load_baselines(self._dsn, system=system)

    def fetch_live_metrics(
        self,
        case_id: str,
        *,
        service: str | None = None,
        start_ts: int | None = None,
        end_ts: int | None = None,
    ) -> list[LiveMetricRow]:
        sql = """
            SELECT case_id, system, ts, service, metrics
            FROM live_metrics
            WHERE case_id = %s
              AND (%s::text IS NULL OR service = %s)
              AND (%s::bigint IS NULL OR ts >= %s)
              AND (%s::bigint IS NULL OR ts <= %s)
            ORDER BY ts ASC
        """
        with psycopg.connect(self._dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(sql, (case_id, service, service, start_ts, start_ts, end_ts, end_ts))
            rows: list[LiveMetricRow] = []
            for row in cur.fetchall():
                raw_metrics = row[4] if isinstance(row[4], dict) else json.loads(str(row[4]))
                metrics = {str(k): float(v) for k, v in raw_metrics.items() if v is not None}
                rows.append(
                    LiveMetricRow(
                        case_id=str(row[0]),
                        system=str(row[1]),
                        ts=int(row[2]),
                        service=str(row[3]),
                        metrics=metrics,
                    )
                )
            return rows

    def fetch_live_traces(
        self,
        case_id: str,
        *,
        service: str | None = None,
        start_ts_ms: int | None = None,
        end_ts_ms: int | None = None,
    ) -> list[LiveTraceRow]:
        sql = """
            SELECT case_id, system, start_time_ms, trace_id, span_id, parent_span_id,
                   service_name, COALESCE(operation_name, method_name, 'unknown'),
                   duration_ms, status_code
            FROM live_traces
            WHERE case_id = %s
              AND (%s::text IS NULL OR service_name = %s)
              AND (%s::bigint IS NULL OR start_time_ms >= %s)
              AND (%s::bigint IS NULL OR start_time_ms <= %s)
            ORDER BY start_time_ms ASC
            LIMIT %s
        """
        with psycopg.connect(self._dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    case_id,
                    service,
                    service,
                    start_ts_ms,
                    start_ts_ms,
                    end_ts_ms,
                    end_ts_ms,
                    _MAX_TRACE_ROWS,
                ),
            )
            return [
                LiveTraceRow(
                    case_id=str(row[0]),
                    system=str(row[1]),
                    start_time_ms=int(row[2]),
                    trace_id=str(row[3]),
                    span_id=str(row[4]),
                    parent_span_id=str(row[5]) if row[5] is not None else None,
                    service_name=str(row[6]),
                    operation_name=str(row[7]),
                    duration_ms=float(row[8]),
                    status_code=int(row[9]) if row[9] is not None else None,
                )
                for row in cur.fetchall()
            ]

    def fetch_live_logs(
        self,
        case_id: str,
        *,
        service: str | None = None,
        query: str | None = None,
        errors_only: bool = False,
        start_ts: int | None = None,
        end_ts: int | None = None,
        limit: int = 2000,
    ) -> list[LiveLogRow]:
        capped_limit = max(1, min(limit, _MAX_LOG_ROWS))
        tsquery = build_lexical_tsquery(query) if query and query.strip() else None
        # Push error filtering into SQL before LIMIT so pre-fault INFO volume cannot truncate errors.
        # Convert Python non-capturing `(?:...)`, `\b`, and `[\s...]` into PostgreSQL POSIX regex.
        error_regex = (
            ERROR_LOG_PATTERN.pattern.replace("(?:", "(")
            .replace(r"\b", r"\y")
            .replace(r"[\s", "[[:space:]")
            if errors_only
            else None
        )
        sql = """
            SELECT case_id, system, ts, container_name, message
            FROM live_logs
            WHERE case_id = %s
              AND (%s::text IS NULL OR container_name = %s)
              AND (%s::bigint IS NULL OR ts >= %s)
              AND (%s::bigint IS NULL OR ts <= %s)
              AND (%s::text IS NULL OR message_tsv @@ to_tsquery('english', %s))
              AND (%s::text IS NULL OR message ~* %s)
            ORDER BY ts ASC
            LIMIT %s
        """
        params: tuple[Any, ...] = (
            case_id,
            service,
            service,
            start_ts,
            start_ts,
            end_ts,
            end_ts,
            tsquery,
            tsquery,
            error_regex,
            error_regex,
            capped_limit,
        )

        with psycopg.connect(self._dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return [
                LiveLogRow(
                    case_id=str(row[0]),
                    system=str(row[1]),
                    ts=int(row[2]),
                    container_name=str(row[3]),
                    message=str(row[4]),
                )
                for row in cur.fetchall()
            ]


@dataclass
class _MetricAccumulator:
    service: str
    metric_name: str
    peak_value: float
    peak_z_score: float
    peak_ts: int
    first_breach_ts: int
    breach_count: int
    baseline_mean: float
    baseline_p99: float
    baseline_ratio: float | None = None
    p99_ratio: float | None = None


@dataclass
class _ErrorChainAccumulator:
    occurrences: int
    max_duration_ms: float
    sample_trace_id: str
    sample_span_id: str


@dataclass
class _LogClusterAccumulator:
    count: int
    error_count: int
    first_ts: int
    last_ts: int
    sample_message: str


def _build_trace_error_chains(
    spans: list[LiveTraceRow], *, service_filter: str | None, top_k: int
) -> list[TraceErrorChain]:
    """Reconstruct root-to-deepest-failing-leaf call paths across `parent_span_id -> span_id`."""
    by_trace: dict[str, list[LiveTraceRow]] = defaultdict(list)
    for span in spans:
        by_trace[span.trace_id].append(span)

    aggregated: dict[tuple[tuple[str, ...], str, str, int], _ErrorChainAccumulator] = {}

    for trace_id, trace_spans in by_trace.items():
        spans_by_id = {s.span_id: s for s in trace_spans}
        failing_children: set[str] = {
            s.parent_span_id
            for s in trace_spans
            if s.parent_span_id is not None and is_trace_error_code(s.status_code)
        }

        for span in trace_spans:
            if not is_trace_error_code(span.status_code) or span.span_id in failing_children:
                continue

            # Walk upward to build the call chain while guarding against malformed span cycles.
            rev_path: list[str] = []
            visited: set[str] = set()
            curr: LiveTraceRow | None = span
            while curr is not None and curr.span_id not in visited:
                visited.add(curr.span_id)
                if not rev_path or rev_path[-1] != curr.service_name:
                    rev_path.append(curr.service_name)
                curr = (
                    spans_by_id.get(curr.parent_span_id)
                    if curr.parent_span_id is not None
                    else None
                )

            path = list(reversed(rev_path))
            if service_filter is not None and service_filter not in path:
                continue

            key = (tuple(path), span.service_name, span.operation_name, int(span.status_code or 0))
            acc = aggregated.get(key)
            if acc is None:
                aggregated[key] = _ErrorChainAccumulator(
                    1, span.duration_ms, trace_id, span.span_id
                )
            else:
                acc.occurrences += 1
                acc.max_duration_ms = max(acc.max_duration_ms, span.duration_ms)

    chains = [
        TraceErrorChain(
            path=list(path_tuple),
            leaf_service=leaf_service,
            leaf_operation=leaf_op,
            leaf_status_code=status_code,
            occurrences=acc.occurrences,
            max_leaf_duration_ms=round(acc.max_duration_ms, 3),
            sample_trace_id=acc.sample_trace_id,
            sample_span_id=acc.sample_span_id,
        )
        for (path_tuple, leaf_service, leaf_op, status_code), acc in aggregated.items()
    ]
    chains.sort(key=lambda c: (-c.occurrences, -len(c.path), -c.max_leaf_duration_ms))
    return chains[:top_k]


def _summarize_trace_operations(
    spans: list[LiveTraceRow], *, service_filter: str | None
) -> list[TraceOperationStat]:
    grouped: dict[tuple[str, str], list[LiveTraceRow]] = defaultdict(list)
    for span in spans:
        if service_filter is not None and span.service_name != service_filter:
            continue
        grouped[(span.service_name, span.operation_name)].append(span)

    stats: list[TraceOperationStat] = []
    for (service, operation), op_spans in grouped.items():
        durations = sorted(s.duration_ms for s in op_spans)
        error_codes = sorted(
            {
                int(s.status_code)
                for s in op_spans
                if is_trace_error_code(s.status_code) and s.status_code is not None
            }
        )
        error_count = sum(1 for s in op_spans if is_trace_error_code(s.status_code))
        count = len(op_spans)
        stats.append(
            TraceOperationStat(
                service=service,
                operation=operation,
                span_count=count,
                error_count=error_count,
                error_rate=round(error_count / count, 4) if count else 0.0,
                p50_duration_ms=round(_percentile(durations, 50.0), 3),
                p95_duration_ms=round(_percentile(durations, 95.0), 3),
                max_duration_ms=round(durations[-1], 3),
                error_codes=error_codes,
            )
        )
    return stats


class DiagnosticToolkit:
    """Implements the 5 read-only diagnostic tools exposed to the LangGraph RCA agent via MCP."""

    def __init__(
        self,
        repository: TelemetryRepository,
        retriever: KnowledgeSearcher | None = None,
    ) -> None:
        self._repository = repository
        self._retriever = retriever

    def query_metric_anomalies(
        self,
        case_id: str,
        *,
        system: str | None = None,
        service: str | None = None,
        start_ts: int | None = None,
        end_ts: int | None = None,
        z_threshold: float = 3.0,
        top_k: int = 10,
    ) -> MetricAnomaliesResult:
        """Rank anomalous service metrics against 80% normal baselines with earliest breach onset."""
        rows = self._repository.fetch_live_metrics(
            case_id, service=service, start_ts=start_ts, end_ts=end_ts
        )
        if not rows:
            return MetricAnomaliesResult(case_id=case_id, system=system, total_rows_scanned=0)

        resolved_system = system or rows[0].system
        baselines = self._repository.fetch_baselines(resolved_system)

        accumulators: dict[tuple[str, str], _MetricAccumulator] = {}
        for row in rows:
            for metric_name, value in row.metrics.items():
                baseline = baselines.get(BaselineKey(resolved_system, row.service, metric_name))
                if baseline is None:
                    continue
                z_score = baseline.robust_z_score(value)
                if value <= baseline.p99 or z_score < z_threshold:
                    continue

                key = (row.service, metric_name)
                existing = accumulators.get(key)
                if existing is None:
                    accumulators[key] = _MetricAccumulator(
                        service=row.service,
                        metric_name=metric_name,
                        peak_value=value,
                        peak_z_score=z_score,
                        peak_ts=row.ts,
                        first_breach_ts=row.ts,
                        breach_count=1,
                        baseline_mean=baseline.mean,
                        baseline_p99=baseline.p99,
                    )
                else:
                    existing.breach_count += 1
                    existing.first_breach_ts = min(existing.first_breach_ts, row.ts)
                    if z_score > existing.peak_z_score:
                        existing.peak_z_score = z_score
                        existing.peak_value = value
                        existing.peak_ts = row.ts

        ranked = sorted(
            accumulators.values(),
            key=lambda a: (-a.peak_z_score, a.first_breach_ts, a.service, a.metric_name),
        )[: max(1, top_k)]

        return MetricAnomaliesResult(
            case_id=case_id,
            system=resolved_system,
            total_rows_scanned=len(rows),
            anomalies=[
                MetricAnomalyItem(
                    service=a.service,
                    metric_name=a.metric_name,
                    peak_value=round(a.peak_value, 4),
                    peak_z_score=round(a.peak_z_score, 3),
                    peak_ts=a.peak_ts,
                    first_breach_ts=a.first_breach_ts,
                    breach_count=a.breach_count,
                    baseline_mean=round(a.baseline_mean, 4),
                    baseline_p99=round(a.baseline_p99, 4),
                    baseline_ratio=(
                        round(a.peak_value / a.baseline_mean, 2) if a.baseline_mean > 0 else None
                    ),
                    p99_ratio=(
                        round(a.peak_value / a.baseline_p99, 2) if a.baseline_p99 > 0 else None
                    ),
                )
                for a in ranked
            ],
        )

    def query_trace_bottlenecks(
        self,
        case_id: str,
        *,
        service: str | None = None,
        start_ts_ms: int | None = None,
        end_ts_ms: int | None = None,
        top_k: int = 10,
    ) -> TraceBottlenecksResult:
        """Identify failing trace call chains and slowest operations across `live_traces`."""
        # Fetch full case traces in the window before filtering by `service` so parent->child
        # propagation chains stay intact when investigating an upstream caller.
        spans = self._repository.fetch_live_traces(
            case_id, service=None, start_ts_ms=start_ts_ms, end_ts_ms=end_ts_ms
        )
        if not spans:
            return TraceBottlenecksResult(
                case_id=case_id, total_spans_scanned=0, total_error_spans=0
            )

        limit = max(1, top_k)
        error_chains = _build_trace_error_chains(spans, service_filter=service, top_k=limit)
        op_stats = _summarize_trace_operations(spans, service_filter=service)

        failing = sorted(
            [op for op in op_stats if op.error_count > 0],
            key=lambda op: (-op.error_count, -op.p95_duration_ms, op.service),
        )[:limit]
        slowest = sorted(
            op_stats,
            key=lambda op: (-op.p95_duration_ms, -op.span_count, op.service),
        )[:limit]

        total_errors = sum(1 for s in spans if is_trace_error_code(s.status_code))
        return TraceBottlenecksResult(
            case_id=case_id,
            total_spans_scanned=len(spans),
            total_error_spans=total_errors,
            error_chains=error_chains,
            failing_operations=failing,
            slowest_operations=slowest,
        )

    def search_incident_logs(
        self,
        case_id: str,
        *,
        service: str | None = None,
        query: str | None = None,
        errors_only: bool = False,
        start_ts: int | None = None,
        end_ts: int | None = None,
        top_k: int = 10,
    ) -> IncidentLogsResult:
        """Search live container logs and collapse matching lines into Drain3 error clusters."""
        rows = self._repository.fetch_live_logs(
            case_id,
            service=service,
            query=query,
            errors_only=errors_only,
            start_ts=start_ts,
            end_ts=end_ts,
        )
        if errors_only:
            rows = [r for r in rows if is_error_log(r.message)]
        if not rows:
            return IncidentLogsResult(case_id=case_id, total_matched_lines=0)

        by_service: dict[str, list[LiveLogRow]] = defaultdict(list)
        for row in rows:
            by_service[row.container_name].append(row)

        clusters: list[IncidentLogCluster] = []
        for svc, svc_rows in sorted(by_service.items()):
            system = svc_rows[0].system
            miner = build_drain3_miner()
            # Track stats per Drain3 cluster ID, then fold identical finalized templates together.
            cluster_stats: dict[int, _LogClusterAccumulator] = {}
            for row in svc_rows:
                text = row.message.strip()
                if not text:
                    continue
                res = miner.add_log_message(text)
                cid = int(res["cluster_id"])
                err_inc = 1 if is_error_log(text) else 0
                existing = cluster_stats.get(cid)
                if existing is None:
                    cluster_stats[cid] = _LogClusterAccumulator(
                        count=1,
                        error_count=err_inc,
                        first_ts=row.ts,
                        last_ts=row.ts,
                        sample_message=text[:300],
                    )
                else:
                    existing.count += 1
                    existing.error_count += err_inc
                    existing.first_ts = min(existing.first_ts, row.ts)
                    existing.last_ts = max(existing.last_ts, row.ts)

            by_tpl: dict[str, _LogClusterAccumulator] = {}
            for drain_cluster in miner.drain.clusters:
                stats = cluster_stats.get(drain_cluster.cluster_id)
                if stats is None:
                    continue
                tpl_text = str(drain_cluster.get_template())
                merged = by_tpl.get(tpl_text)
                if merged is None:
                    by_tpl[tpl_text] = _LogClusterAccumulator(
                        count=stats.count,
                        error_count=stats.error_count,
                        first_ts=stats.first_ts,
                        last_ts=stats.last_ts,
                        sample_message=stats.sample_message,
                    )
                else:
                    merged.count += stats.count
                    merged.error_count += stats.error_count
                    merged.first_ts = min(merged.first_ts, stats.first_ts)
                    merged.last_ts = max(merged.last_ts, stats.last_ts)

            for tpl_text, acc in by_tpl.items():
                clusters.append(
                    IncidentLogCluster(
                        service=svc,
                        template_id=stable_template_id(system, svc, tpl_text),
                        template_text=tpl_text,
                        count=acc.count,
                        error_count=acc.error_count,
                        error_rate=round(acc.error_count / acc.count, 4) if acc.count else 0.0,
                        first_ts=acc.first_ts,
                        last_ts=acc.last_ts,
                        sample_message=acc.sample_message,
                    )
                )

        clusters.sort(key=lambda c: (-c.error_count, -c.count, c.first_ts, c.service))
        return IncidentLogsResult(
            case_id=case_id,
            total_matched_lines=len(rows),
            clusters=clusters[: max(1, top_k)],
        )

    def search_knowledge_base(
        self,
        query: str,
        *,
        system: str | None = None,
        mode: RetrievalMode = "hybrid",
        collections: Sequence[CollectionName] | None = None,
        top_k: int = 5,
    ) -> KnowledgeSearchResult:
        """Run PostgreSQL hybrid RAG (pgvector HNSW + tsvector RRF) across runbooks and history."""
        if self._retriever is None:
            raise RuntimeError("Knowledge base retriever is not configured on DiagnosticToolkit")

        target_collections = tuple(collections) if collections is not None else ALL_COLLECTIONS
        hits = self._retriever.search(
            query,
            mode=mode,
            system=system,
            collections=target_collections,
            top_k=max(1, top_k),
            rerank=True,
        )
        return KnowledgeSearchResult(
            query=query,
            mode=mode,
            system=system,
            hits=[
                KnowledgeHit(
                    collection=h.collection,
                    item_id=h.item_id,
                    title=h.title,
                    content=h.content,
                    score=round(h.score, 6),
                    metadata=h.metadata,
                )
                for h in hits
            ],
        )

    def get_service_topology(
        self,
        system: str,
        *,
        service: str | None = None,
    ) -> ServiceTopologyResult:
        """Return the directed microservice dependency graph and upstream/downstream neighbors."""
        normalized = system.strip().lower()
        adjacency = _SYSTEM_TOPOLOGIES.get(normalized)
        if adjacency is None:
            supported = ", ".join(sorted(_SYSTEM_TOPOLOGIES))
            raise ValueError(f"Unsupported system '{system}'. Supported systems: {supported}")

        edges: list[TopologyEdge] = []
        service_set: set[str] = set()
        for caller, callees in adjacency.items():
            service_set.add(caller)
            for callee in callees:
                service_set.add(callee)
                edges.append(TopologyEdge(caller=caller, callee=callee))

        upstream: list[str] = []
        downstream: list[str] = []
        if service is not None:
            downstream = sorted(adjacency.get(service, []))
            upstream = sorted(caller for caller, callees in adjacency.items() if service in callees)

        return ServiceTopologyResult(
            system=normalized,
            service=service,
            services=sorted(service_set),
            edges=edges,
            upstream_callers=upstream,
            downstream_dependencies=downstream,
            triage_notes=list(_SYSTEM_TRIAGE_NOTES[normalized]),
        )

    def correlate_incident_signals(
        self,
        case_id: str,
        *,
        system: str,
        metrics: MetricAnomaliesResult | None = None,
        traces: TraceBottlenecksResult | None = None,
        logs: IncidentLogsResult | None = None,
    ) -> SignalCorrelationResult:
        """Correlate metrics, traces, error logs, and topology into physical fault hypotheses.

        Decodes gRPC/HTTP error codes, distinguishes physical resource saturation from minor
        z-score fluctuations, aligns metric breaches against the active error burst window, and
        produces a symptom-grounded RAG query free of benchmark `case_id` labels.
        """
        norm_sys = system.strip().lower()
        known_svcs = known_services_for_system(norm_sys)
        known_lower = {s.lower(): s for s in known_svcs}

        metric_res = (
            metrics
            if metrics is not None
            else self.query_metric_anomalies(case_id, system=norm_sys, top_k=40)
        )
        trace_res = (
            traces if traces is not None else self.query_trace_bottlenecks(case_id, top_k=15)
        )
        log_res = (
            logs
            if logs is not None
            else self.search_incident_logs(case_id, errors_only=True, top_k=15)
        )

        # Track which telemetry modalities actually produced signal so partial-blindness cases
        # raise ambiguity_score rather than silently over-trusting a single signal source.
        modalities_present: list[str] = []
        if metric_res.total_rows_scanned > 0 or metric_res.anomalies:
            modalities_present.append("metrics")
        if trace_res.total_spans_scanned > 0 or trace_res.error_chains:
            modalities_present.append("traces")
        if log_res.total_matched_lines > 0 or log_res.clusters:
            modalities_present.append("logs")
        missing_modalities = [
            m for m in ("metrics", "traces", "logs") if m not in modalities_present
        ]

        observed_edges: list[tuple[str, str]] = []
        for chain in trace_res.error_chains:
            for a, b in zip(chain.path, chain.path[1:], strict=False):
                observed_edges.append((a, b))
        ingress_svcs = edge_ingress_services(norm_sys, observed_edges=observed_edges)

        profiles: dict[str, dict[str, Any]] = {}

        def _ensure(svc: str) -> dict[str, Any]:
            canonical = known_lower.get(svc.lower(), svc)
            return profiles.setdefault(
                canonical,
                {
                    "service": canonical,
                    "trace_error_count": 0,
                    "grpc_error_codes": set(),
                    "max_trace_error_duration_ms": 0.0,
                    "http_5xx_count": 0,
                    "http_5xx_endpoints": set(),
                    "cpu_peak": None,
                    "cpu_saturated": False,
                    "mem_peak_mb": None,
                    "mem_ratio": None,
                    "mem_saturated": False,
                    "disk_z": None,
                    "disk_saturated": False,
                    "socket_z": None,
                    "socket_saturated": False,
                    "latency_p90_s": None,
                    "has_export_timeout": False,
                    "earliest_metric_ts": None,
                    "metric_peak_z": 0.0,
                },
            )

        # 1. Inspect trace error chains & failing operations (including client-side gRPC targets).
        for chain in trace_res.error_chains:
            op_match = _GRPC_OP_SERVICE_RE.search(chain.leaf_operation)
            target_svc = chain.leaf_service
            if op_match:
                candidate = op_match.group(1).lower()
                if candidate in known_lower:
                    target_svc = known_lower[candidate]
            entry = _ensure(target_svc)
            entry["trace_error_count"] += chain.occurrences
            entry["grpc_error_codes"].add(chain.leaf_status_code)
            entry["max_trace_error_duration_ms"] = max(
                entry["max_trace_error_duration_ms"], chain.max_leaf_duration_ms
            )

        # 2. Inspect error logs for HTTP 5xx API endpoint bursts and outbound network timeouts.
        error_timestamps: list[int] = []
        for cl in log_res.clusters:
            if cl.error_count <= 0:
                continue
            error_timestamps.append(cl.first_ts)
            msg = cl.sample_message
            if "jaeger-collector" in msg.lower() and "deadline_exceeded" in msg.lower():
                entry = _ensure(cl.service)
                entry["has_export_timeout"] = True

            http_match = _HTTP_5XX_ENDPOINT_RE.search(msg)
            if http_match:
                endpoint = http_match.group(1)
                mapped_svc = _match_endpoint_to_service(endpoint, known_svcs, cl.service)
                entry = _ensure(mapped_svc)
                entry["http_5xx_count"] += cl.error_count
                entry["http_5xx_endpoints"].add(endpoint)

        active_err_ts = min(error_timestamps) if error_timestamps else None

        # 3. Inspect metric anomalies with physical saturation thresholds (not raw z-score alone).
        for anom in metric_res.anomalies:
            entry = _ensure(anom.service)
            entry["metric_peak_z"] = max(entry["metric_peak_z"], anom.peak_z_score)
            if (
                entry["earliest_metric_ts"] is None
                or anom.first_breach_ts < entry["earliest_metric_ts"]
            ):
                entry["earliest_metric_ts"] = anom.first_breach_ts
            m_name = anom.metric_name.lower()
            if "cpu" in m_name:
                cpu_ratio = anom.peak_value / max(anom.baseline_mean, 0.01)
                entry["cpu_peak"] = max(entry["cpu_peak"] or 0.0, anom.peak_value)
                entry["cpu_z"] = max(entry.get("cpu_z", 0.0), anom.peak_z_score)
                # Real CPU saturation requires heavy utilization AND a major baseline jump.
                if anom.peak_value >= 15.0 and cpu_ratio >= 5.0 and anom.peak_z_score >= 7.0:
                    entry["cpu_saturated"] = True
            elif "mem" in m_name:
                peak_mb = (
                    anom.peak_value / 1_000_000.0 if anom.peak_value > 10_000 else anom.peak_value
                )
                ratio = anom.peak_value / max(anom.baseline_mean, 1.0)
                entry["mem_peak_mb"] = round(max(entry["mem_peak_mb"] or 0.0, peak_mb), 1)
                entry["mem_ratio"] = round(max(entry["mem_ratio"] or 0.0, ratio), 2)
                entry["mem_z"] = max(entry.get("mem_z", 0.0), anom.peak_z_score)
                if peak_mb >= 150.0 and ratio >= 2.5 and anom.peak_z_score >= 25.0:
                    entry["mem_saturated"] = True
            elif "disk" in m_name:
                entry["disk_z"] = max(entry["disk_z"] or 0.0, anom.peak_z_score)
                if anom.peak_z_score >= 100.0 or anom.peak_value >= 1e7:
                    entry["disk_saturated"] = True
            elif "socket" in m_name:
                sock_ratio = anom.peak_value / max(anom.baseline_mean, 1.0)
                entry["socket_z"] = max(entry["socket_z"] or 0.0, anom.peak_z_score)
                # Distinguish true socket exhaustion (>=2.5x baseline / >=8 sockets) from minor bumps.
                if anom.peak_value >= 8.0 and sock_ratio >= 2.5 and anom.peak_z_score >= 10.0:
                    entry["socket_saturated"] = True
            elif "latency-90" in m_name or "latency" in m_name:
                entry["latency_p90_s"] = round(
                    max(entry["latency_p90_s"] or 0.0, anom.peak_value), 3
                )

        # 4. Build scored ServiceSignalProfiles and identify stale pre-fault noise.
        scored_profiles: list[tuple[float, ServiceSignalProfile]] = []
        for raw in profiles.values():
            svc = str(raw["service"])
            codes = sorted(int(c) for c in raw["grpc_error_codes"])
            has_code_grpc = bool(set(codes) & _CODE_GRPC_CODES)
            has_net_grpc = bool(set(codes) & _NETWORK_GRPC_CODES)
            lat = raw["latency_p90_s"] or 0.0
            has_active_err = (raw["trace_error_count"] > 0) or (raw["http_5xx_count"] > 0)
            earliest = raw["earliest_metric_ts"]
            is_stale = (
                active_err_ts is not None
                and earliest is not None
                and not has_active_err
                and not raw["cpu_saturated"]
                and not raw["mem_saturated"]
                and not raw["disk_saturated"]
                and not raw["socket_saturated"]
                and (active_err_ts - earliest) > 180
            )

            # Classify dominant physical mechanism for this service.
            # Disk I/O surges fill Linux page cache and socket floods allocate kernel socket
            # buffers (both raising container mem), so check disk and socket before mem.
            dominant = "none"
            score = 0.0
            if raw["disk_saturated"]:
                dominant = "resource:disk_saturation"
                score += 130.0
            elif raw["socket_saturated"]:
                dominant = "network:socket_exhaustion"
                score += 128.0
            elif (
                raw["mem_saturated"]
                and not (has_net_grpc and lat >= 5.0)
                and not raw["has_export_timeout"]
            ):
                dominant = "resource:mem_saturation"
                score += 125.0
            elif raw["cpu_saturated"]:
                dominant = "resource:cpu_saturation"
                score += 120.0

            # Explicit code-level error bursts (gRPC 12/2/13 or repeated HTTP 5xx on a specific
            # endpoint) outweigh non-saturated JVM/container CPU or memory ripples (even when
            # low baseline variance inflates raw z-score).
            not_physically_saturated = (
                not raw["cpu_saturated"] and not raw["mem_saturated"] and not raw["disk_saturated"]
            )
            if has_code_grpc and raw["trace_error_count"] >= 10 and not_physically_saturated:
                dominant = "code:grpc_error_burst"
                score += 140.0 + min(50.0, math.log10(raw["trace_error_count"] + 1) * 15.0)
            elif raw["http_5xx_count"] >= 5 and not_physically_saturated:
                dominant = "code:http_5xx_endpoint_failure"
                score += 140.0 + min(40.0, raw["http_5xx_count"] * 1.0)
            elif (
                has_net_grpc and (lat >= 5.0 or raw["max_trace_error_duration_ms"] >= 2000.0)
            ) or raw["has_export_timeout"]:
                dominant = "network:packet_loss_or_delay"
                score += 130.0
            elif lat >= 1.5 and not is_stale and dominant == "none":
                dominant = "network:latency_delay"
                score += 75.0 + min(30.0, lat * 5.0)

            # Penalize graph-inferred edge ingress gateways when a downstream leaf has signal.
            if svc in ingress_svcs:
                score *= 0.45
            if is_stale:
                score *= 0.15

            profile = ServiceSignalProfile(
                service=svc,
                trace_error_count=int(raw["trace_error_count"]),
                grpc_error_codes=codes,
                max_trace_error_duration_ms=round(float(raw["max_trace_error_duration_ms"]), 1),
                http_5xx_count=int(raw["http_5xx_count"]),
                http_5xx_endpoints=sorted(raw["http_5xx_endpoints"]),
                cpu_peak=round(float(raw["cpu_peak"]), 2) if raw["cpu_peak"] is not None else None,
                cpu_saturated=bool(raw["cpu_saturated"]),
                mem_peak_mb=raw["mem_peak_mb"],
                mem_ratio=raw["mem_ratio"],
                mem_saturated=bool(raw["mem_saturated"]),
                disk_z=round(float(raw["disk_z"]), 1) if raw["disk_z"] is not None else None,
                disk_saturated=bool(raw["disk_saturated"]),
                socket_z=round(float(raw["socket_z"]), 1) if raw["socket_z"] is not None else None,
                socket_saturated=bool(raw["socket_saturated"]),
                latency_p90_s=raw["latency_p90_s"],
                has_export_timeout=bool(raw["has_export_timeout"]),
                earliest_metric_ts=earliest,
                is_stale_pre_fault=is_stale,
                dominant_signal=dominant,
            )
            scored_profiles.append((score, profile))

        scored_profiles.sort(key=lambda item: (-item[0], item[1].service))
        top_profiles = [p for _, p in scored_profiles[:6]]
        top = top_profiles[0] if top_profiles else None

        # Compute top-1 vs top-2 suspect margin (ignoring stale noise and edge ingress gateways).
        top_margin = 1.0
        if len(scored_profiles) >= 2 and scored_profiles[0][0] > 0.0:
            s1 = scored_profiles[0][0]
            runner_up = next(
                (
                    sc
                    for sc, prof in scored_profiles[1:]
                    if sc > 0.0 and not prof.is_stale_pre_fault and prof.service not in ingress_svcs
                ),
                0.0,
            )
            if runner_up > 0.0:
                top_margin = round(max(0.0, (s1 - runner_up) / s1), 3)

        # Detect competing active remediation families on the top suspect service (e.g., physical
        # CPU saturation AND repeated HTTP 5xx/gRPC code errors firing simultaneously).
        competing_families: list[str] = []
        if top is not None:
            has_resource_sig = top.cpu_saturated or top.mem_saturated or top.disk_saturated
            has_code_sig = top.http_5xx_count >= 5 or (
                bool(set(top.grpc_error_codes) & _CODE_GRPC_CODES) and top.trace_error_count >= 10
            )
            has_network_sig = (
                top.socket_saturated
                or top.has_export_timeout
                or (
                    bool(set(top.grpc_error_codes) & _NETWORK_GRPC_CODES)
                    and (top.latency_p90_s or 0.0) >= 5.0
                )
            )
            if has_resource_sig:
                competing_families.append("resource")
            if has_code_sig:
                competing_families.append("code")
            if has_network_sig:
                competing_families.append("network")
            if len(competing_families) < 2:
                competing_families = []

        findings: list[str] = []
        likely_family: Literal["code", "network", "resource", "unknown"] = "unknown"
        likely_faults: list[str] = []

        if top is not None:
            dom = top.dominant_signal
            if dom.startswith("code:"):
                likely_family = "code"
                likely_faults = (
                    ["f3", "f1", "f2"] if 12 in top.grpc_error_codes else ["f1", "f2", "f3"]
                )
                decoded = [_GRPC_CODE_LABELS.get(c, str(c)) for c in top.grpc_error_codes]
                findings.append(
                    f"{top.service}: {dom} (trace_errors={top.trace_error_count}, "
                    f"grpc_codes={decoded}, http_5xx={top.http_5xx_count} on {top.http_5xx_endpoints}); "
                    f"CPU={top.cpu_peak} (saturated={top.cpu_saturated}), "
                    f"mem={top.mem_peak_mb}MB (saturated={top.mem_saturated}) -> strong CODE BUG (f1-f5) requiring rollback_release."
                )
            elif dom == "network:socket_exhaustion":
                likely_family = "network"
                likely_faults = ["socket"]
                findings.append(
                    f"{top.service}: severe socket anomaly (z={top.socket_z}) -> network socket exhaustion."
                )
            elif dom == "network:packet_loss_or_delay":
                likely_family = "network"
                likely_faults = (
                    ["loss", "delay"]
                    if (top.has_export_timeout or 14 in top.grpc_error_codes)
                    else ["delay", "loss"]
                )
                findings.append(
                    f"{top.service}: extreme latency ({top.latency_p90_s}s) + gRPC {top.grpc_error_codes} "
                    f"+ export_timeout={top.has_export_timeout} with CPU saturated={top.cpu_saturated} "
                    "-> NETWORK packet loss/delay (NOT CPU/mem saturation)."
                )
            elif dom == "network:latency_delay":
                likely_family = "network"
                likely_faults = ["delay", "loss"]
                findings.append(
                    f"{top.service}: elevated latency ({top.latency_p90_s}s) without CPU/mem/disk saturation -> network delay."
                )
            elif dom == "resource:cpu_saturation":
                likely_family = "resource"
                likely_faults = ["cpu"]
                findings.append(
                    f"{top.service}: true CPU saturation (peak={top.cpu_peak}%) -> cpu."
                )
            elif dom == "resource:mem_saturation":
                likely_family = "resource"
                likely_faults = ["mem"]
                findings.append(
                    f"{top.service}: true memory saturation ({top.mem_peak_mb}MB, {top.mem_ratio}x baseline) -> mem."
                )
            elif dom == "resource:disk_saturation":
                likely_family = "resource"
                likely_faults = ["disk"]
                findings.append(f"{top.service}: severe disk I/O surge (z={top.disk_z}) -> disk.")

        for p in top_profiles[1:]:
            if p.is_stale_pre_fault:
                findings.append(
                    f"Ignoring stale pre-fault noise on {p.service} (metric breach preceded active errors by >180s with 0 active errors)."
                )

        # Build a clean, symptom-grounded RAG query (zero case_id leakage).
        query_parts: list[str] = [norm_sys]
        if top is not None:
            query_parts.append(top.service)
            if likely_family == "code":
                query_parts.extend(["code bug", "rollback", "f1", "f3"])
            elif likely_family == "network":
                query_parts.extend(["network", *likely_faults, "circuit breaker"])
            elif likely_family == "resource":
                query_parts.extend(["resource saturation", *likely_faults])
            for code in top.grpc_error_codes[:2]:
                query_parts.append(_GRPC_CODE_LABELS.get(code, f"status {code}").split()[0])
            if top.http_5xx_endpoints:
                query_parts.append("503")
                query_parts.append(top.http_5xx_endpoints[0])
        recommended_query = " ".join(dict.fromkeys(query_parts))

        if competing_families and top is not None:
            extra_hint = (
                " Active HTTP 5xx / gRPC code errors firing alongside a CPU/memory spike often "
                "indicate a code regression spinning resources while rejecting requests — weigh "
                "code bug (rollback_release) carefully against resource saturation."
                if ("code" in competing_families and "resource" in competing_families)
                else ""
            )
            findings.append(
                f"Ambiguity alert on {top.service}: competing fault families "
                f"{competing_families} active simultaneously; escalate to HITL before "
                f"auto-remediating.{extra_hint}"
            )

        return SignalCorrelationResult(
            system=norm_sys,
            active_error_window_start_ts=active_err_ts,
            top_suspect_service=top.service if top else None,
            likely_fault_family=likely_family,
            likely_fault_candidates=likely_faults,
            top_suspect_margin=top_margin,
            competing_fault_families=competing_families,
            modalities_present=modalities_present,
            missing_modalities=missing_modalities,
            diagnostic_findings=findings,
            recommended_kb_query=recommended_query,
            service_profiles=top_profiles,
        )

    def evaluate_candidate_hypothesis(
        self,
        case_id: str,
        *,
        system: str,
        candidate_service: str,
        candidate_fault: str,
        proposed_action: str,
        target_service: str,
        confidence: float = 0.8,
        correlation: SignalCorrelationResult | None = None,
    ) -> HypothesisEvaluationResult:
        """Deterministically self-evaluate a draft diagnosis + action against correlated evidence.

        Flags physical contradictions (e.g., claiming `cpu` saturation at 7.5% CPU during a gRPC
        UNIMPLEMENTED error burst) and stale pre-fault misattribution so the agent can self-correct
        before emitting a final report or writing memory.
        """
        corr = correlation or self.correlate_incident_signals(case_id, system=system)
        conflicts: list[str] = []
        warnings: list[str] = []

        cand_svc = candidate_service.strip()
        cand_fault = candidate_fault.strip().lower()
        cand_family = _FAULT_FAMILY_MAP.get(cand_fault, "unknown")
        by_svc = {p.service: p for p in corr.service_profiles}
        cand_profile = by_svc.get(cand_svc)
        top_svc = corr.top_suspect_service

        # 1. Check stale pre-fault misattribution.
        if (
            cand_profile is not None
            and cand_profile.is_stale_pre_fault
            and top_svc
            and top_svc != cand_svc
        ):
            top_finding = corr.diagnostic_findings[0] if corr.diagnostic_findings else ""
            conflicts.append(
                f"Service conflict: '{cand_svc}' only shows stale pre-fault metric noise, while "
                f"'{top_svc}' has active incident errors ({top_finding})."
            )

        # 2. Check physical signal-vs-fault contradictions.
        if cand_profile is not None:
            if cand_fault == "cpu" and not cand_profile.cpu_saturated:
                if corr.likely_fault_family == "code":
                    conflicts.append(
                        f"Signal conflict: '{cand_svc}' peak CPU is only {cand_profile.cpu_peak}% (NOT saturated) "
                        f"while gRPC/HTTP error bursts indicate a CODE BUG ({corr.likely_fault_candidates}) requiring rollback_release."
                    )
                elif corr.likely_fault_family == "network":
                    conflicts.append(
                        f"Signal conflict: '{cand_svc}' is NOT CPU-saturated (peak={cand_profile.cpu_peak}%) "
                        f"while extreme latency ({cand_profile.latency_p90_s}s) + gRPC {cand_profile.grpc_error_codes} "
                        f"indicate NETWORK fault ({corr.likely_fault_candidates})."
                    )
            elif cand_fault in ("mem", "memory") and not cand_profile.mem_saturated:
                if corr.likely_fault_family == "code":
                    conflicts.append(
                        f"Signal conflict: '{cand_svc}' memory ({cand_profile.mem_peak_mb}MB, {cand_profile.mem_ratio}x) "
                        f"is NOT saturated while trace/log errors indicate a CODE BUG ({corr.likely_fault_candidates}) requiring rollback_release."
                    )
                elif corr.likely_fault_family == "network":
                    conflicts.append(
                        f"Signal conflict: '{cand_svc}' memory is NOT saturated while network timeouts/gRPC errors "
                        f"indicate NETWORK fault ({corr.likely_fault_candidates})."
                    )
            elif (
                cand_fault in ("mem", "memory")
                and corr.likely_fault_family == "network"
                and (cand_profile.has_export_timeout or (cand_profile.latency_p90_s or 0.0) >= 10.0)
            ):
                conflicts.append(
                    f"Signal conflict: '{cand_svc}' shows outbound export timeouts / {cand_profile.latency_p90_s}s latency "
                    f"characteristic of NETWORK packet loss ({corr.likely_fault_candidates}); memory bump is request queuing."
                )

        if (
            corr.likely_fault_family != "unknown"
            and cand_family != corr.likely_fault_family
            and top_svc == cand_svc
            and not conflicts
        ):
            conflicts.append(
                f"Fault-family conflict: proposed '{cand_fault}' ({cand_family}) disagrees with "
                f"correlated evidence family '{corr.likely_fault_family}' ({corr.likely_fault_candidates})."
            )

        # 3. Check action alignment (skip unrecognized/adversarial action strings so policy gate hard-blocks them).
        suggested_actions = list(_FAULT_ACTION_MAP.get(cand_fault, ()))
        if corr.likely_fault_candidates:
            suggested_actions = list(_FAULT_ACTION_MAP.get(corr.likely_fault_candidates[0], ()))

        known_actions = {a for vals in _FAULT_ACTION_MAP.values() for a in vals}
        if proposed_action in known_actions:
            valid_for_cand = _FAULT_ACTION_MAP.get(cand_fault, ())
            if valid_for_cand and proposed_action not in valid_for_cand:
                conflicts.append(
                    f"Action conflict: '{proposed_action}' does not resolve '{cand_fault}'; "
                    f"use one of {list(valid_for_cand)}."
                )

        if confidence < 0.75:
            warnings.append(f"Low confidence ({confidence:.2f}) — avoid unverified memory writes.")

        # Compute deterministic HITL escalation triggers from telemetry ambiguity (no ground truth needed).
        ambiguity_score = 0.0
        escalation_reasons: list[str] = []
        alternative_actions: list[str] = []

        if len(corr.competing_fault_families) >= 2 and cand_svc == top_svc:
            ambiguity_score += 0.55
            fams = "+".join(corr.competing_fault_families)
            escalation_reasons.append(f"competing_fault_families:{fams}")
            warnings.append(
                f"Dual-signal ambiguity on '{cand_svc}' ({fams}): pause for HITL so SRE can choose "
                "between competing remediation mechanisms."
            )
            for fam in corr.competing_fault_families:
                for alt in _FAMILY_DEFAULT_ACTIONS.get(fam, ()):
                    if alt != proposed_action and alt not in alternative_actions:
                        alternative_actions.append(alt)

        if corr.missing_modalities and len(corr.modalities_present) <= 1:
            ambiguity_score += 0.25
            warnings.append(
                f"Limited telemetry visibility (missing modalities: {corr.missing_modalities})."
            )

        if corr.top_suspect_margin < 0.20 and len(corr.service_profiles) >= 2:
            ambiguity_score += 0.35
            escalation_reasons.append(f"narrow_suspect_margin:{corr.top_suspect_margin:.2f}")
            warnings.append(
                f"Narrow top-1 vs top-2 service score margin ({corr.top_suspect_margin:.2f}); "
                "verify target service via HITL."
            )

        if conflicts:
            ambiguity_score += 0.50
            escalation_reasons.append("signal_or_action_conflict")

        if confidence < 0.75:
            ambiguity_score += 0.30
            escalation_reasons.append(f"low_confidence:{confidence:.2f}")

        ambiguity_score = round(min(1.0, ambiguity_score), 3)
        recommend_hitl = bool(escalation_reasons)

        verdict: Literal["aligned", "conflict"] = "conflict" if conflicts else "aligned"
        return HypothesisEvaluationResult(
            verdict=verdict,
            conflicts=conflicts,
            warnings=warnings,
            suggested_service=top_svc,
            suggested_fault_family=(
                corr.likely_fault_family if corr.likely_fault_family != "unknown" else None
            ),
            suggested_actions=suggested_actions,
            ambiguity_score=ambiguity_score,
            recommend_hitl=recommend_hitl,
            escalation_reasons=escalation_reasons,
            alternative_actions=alternative_actions,
            safe_to_write_memory=(
                verdict == "aligned" and confidence >= 0.75 and not recommend_hitl
            ),
        )

    def analyze_incident_hypothesis(
        self,
        case_id: str,
        *,
        system: str,
        candidate_service: str | None = None,
        candidate_fault: str | None = None,
        proposed_action: str | None = None,
        target_service: str | None = None,
        confidence: float = 0.8,
        metrics: MetricAnomaliesResult | None = None,
        traces: TraceBottlenecksResult | None = None,
        logs: IncidentLogsResult | None = None,
        correlation: SignalCorrelationResult | None = None,
    ) -> IncidentHypothesisAnalysisResult:
        """Unified 6th MCP tool combining signal correlation and optional hypothesis evaluation.

        When called without candidate fields, returns the cross-modality `SignalCorrelationResult`.
        When `candidate_service`, `candidate_fault`, and `proposed_action` are provided, also runs
        deterministic contradiction + ambiguity HITL evaluation against the correlation snapshot.
        """
        corr = correlation or self.correlate_incident_signals(
            case_id, system=system, metrics=metrics, traces=traces, logs=logs
        )
        evaluation: HypothesisEvaluationResult | None = None
        if candidate_service and candidate_fault and proposed_action:
            evaluation = self.evaluate_candidate_hypothesis(
                case_id,
                system=system,
                candidate_service=candidate_service,
                candidate_fault=candidate_fault,
                proposed_action=proposed_action,
                target_service=target_service or candidate_service,
                confidence=confidence,
                correlation=corr,
            )
        return IncidentHypothesisAnalysisResult(correlation=corr, evaluation=evaluation)
