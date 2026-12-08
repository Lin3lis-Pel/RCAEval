"""Typed read-only diagnostic tools backing the AegisRCA MCP server.

All telemetry and knowledge-base access is constrained to parameterized queries over
PostgreSQL (`live_metrics`, `live_traces`, `live_logs`, `service_baselines`, and hybrid
RAG tables) — never raw arbitrary SQL or shell execution.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import psycopg
from pydantic import BaseModel, Field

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
        # Convert Python non-capturing `(?:...)` and `\b` anchors into PostgreSQL POSIX regex.
        error_regex = (
            ERROR_LOG_PATTERN.pattern.replace("(?:", "(").replace(r"\b", r"\y")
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
