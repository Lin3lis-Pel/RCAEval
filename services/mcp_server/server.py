"""Model Context Protocol (MCP) server exposing read-only AegisRCA diagnostic tools.

Runs as a standalone stdio (or streamable-HTTP) MCP server so the Phase 5 LangGraph agent
and external SRE MCP clients access PostgreSQL telemetry strictly through typed tool schemas.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Literal, TypeVar

from mcp.server.mcpserver import MCPServer
from opentelemetry import trace
from prometheus_client import Counter, start_http_server

from packages.common.config import Settings, get_settings
from packages.common.logging import configure_logging
from packages.gateway.client import (
    DeterministicStubGateway,
    GatewayConfig,
    OpenRouterGateway,
    is_configured_api_key,
)
from packages.rag.embedder import OpenRouterEmbedder
from packages.rag.retriever import (
    CollectionName,
    HybridRetriever,
    LexicalSymptomReranker,
    RetrievalMode,
)
from services.mcp_server.tools import (
    DiagnosticToolkit,
    HypothesisEvaluationResult,
    IncidentHypothesisAnalysisResult,
    IncidentLogsResult,
    KnowledgeSearchResult,
    MetricAnomaliesResult,
    PostgresTelemetryRepository,
    ServiceTopologyResult,
    SignalCorrelationResult,
    TraceBottlenecksResult,
)

ToolProfile = Literal["lean_5", "unified_6", "legacy_7"]

MCP_TOOL_CALLS_TOTAL = Counter(
    "aegis_mcp_tool_calls_total",
    "Total read-only MCP diagnostic tool invocations by tool name and status.",
    ["tool_name", "status"],
)

_TRACER = trace.get_tracer("aegis.mcp_server")
_T = TypeVar("_T")


def _instrument_call(tool_name: str, fn: Callable[[], _T]) -> _T:
    with _TRACER.start_as_current_span(f"mcp.tool.{tool_name}") as span:
        span.set_attribute("mcp.tool.name", tool_name)
        try:
            result = fn()
            MCP_TOOL_CALLS_TOTAL.labels(tool_name=tool_name, status="ok").inc()
            return result
        except Exception as exc:
            span.record_exception(exc)
            MCP_TOOL_CALLS_TOTAL.labels(tool_name=tool_name, status="error").inc()
            raise


def build_default_toolkit(
    settings: Settings | None = None,
    *,
    enable_embeddings: bool = True,
) -> DiagnosticToolkit:
    """Wire PostgreSQL telemetry repository and hybrid RAG retriever from runtime settings."""
    cfg = settings or get_settings()
    repository = PostgresTelemetryRepository(cfg.postgres_dsn)

    embedder: OpenRouterEmbedder | None = None
    if enable_embeddings:
        if cfg.gateway_mode == "deterministic_stub":
            stub_gateway = DeterministicStubGateway(
                GatewayConfig.from_settings(cfg), stub_latency_ms=0
            )
            embedder = OpenRouterEmbedder(
                model=cfg.embedding_model,
                dimensions=cfg.embedding_dimensions,
                gateway=stub_gateway,
            )
        else:
            api_key = cfg.openrouter_api_key.get_secret_value()
            if is_configured_api_key(api_key):
                gateway = OpenRouterGateway(GatewayConfig.from_settings(cfg))
                embedder = OpenRouterEmbedder(
                    model=cfg.embedding_model,
                    dimensions=cfg.embedding_dimensions,
                    gateway=gateway,
                )

    retriever = HybridRetriever(
        cfg.postgres_dsn, embedder=embedder, reranker=LexicalSymptomReranker()
    )
    return DiagnosticToolkit(repository=repository, retriever=retriever)


def create_mcp_server(
    toolkit: DiagnosticToolkit,
    *,
    profile: ToolProfile = "unified_6",
) -> MCPServer:
    """Create and register typed read-only diagnostic tools for the requested MCP tool profile.

    Profiles:
      - `lean_5`: 5 atomic data tools only (correlation & hypothesis checks run in-orchestrator).
      - `unified_6`: 5 atomic data tools + 1 unified `analyze_incident_hypothesis` tool.
      - `legacy_7`: 5 atomic data tools + separate `correlate_incident_signals` and
        `evaluate_candidate_hypothesis` tools.
    """
    server = MCPServer(
        name="aegis-rca-mcp",
        instructions=(
            "Read-only AIOps diagnostic tools over PostgreSQL telemetry windows, "
            "80% historical service baselines, Drain3 log templates, and hybrid RAG runbooks."
        ),
    )

    @server.tool(
        name="query_metric_anomalies",
        description=(
            "Rank anomalous service metrics for an incident case against 80% normal baselines "
            "using robust z-scores, returning peak values and earliest breach timestamps."
        ),
    )
    def query_metric_anomalies(
        case_id: str,
        system: str | None = None,
        service: str | None = None,
        start_ts: int | None = None,
        end_ts: int | None = None,
        z_threshold: float = 3.0,
        top_k: int = 10,
    ) -> MetricAnomaliesResult:
        return _instrument_call(
            "query_metric_anomalies",
            lambda: toolkit.query_metric_anomalies(
                case_id,
                system=system,
                service=service,
                start_ts=start_ts,
                end_ts=end_ts,
                z_threshold=z_threshold,
                top_k=top_k,
            ),
        )

    @server.tool(
        name="query_trace_bottlenecks",
        description=(
            "Inspect live distributed traces for failing gRPC/HTTP-5xx call chains "
            "(root -> deepest failing leaf) and p95 latency bottlenecks per operation."
        ),
    )
    def query_trace_bottlenecks(
        case_id: str,
        service: str | None = None,
        start_ts_ms: int | None = None,
        end_ts_ms: int | None = None,
        top_k: int = 10,
    ) -> TraceBottlenecksResult:
        return _instrument_call(
            "query_trace_bottlenecks",
            lambda: toolkit.query_trace_bottlenecks(
                case_id,
                service=service,
                start_ts_ms=start_ts_ms,
                end_ts_ms=end_ts_ms,
                top_k=top_k,
            ),
        )

    @server.tool(
        name="search_incident_logs",
        description=(
            "Search live container logs for an incident case and compress matched lines into "
            "Drain3 structural templates ranked by error count and frequency."
        ),
    )
    def search_incident_logs(
        case_id: str,
        service: str | None = None,
        query: str | None = None,
        errors_only: bool = False,
        start_ts: int | None = None,
        end_ts: int | None = None,
        top_k: int = 10,
    ) -> IncidentLogsResult:
        return _instrument_call(
            "search_incident_logs",
            lambda: toolkit.search_incident_logs(
                case_id,
                service=service,
                query=query,
                errors_only=errors_only,
                start_ts=start_ts,
                end_ts=end_ts,
                top_k=top_k,
            ),
        )

    @server.tool(
        name="search_knowledge_base",
        description=(
            "Run PostgreSQL hybrid RAG (pgvector HNSW + tsvector RRF) over SRE runbooks, "
            "80%-split historical postmortems, and Drain3 log templates."
        ),
    )
    def search_knowledge_base(
        query: str,
        system: str | None = None,
        mode: RetrievalMode = "hybrid",
        collections: list[CollectionName] | None = None,
        top_k: int = 5,
    ) -> KnowledgeSearchResult:
        return _instrument_call(
            "search_knowledge_base",
            lambda: toolkit.search_knowledge_base(
                query,
                system=system,
                mode=mode,
                collections=collections,
                top_k=top_k,
            ),
        )

    @server.tool(
        name="get_service_topology",
        description=(
            "Return the directed microservice dependency graph and upstream/downstream neighbors "
            "for Online Boutique ('ob') or Train Ticket ('tt')."
        ),
    )
    def get_service_topology(
        system: str,
        service: str | None = None,
    ) -> ServiceTopologyResult:
        return _instrument_call(
            "get_service_topology",
            lambda: toolkit.get_service_topology(system, service=service),
        )

    if profile == "unified_6":

        @server.tool(
            name="analyze_incident_hypothesis",
            description=(
                "Cross-correlate metrics, traces, error logs, and topology into physical fault "
                "hypotheses and optionally validate a candidate (service, fault, action) for "
                "contradictions, dual-signal HITL ambiguity, and memory-write safety."
            ),
        )
        def analyze_incident_hypothesis(
            case_id: str,
            system: str,
            candidate_service: str | None = None,
            candidate_fault: str | None = None,
            proposed_action: str | None = None,
            target_service: str | None = None,
            confidence: float = 0.8,
        ) -> IncidentHypothesisAnalysisResult:
            return _instrument_call(
                "analyze_incident_hypothesis",
                lambda: toolkit.analyze_incident_hypothesis(
                    case_id,
                    system=system,
                    candidate_service=candidate_service,
                    candidate_fault=candidate_fault,
                    proposed_action=proposed_action,
                    target_service=target_service,
                    confidence=confidence,
                ),
            )

    elif profile == "legacy_7":

        @server.tool(
            name="correlate_incident_signals",
            description=(
                "Cross-correlate metrics, traces, error logs, and topology to decode gRPC/HTTP error "
                "codes, separate physical resource saturation from minor spikes, filter stale pre-fault "
                "noise, and produce a symptom-grounded knowledge-base query."
            ),
        )
        def correlate_incident_signals(
            case_id: str,
            system: str,
        ) -> SignalCorrelationResult:
            return _instrument_call(
                "correlate_incident_signals",
                lambda: toolkit.correlate_incident_signals(case_id, system=system),
            )

        @server.tool(
            name="evaluate_candidate_hypothesis",
            description=(
                "Self-evaluate a candidate root-cause service, fault class, and proposed remediation "
                "against correlated telemetry evidence to flag physical signal conflicts before acting."
            ),
        )
        def evaluate_candidate_hypothesis(
            case_id: str,
            system: str,
            candidate_service: str,
            candidate_fault: str,
            proposed_action: str,
            target_service: str,
            confidence: float = 0.8,
        ) -> HypothesisEvaluationResult:
            return _instrument_call(
                "evaluate_candidate_hypothesis",
                lambda: toolkit.evaluate_candidate_hypothesis(
                    case_id,
                    system=system,
                    candidate_service=candidate_service,
                    candidate_fault=candidate_fault,
                    proposed_action=proposed_action,
                    target_service=target_service,
                    confidence=confidence,
                ),
            )

    return server


def main(argv: list[str] | None = None) -> int:
    """Start the AegisRCA MCP server over stdio or streamable HTTP."""
    parser = argparse.ArgumentParser(description="AegisRCA read-only MCP diagnostic server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=9102,
        help="Prometheus /metrics HTTP port (set 0 to disable).",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)

    if args.metrics_port > 0:
        start_http_server(args.metrics_port)

    toolkit = build_default_toolkit(settings)
    server = create_mcp_server(toolkit)
    transport: Literal["stdio", "streamable-http"] = args.transport
    server.run(transport=transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
