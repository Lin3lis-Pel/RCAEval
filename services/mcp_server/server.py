"""Model Context Protocol (MCP) server exposing read-only AegisRCA diagnostic tools.

Runs as a standalone stdio (or streamable-HTTP) MCP server so the Phase 5 LangGraph agent
and external SRE MCP clients access PostgreSQL telemetry strictly through typed tool schemas.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Literal, TypeVar

from mcp.server.mcpserver import MCPServer
from prometheus_client import Counter

from packages.common.config import Settings, get_settings
from packages.common.logging import configure_logging
from packages.gateway.client import GatewayConfig, OpenRouterGateway
from packages.rag.embedder import OpenRouterEmbedder
from packages.rag.retriever import CollectionName, HybridRetriever, RetrievalMode
from services.mcp_server.tools import (
    DiagnosticToolkit,
    IncidentLogsResult,
    KnowledgeSearchResult,
    MetricAnomaliesResult,
    PostgresTelemetryRepository,
    ServiceTopologyResult,
    TraceBottlenecksResult,
)

MCP_TOOL_CALLS_TOTAL = Counter(
    "aegis_mcp_tool_calls_total",
    "Total read-only MCP diagnostic tool invocations by tool name and status.",
    ["tool_name", "status"],
)

_T = TypeVar("_T")


def _instrument_call(tool_name: str, fn: Callable[[], _T]) -> _T:
    try:
        result = fn()
        MCP_TOOL_CALLS_TOTAL.labels(tool_name=tool_name, status="ok").inc()
        return result
    except Exception:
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
        api_key = cfg.openrouter_api_key.get_secret_value().strip()
        if api_key and not api_key.startswith(("replace_with_", "paste_your_")):
            gateway = OpenRouterGateway(GatewayConfig.from_settings(cfg))
            embedder = OpenRouterEmbedder(
                model=cfg.embedding_model,
                dimensions=cfg.embedding_dimensions,
                gateway=gateway,
            )

    retriever = HybridRetriever(cfg.postgres_dsn, embedder=embedder)
    return DiagnosticToolkit(repository=repository, retriever=retriever)


def create_mcp_server(toolkit: DiagnosticToolkit) -> MCPServer:
    """Create and register the 5 typed read-only diagnostic tools on an `MCPServer` instance."""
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

    return server


def main(argv: list[str] | None = None) -> int:
    """Start the AegisRCA MCP server over stdio or streamable HTTP."""
    parser = argparse.ArgumentParser(description="AegisRCA read-only MCP diagnostic server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)

    toolkit = build_default_toolkit(settings)
    server = create_mcp_server(toolkit)
    transport: Literal["stdio", "streamable-http"] = args.transport
    server.run(transport=transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
