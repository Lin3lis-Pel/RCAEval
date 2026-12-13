"""Seam tests for the 5 typed read-only MCP diagnostic tools."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from packages.rag.log_miner import is_error_log
from packages.rag.retriever import ALL_COLLECTIONS, CollectionName, RetrievalMode, SearchHit
from services.mcp_server.server import create_mcp_server
from services.mcp_server.tools import (
    DiagnosticToolkit,
    LiveLogRow,
    LiveMetricRow,
    LiveTraceRow,
)
from services.pipeline.baselines import BaselineKey, ServiceBaseline


class _FakeTelemetryRepository:
    """In-memory telemetry store implementing the repository seam for fast deterministic tests."""

    def __init__(
        self,
        *,
        baselines: dict[BaselineKey, ServiceBaseline] | None = None,
        metrics: list[LiveMetricRow] | None = None,
        traces: list[LiveTraceRow] | None = None,
        logs: list[LiveLogRow] | None = None,
    ) -> None:
        self._baselines = baselines or {}
        self._metrics = metrics or []
        self._traces = traces or []
        self._logs = logs or []

    def fetch_baselines(self, system: str) -> dict[BaselineKey, ServiceBaseline]:
        return {k: v for k, v in self._baselines.items() if k.system == system}

    def fetch_live_metrics(
        self,
        case_id: str,
        *,
        service: str | None = None,
        start_ts: int | None = None,
        end_ts: int | None = None,
    ) -> list[LiveMetricRow]:
        return [
            r
            for r in self._metrics
            if r.case_id == case_id
            and (service is None or r.service == service)
            and (start_ts is None or r.ts >= start_ts)
            and (end_ts is None or r.ts <= end_ts)
        ]

    def fetch_live_traces(
        self,
        case_id: str,
        *,
        service: str | None = None,
        start_ts_ms: int | None = None,
        end_ts_ms: int | None = None,
    ) -> list[LiveTraceRow]:
        return [
            r
            for r in self._traces
            if r.case_id == case_id
            and (service is None or r.service_name == service)
            and (start_ts_ms is None or r.start_time_ms >= start_ts_ms)
            and (end_ts_ms is None or r.start_time_ms <= end_ts_ms)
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
        terms = [t.lower() for t in (query or "").split() if len(t) >= 2]
        rows = [
            r
            for r in self._logs
            if r.case_id == case_id
            and (service is None or r.container_name == service)
            and (start_ts is None or r.ts >= start_ts)
            and (end_ts is None or r.ts <= end_ts)
            and (not errors_only or is_error_log(r.message))
            and (not terms or any(term in r.message.lower() for term in terms))
        ]
        return rows[:limit]


class _FakeRetriever:
    def __init__(self, hits: list[SearchHit]) -> None:
        self._hits = hits

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        system: str | None = None,
        collections: Sequence[CollectionName] = ALL_COLLECTIONS,
        top_k: int = 5,
        rerank: bool = False,
    ) -> list[SearchHit]:
        _ = (query, mode, rerank)
        filtered = [
            hit
            for hit in self._hits
            if hit.collection in collections
            and (system is None or hit.metadata.get("system") in (None, "all", system))
        ]
        return filtered[:top_k]


@pytest.mark.unit
def test_query_metric_anomalies_ranks_by_robust_zscore_and_reports_onset() -> None:
    baselines = {
        BaselineKey("ob", "emailservice", "cpu"): ServiceBaseline(
            system="ob",
            service="emailservice",
            metric_name="cpu",
            mean=5.0,
            std=1.0,
            p50=5.0,
            p95=6.5,
            p99=8.0,
            sample_count=500,
            source_case_count=10,
            source_case_ids=["train_1"],
        ),
        BaselineKey("ob", "checkoutservice", "latency-90"): ServiceBaseline(
            system="ob",
            service="checkoutservice",
            metric_name="latency-90",
            mean=0.05,
            std=0.01,
            p50=0.05,
            p95=0.07,
            p99=0.09,
            sample_count=500,
            source_case_count=10,
            source_case_ids=["train_1"],
        ),
    }
    metrics = [
        LiveMetricRow("case_1", "ob", 1000, "emailservice", {"cpu": 5.2}),
        LiveMetricRow("case_1", "ob", 1005, "emailservice", {"cpu": 35.0}),
        LiveMetricRow("case_1", "ob", 1010, "emailservice", {"cpu": 55.0}),
        LiveMetricRow("case_1", "ob", 1015, "checkoutservice", {"latency-90": 0.25}),
    ]
    toolkit = DiagnosticToolkit(_FakeTelemetryRepository(baselines=baselines, metrics=metrics))

    result = toolkit.query_metric_anomalies("case_1", z_threshold=4.0, top_k=5)

    assert result.case_id == "case_1"
    assert result.system == "ob"
    assert len(result.anomalies) == 2

    top = result.anomalies[0]
    assert top.service == "emailservice"
    assert top.metric_name == "cpu"
    assert top.peak_value == pytest.approx(55.0)
    # robust_scale = max(std=1.0, p95-p50=1.5, 1e-3) = 1.5 -> (55 - 5) / 1.5 = 33.333...
    assert top.peak_z_score == pytest.approx(50.0 / 1.5, abs=1e-3)
    assert top.first_breach_ts == 1005
    assert top.peak_ts == 1010
    assert top.breach_count == 2

    second = result.anomalies[1]
    assert second.service == "checkoutservice"
    assert second.first_breach_ts == 1015


@pytest.mark.unit
def test_query_trace_bottlenecks_reconstructs_parent_to_deepest_failing_leaf_chain() -> None:
    traces = [
        # Failing trace t1: frontend -> checkoutservice -> adservice (leaf gRPC code 14 UNAVAILABLE)
        LiveTraceRow("case_2", "ob", 1_000_000, "t1", "s1", None, "frontend", "GET /", 180.0, 14),
        LiveTraceRow(
            "case_2", "ob", 1_000_005, "t1", "s2", "s1", "checkoutservice", "PlaceOrder", 160.0, 14
        ),
        LiveTraceRow("case_2", "ob", 1_000_010, "t1", "s3", "s2", "adservice", "GetAds", 145.0, 14),
        # Healthy trace t2
        LiveTraceRow("case_2", "ob", 1_000_100, "t2", "s4", None, "frontend", "GET /", 12.0, 0),
        LiveTraceRow("case_2", "ob", 1_000_102, "t2", "s5", "s4", "adservice", "GetAds", 4.0, 0),
    ]
    toolkit = DiagnosticToolkit(_FakeTelemetryRepository(traces=traces))

    result = toolkit.query_trace_bottlenecks("case_2", top_k=5)

    assert result.total_spans_scanned == 5
    assert result.total_error_spans == 3
    assert len(result.error_chains) == 1

    chain = result.error_chains[0]
    assert chain.path == ["frontend", "checkoutservice", "adservice"]
    assert chain.leaf_service == "adservice"
    assert chain.leaf_operation == "GetAds"
    assert chain.leaf_status_code == 14
    assert chain.occurrences == 1

    failing_services = {op.service for op in result.failing_operations}
    assert failing_services == {"frontend", "checkoutservice", "adservice"}


@pytest.mark.unit
def test_search_incident_logs_clusters_templates_and_filters_errors() -> None:
    logs = [
        LiveLogRow("case_3", "ob", 100, "adservice", "INFO served request id=101"),
        LiveLogRow("case_3", "ob", 101, "adservice", "ERROR NullPointerException for req=201"),
        LiveLogRow("case_3", "ob", 102, "adservice", "ERROR NullPointerException for req=202"),
        LiveLogRow("case_3", "ob", 103, "adservice", "ERROR NullPointerException for req=203"),
        LiveLogRow("case_3", "ob", 104, "frontend", "ERROR rpc Unavailable calling adservice"),
    ]
    toolkit = DiagnosticToolkit(_FakeTelemetryRepository(logs=logs))

    result = toolkit.search_incident_logs("case_3", service="adservice", errors_only=True, top_k=5)

    assert result.total_matched_lines == 3
    assert len(result.clusters) == 1
    cluster = result.clusters[0]
    assert cluster.service == "adservice"
    assert cluster.count == 3
    assert cluster.error_count == 3
    assert cluster.error_rate == pytest.approx(1.0)
    assert cluster.first_ts == 101
    assert cluster.last_ts == 103
    assert "NullPointerException" in cluster.template_text


@pytest.mark.unit
def test_search_knowledge_base_filters_by_system_and_returns_ranked_hits() -> None:
    ob_hit = SearchHit(
        collection="kb_documents",
        item_id="runbook-resource-saturation",
        title="CPU and Memory Saturation Runbook",
        content="Check leaf service CPU before blaming upstream callers.",
        score=0.032,
        metadata={"doc_type": "runbook", "system": "all"},
    )
    tt_only_hit = SearchHit(
        collection="historical_postmortems",
        item_id="re2tt_case_1",
        title="ts-route-service (cpu)",
        content="Train Ticket route service saturation.",
        score=0.045,
        metadata={"system": "tt"},
    )
    toolkit = DiagnosticToolkit(
        _FakeTelemetryRepository(),
        retriever=_FakeRetriever([tt_only_hit, ob_hit]),
    )

    result = toolkit.search_knowledge_base(
        "emailservice cpu spike", system="ob", mode="hybrid", top_k=3
    )

    assert len(result.hits) == 1
    assert result.hits[0].item_id == "runbook-resource-saturation"
    assert result.hits[0].collection == "kb_documents"


@pytest.mark.unit
def test_search_incident_logs_errors_only_not_truncated_by_prefault_info_volume() -> None:
    # 2,500 pre-fault INFO lines exceed the default 2,000-row fetch cap; errors_only pushdown
    # must still surface post-fault errors rather than truncating them before filtering.
    logs = [
        LiveLogRow("case_vol", "ob", i, "adservice", f"INFO heartbeat tick={i + 10_000}")
        for i in range(2500)
    ]
    logs.append(
        LiveLogRow("case_vol", "ob", 3000, "adservice", "ERROR OutOfMemoryError heap exhausted")
    )
    toolkit = DiagnosticToolkit(_FakeTelemetryRepository(logs=logs))

    result = toolkit.search_incident_logs(
        "case_vol", service="adservice", errors_only=True, top_k=5
    )

    assert result.total_matched_lines == 1
    assert len(result.clusters) == 1
    assert "OutOfMemoryError" in result.clusters[0].template_text


@pytest.mark.unit
def test_get_service_topology_returns_upstream_and_downstream_neighbors() -> None:
    toolkit = DiagnosticToolkit(_FakeTelemetryRepository())

    ob_topo = toolkit.get_service_topology("ob", service="cartservice")
    assert ob_topo.system == "ob"
    assert sorted(ob_topo.upstream_callers) == ["checkoutservice", "frontend"]
    assert ob_topo.downstream_dependencies == ["redis"]

    tt_topo = toolkit.get_service_topology("tt", service="ts-train-service")
    assert tt_topo.system == "tt"
    assert sorted(tt_topo.upstream_callers) == [
        "ts-basic-service",
        "ts-travel-service",
        "ts-travel2-service",
    ]
    assert tt_topo.downstream_dependencies == []

    with pytest.raises(ValueError, match="Unsupported system"):
        toolkit.get_service_topology("unknown_system")


@pytest.mark.unit
def test_query_trace_bottlenecks_preserves_downstream_leaf_when_filtered_by_upstream() -> None:
    traces = [
        LiveTraceRow("case_4", "ob", 1_000_000, "t1", "s1", None, "frontend", "GET /", 200.0, 4),
        LiveTraceRow(
            "case_4", "ob", 1_000_005, "t1", "s2", "s1", "checkoutservice", "PlaceOrder", 190.0, 4
        ),
        LiveTraceRow(
            "case_4", "ob", 1_000_010, "t1", "s3", "s2", "paymentservice", "Charge", 180.0, 4
        ),
    ]
    toolkit = DiagnosticToolkit(_FakeTelemetryRepository(traces=traces))

    result = toolkit.query_trace_bottlenecks("case_4", service="checkoutservice", top_k=5)

    assert len(result.error_chains) == 1
    assert result.error_chains[0].path == ["frontend", "checkoutservice", "paymentservice"]
    assert result.error_chains[0].leaf_service == "paymentservice"
    assert [op.service for op in result.failing_operations] == ["checkoutservice"]


@pytest.mark.unit
def test_mcp_server_registers_lean5_unified6_and_legacy7_profiles() -> None:
    toolkit = DiagnosticToolkit(_FakeTelemetryRepository())

    def _tool_names(profile: str) -> set[str]:
        server = create_mcp_server(toolkit, profile=profile)  # type: ignore[arg-type]
        coro = server.list_tools()
        try:
            coro.send(None)
        except StopIteration as stop:
            tools = stop.value
        else:
            coro.close()
            raise AssertionError("Expected MCPServer.list_tools() to complete synchronously")
        for tool in tools:
            assert tool.description
            assert tool.input_schema.get("type") == "object"
            assert tool.output_schema is not None
        return {tool.name for tool in tools}

    core = {
        "query_metric_anomalies",
        "query_trace_bottlenecks",
        "search_incident_logs",
        "search_knowledge_base",
        "get_service_topology",
    }
    assert _tool_names("lean_5") == core
    assert _tool_names("unified_6") == core | {"analyze_incident_hypothesis"}
    assert _tool_names("legacy_7") == core | {
        "correlate_incident_signals",
        "evaluate_candidate_hypothesis",
    }


@pytest.mark.unit
def test_edge_ingress_services_inferred_from_topology_graph() -> None:
    from services.mcp_server.tools import edge_ingress_services

    assert "frontend" in edge_ingress_services("ob")
    assert "emailservice" not in edge_ingress_services("ob")
    assert "ts-ui-dashboard" in edge_ingress_services("tt")
    assert "ts-auth-service" not in edge_ingress_services("tt")
    # Also infers unknown ingress services from observed trace edges alone.
    inferred = edge_ingress_services(
        "custom", observed_edges=[("api-gateway", "orders"), ("orders", "payments")]
    )
    assert inferred == {"api-gateway"}


@pytest.mark.unit
def test_correlate_incident_signals_classifies_grpc_unimplemented_as_code_not_cpu() -> None:
    """Fast gRPC status=12 errors with low physical CPU must classify as code defect, not CPU."""
    baselines = {
        BaselineKey(system="ob", service="adservice", metric_name="cpu"): ServiceBaseline(
            system="ob",
            service="adservice",
            metric_name="cpu",
            mean=2.0,
            std=0.2,
            p50=2.0,
            p95=2.3,
            p99=2.5,
            sample_count=100,
            source_case_count=3,
            source_case_ids=("train_1", "train_2", "train_3"),
        ),
    }
    metrics = [
        LiveMetricRow(
            case_id="case_code",
            system="ob",
            ts=1700000100 + i,
            service="adservice",
            metrics={"cpu": 7.5},  # high z-score (~27.5) but low physical CPU utilization (< 15%)
        )
        for i in range(5)
    ]
    traces = [
        LiveTraceRow(
            case_id="case_code",
            system="ob",
            trace_id=f"t{i}",
            span_id=f"s{i}",
            parent_span_id="p0",
            service_name="adservice",
            operation_name="hipstershop.AdService/GetAds",
            start_time_ms=1700000100000 + i * 100,
            duration_ms=1.5,
            status_code=12,
        )
        for i in range(15)
    ]
    toolkit = DiagnosticToolkit(
        _FakeTelemetryRepository(baselines=baselines, metrics=metrics, traces=traces)
    )

    corr = toolkit.correlate_incident_signals("case_code", system="ob")
    assert corr.top_suspect_service == "adservice"
    assert corr.likely_fault_family == "code"
    assert corr.likely_fault_candidates[0] in {"f1", "f2", "f3"}
    assert "adservice" in corr.recommended_kb_query
    assert "case_code" not in corr.recommended_kb_query

    # Tool 7 must flag claiming CPU saturation + scale_replicas as a conflict and block memory writes.
    bad_eval = toolkit.evaluate_candidate_hypothesis(
        "case_code",
        system="ob",
        candidate_service="adservice",
        candidate_fault="cpu",
        proposed_action="scale_replicas",
        target_service="adservice",
        confidence=0.92,
        correlation=corr,
    )
    assert bad_eval.verdict == "conflict"
    assert bad_eval.safe_to_write_memory is False
    assert any("code" in c.lower() or "cpu" in c.lower() for c in bad_eval.conflicts)

    good_eval = toolkit.evaluate_candidate_hypothesis(
        "case_code",
        system="ob",
        candidate_service="adservice",
        candidate_fault="f3",
        proposed_action="rollback_release",
        target_service="adservice",
        confidence=0.92,
        correlation=corr,
    )
    assert good_eval.verdict == "aligned"
    assert good_eval.safe_to_write_memory is True
    assert good_eval.conflicts == []


@pytest.mark.unit
def test_correlate_incident_signals_maps_ui_login_503_to_ts_auth_service() -> None:
    """Explicit HTTP 503 login failures in ts-ui-dashboard must map to ts-auth-service over stale latency."""
    traces = [
        # Stale latency blip 10 minutes earlier on an unrelated service
        LiveTraceRow(
            case_id="case_auth",
            system="tt",
            trace_id="t_old",
            span_id="s_old",
            parent_span_id="",
            service_name="ts-price-service",
            operation_name="GET /price",
            start_time_ms=1700000000000,
            duration_ms=420.0,
            status_code=0,
        ),
    ]
    logs = [
        # Timestamp `.503` INFO line must NOT count as a 5xx error
        LiveLogRow(
            case_id="case_auth",
            system="tt",
            container_name="ts-price-service",
            ts=1700000600,
            message="2024-01-01 17:17:10.503  INFO 1 --- [http-nio] started request",
        ),
        *[
            LiveLogRow(
                case_id="case_auth",
                system="tt",
                container_name="ts-ui-dashboard",
                ts=1700000600 + i,
                message='10.0.0.1 - "POST /api/v1/users/login HTTP/1.1" 503 197',
            )
            for i in range(8)
        ],
    ]
    toolkit = DiagnosticToolkit(_FakeTelemetryRepository(traces=traces, logs=logs))

    corr = toolkit.correlate_incident_signals("case_auth", system="tt")
    assert corr.top_suspect_service == "ts-auth-service"
    assert corr.likely_fault_family == "code"
    assert "ts-auth-service" in corr.recommended_kb_query


@pytest.mark.unit
def test_dual_signal_ambiguity_triggers_hitl_escalation_and_blocks_memory_write() -> None:
    """Simultaneous CPU saturation + HTTP 503 login errors must trigger Tool 7 HITL escalation."""
    baselines = {
        BaselineKey(system="tt", service="ts-auth-service", metric_name="cpu"): ServiceBaseline(
            system="tt",
            service="ts-auth-service",
            metric_name="cpu",
            mean=5.0,
            std=1.0,
            p50=5.0,
            p95=6.0,
            p99=7.0,
            sample_count=100,
            source_case_count=3,
            source_case_ids=("train_1", "train_2", "train_3"),
        ),
    }
    metrics = [
        LiveMetricRow(
            case_id="case_ambig",
            system="tt",
            ts=1700000600 + i,
            service="ts-auth-service",
            metrics={"cpu": 78.6},  # physical CPU saturation (>15%, >5x baseline, z>7)
        )
        for i in range(5)
    ]
    logs = [
        LiveLogRow(
            case_id="case_ambig",
            system="tt",
            container_name="ts-ui-dashboard",
            ts=1700000600 + i,
            message='10.0.0.1 - "POST /api/v1/users/login HTTP/1.1" 503 197',
        )
        for i in range(8)
    ]
    toolkit = DiagnosticToolkit(
        _FakeTelemetryRepository(baselines=baselines, metrics=metrics, logs=logs)
    )

    corr = toolkit.correlate_incident_signals("case_ambig", system="tt")
    assert corr.top_suspect_service == "ts-auth-service"
    assert set(corr.competing_fault_families) == {"resource", "code"}

    eval_res = toolkit.evaluate_candidate_hypothesis(
        "case_ambig",
        system="tt",
        candidate_service="ts-auth-service",
        candidate_fault="cpu",
        proposed_action="scale_replicas",
        target_service="ts-auth-service",
        confidence=0.90,
        correlation=corr,
    )
    assert eval_res.recommend_hitl is True
    assert eval_res.ambiguity_score >= 0.5
    assert any("competing_fault_families" in r for r in eval_res.escalation_reasons)
    assert "rollback_release" in eval_res.alternative_actions
    assert eval_res.safe_to_write_memory is False
