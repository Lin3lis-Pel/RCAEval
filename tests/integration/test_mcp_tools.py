"""Live PostgreSQL integration test exercising all 5 typed read-only MCP diagnostic tools."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Sequence

import psycopg
import pytest

from packages.common.config import get_settings
from packages.rag.models import KBDocumentRecord
from packages.rag.retriever import HybridRetriever, upsert_kb_documents
from services.mcp_server.server import create_mcp_server
from services.mcp_server.tools import DiagnosticToolkit, PostgresTelemetryRepository
from services.pipeline.baselines import ServiceBaseline, upsert_baselines
from services.pipeline.migrations import apply_migrations

_TEST_CASE_ID = "__it_mcp_case_ob_01"
_TEST_SYSTEM = "ob"
_TEST_SERVICE = "__it_mcp_leaf_svc"
_TEST_UPSTREAM = "__it_mcp_upstream_svc"
_TEST_DOC_ID = "__it_mcp_runbook_01"


class _DeterministicEmbedder:
    """Offline 384d embedder keeping live Postgres integration tests free of network calls."""

    @property
    def dimensions(self) -> int:
        return 384

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 384
            for token in text.lower().split():
                idx = sum(ord(ch) for ch in token) % 384
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


@pytest.mark.integration
def test_mcp_diagnostic_tools_against_live_postgres() -> None:
    dsn = get_settings().postgres_dsn
    apply_migrations(dsn)

    embedder = _DeterministicEmbedder()
    baseline = ServiceBaseline(
        system=_TEST_SYSTEM,
        service=_TEST_SERVICE,
        metric_name="cpu",
        mean=4.0,
        std=1.0,
        p50=4.0,
        p95=5.5,
        p99=7.0,
        sample_count=100,
        source_case_count=1,
        source_case_ids=["__it_mcp_train_only"],
    )
    doc = KBDocumentRecord(
        doc_id=_TEST_DOC_ID,
        source_path="data/runbooks/it-mcp-test.md",
        doc_type="runbook",
        system=_TEST_SYSTEM,
        fault_category="resource",
        title="Leaf Service CPU Saturation Integration Fixture",
        content=(
            f"When {_TEST_SERVICE} CPU spikes above p99 and {_TEST_UPSTREAM} logs "
            "DeadlineExceeded gRPC code 4, inspect leaf container throttling."
        ),
        metadata={"fixture": True},
    )

    try:
        upsert_baselines(dsn, [baseline])
        upsert_kb_documents(dsn, [doc], embedder.embed_texts([f"{doc.title}\n{doc.content}"]))

        with (
            psycopg.connect(dsn, connect_timeout=5) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            cur.executemany(
                "INSERT INTO live_metrics (case_id, system, ts, service, metrics) "
                "VALUES (%s, %s, %s, %s, %s::jsonb)",
                [
                    (_TEST_CASE_ID, _TEST_SYSTEM, 2000, _TEST_SERVICE, json.dumps({"cpu": 4.2})),
                    (_TEST_CASE_ID, _TEST_SYSTEM, 2005, _TEST_SERVICE, json.dumps({"cpu": 42.0})),
                    (_TEST_CASE_ID, _TEST_SYSTEM, 2010, _TEST_SERVICE, json.dumps({"cpu": 64.0})),
                ],
            )
            cur.executemany(
                "INSERT INTO live_traces "
                "(case_id, system, start_time_ms, trace_id, span_id, parent_span_id, "
                "service_name, operation_name, duration_ms, status_code) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        _TEST_CASE_ID,
                        _TEST_SYSTEM,
                        2_005_000,
                        "it_trace_1",
                        "sp_root",
                        None,
                        _TEST_UPSTREAM,
                        "HandleRequest",
                        250.0,
                        4,
                    ),
                    (
                        _TEST_CASE_ID,
                        _TEST_SYSTEM,
                        2_005_010,
                        "it_trace_1",
                        "sp_leaf",
                        "sp_root",
                        _TEST_SERVICE,
                        "ComputeWork",
                        230.0,
                        4,
                    ),
                ],
            )
            cur.executemany(
                "INSERT INTO live_logs (case_id, system, ts, container_name, message) "
                "VALUES (%s, %s, %s, %s, %s)",
                [
                    (_TEST_CASE_ID, _TEST_SYSTEM, 2001, _TEST_SERVICE, "INFO healthy heartbeat 1"),
                    (
                        _TEST_CASE_ID,
                        _TEST_SYSTEM,
                        2006,
                        _TEST_SERVICE,
                        "ERROR DeadlineExceeded while processing order 501",
                    ),
                    (
                        _TEST_CASE_ID,
                        _TEST_SYSTEM,
                        2007,
                        _TEST_SERVICE,
                        "ERROR DeadlineExceeded while processing order 502",
                    ),
                ],
            )

        toolkit = DiagnosticToolkit(
            repository=PostgresTelemetryRepository(dsn),
            retriever=HybridRetriever(dsn, embedder=embedder),
        )

        # 1. Metric anomalies
        metrics_res = toolkit.query_metric_anomalies(_TEST_CASE_ID, z_threshold=4.0, top_k=5)
        assert len(metrics_res.anomalies) == 1
        assert metrics_res.anomalies[0].service == _TEST_SERVICE
        assert metrics_res.anomalies[0].first_breach_ts == 2005
        assert metrics_res.anomalies[0].peak_value == pytest.approx(64.0)

        # 2. Trace bottlenecks (filtered by upstream service must still preserve leaf chain!)
        traces_res = toolkit.query_trace_bottlenecks(_TEST_CASE_ID, service=_TEST_UPSTREAM, top_k=5)
        assert traces_res.total_error_spans == 2
        assert len(traces_res.error_chains) == 1
        assert traces_res.error_chains[0].path == [_TEST_UPSTREAM, _TEST_SERVICE]
        assert traces_res.error_chains[0].leaf_service == _TEST_SERVICE

        # 3. Incident logs (lexical search + Drain3 clustering)
        logs_res = toolkit.search_incident_logs(
            _TEST_CASE_ID, service=_TEST_SERVICE, query="DeadlineExceeded", errors_only=True
        )
        assert logs_res.total_matched_lines == 2
        assert len(logs_res.clusters) == 1
        assert logs_res.clusters[0].error_count == 2

        # 4. Hybrid KB search
        kb_res = toolkit.search_knowledge_base(
            f"{_TEST_SERVICE} CPU DeadlineExceeded",
            system=_TEST_SYSTEM,
            mode="hybrid",
            collections=["kb_documents"],
            top_k=3,
        )
        assert any(hit.item_id == _TEST_DOC_ID for hit in kb_res.hits)

        # 5. Service topology + full MCPServer protocol dispatch
        topo_res = toolkit.get_service_topology("ob", service="emailservice")
        assert topo_res.upstream_callers == ["checkoutservice"]

        mcp_server = create_mcp_server(toolkit)
        mcp_result = asyncio.run(
            mcp_server.call_tool(
                "query_metric_anomalies",
                {"case_id": _TEST_CASE_ID, "z_threshold": 4.0, "top_k": 5},
            )
        )
        assert _TEST_SERVICE in str(mcp_result)
    finally:
        with (
            psycopg.connect(dsn, connect_timeout=5) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            cur.execute("DELETE FROM live_metrics WHERE case_id = %s", (_TEST_CASE_ID,))
            cur.execute("DELETE FROM live_traces WHERE case_id = %s", (_TEST_CASE_ID,))
            cur.execute("DELETE FROM live_logs WHERE case_id = %s", (_TEST_CASE_ID,))
            cur.execute(
                "DELETE FROM service_baselines WHERE system = %s AND service = %s",
                (_TEST_SYSTEM, _TEST_SERVICE),
            )
            cur.execute("DELETE FROM kb_documents WHERE doc_id = %s", (_TEST_DOC_ID,))
