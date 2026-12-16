"""Unit tests for Phase 7 readiness probe, benchmarks API, async SSE trigger, and stub gateway."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from packages.gateway.client import DeterministicStubGateway, GatewayConfig, ModelTier
from services.api.agent.graph import RCAAgentOrchestrator
from services.api.app import create_app
from services.api.repository import InMemoryAgentRepository
from services.mcp_server.tools import DiagnosticToolkit
from tests.unit.test_langgraph_agent import _FakeKB, _FakeRepo


def _make_stub_gateway(latency_ms: int = 0) -> DeterministicStubGateway:
    cfg = GatewayConfig(
        api_key="",
        base_url="https://openrouter.ai/api/v1",
        model_fast="stub-fast",
        model_reasoning="stub-reasoning",
        model_judge="stub-judge",
        max_cost_usd=0.25,
    )
    return DeterministicStubGateway(cfg, stub_latency_ms=latency_ms)


@pytest.mark.unit
def test_deterministic_stub_gateway_zero_cost_end_to_end() -> None:
    gateway = _make_stub_gateway(latency_ms=0)
    fast_resp = gateway.chat(
        [{"role": "user", "content": '{"primary_suspect":"checkoutservice","fault_hint":"delay"}'}],
        tier=ModelTier.FAST,
    )
    assert fast_resp.cost_usd == 0.0
    assert json.loads(fast_resp.content)["suspected_services"] == ["checkoutservice"]

    reason_resp = gateway.chat(
        [
            {
                "role": "user",
                "content": '{"service":"checkoutservice","metric":"cpu","fault_hint":"cpu"}',
            }
        ],
        tier=ModelTier.REASONING,
    )
    parsed = json.loads(reason_resp.content)
    assert reason_resp.cost_usd == 0.0
    assert parsed["decision"] == "conclude"
    assert parsed["root_cause_service"] == "checkoutservice"
    assert parsed["fault_category"] == "cpu"
    assert parsed["proposed_action"]["action_type"] == "scale_replicas"

    emb = gateway.embed(["checkoutservice cpu saturation"])
    assert emb.cost_usd == 0.0
    assert len(emb.vectors) == 1
    assert len(emb.vectors[0]) == 384


@pytest.mark.unit
def test_readyz_benchmarks_cors_and_async_investigation(tmp_path: Path) -> None:
    bench_file = tmp_path / "phase6_full48_blind.json"
    bench_file.write_text(
        json.dumps(
            {
                "runner": "live",
                "scorecards": [{"mode": "tiered_autonomy", "net_operational_value": 0.471}],
            }
        ),
        encoding="utf-8",
    )

    toolkit = DiagnosticToolkit(repository=_FakeRepo(), retriever=_FakeKB())
    gateway = _make_stub_gateway(latency_ms=0)
    orchestrator = RCAAgentOrchestrator(toolkit=toolkit, gateway=gateway, tool_profile="unified_6")
    repo = InMemoryAgentRepository()

    healthy = True
    app = create_app(
        repository=repo,
        orchestrator=orchestrator,
        readiness_check=lambda: healthy,
        benchmarks_dir=tmp_path,
        gateway_mode="deterministic_stub",
    )
    client = TestClient(app)

    health = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert health.status_code == 200
    assert health.json()["gateway_mode"] == "deterministic_stub"
    assert health.headers.get("access-control-allow-origin") == "*"

    assert client.get("/readyz").status_code == 200
    healthy = False
    assert client.get("/readyz").status_code == 503
    healthy = True

    bench = client.get("/benchmarks")
    assert bench.status_code == 200
    cards = bench.json()["benchmarks"]["phase6_full48_blind"]["scorecards"]
    assert cards[0]["net_operational_value"] == pytest.approx(0.471)

    async_resp = client.post(
        "/incidents/inc-async-1/investigate/async",
        json={
            "case_id": "re2ob_checkoutservice_cpu_1",
            "system": "ob",
            "affected_services": ["frontend", "checkoutservice"],
            "trigger_signals": ["cpu_spike"],
        },
    )
    assert async_resp.status_code == 202
    assert async_resp.json()["stream_url"] == "/incidents/inc-async-1/stream"

    # Wait briefly for daemon investigation thread to persist its report.
    deadline = time.time() + 5.0
    report = None
    while time.time() < deadline:
        detail = client.get("/incidents/inc-async-1")
        if detail.status_code == 200 and detail.json().get("report") is not None:
            report = detail.json()["report"]
            break
        time.sleep(0.05)
    assert report is not None
    assert report["telemetry_usage"]["cost_usd"] == 0.0
