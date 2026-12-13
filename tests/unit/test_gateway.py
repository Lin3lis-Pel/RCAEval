"""Seam tests for OpenRouter gateway tier routing, PII redaction, retries, and budget caps."""

from __future__ import annotations

import json

import httpx
import pytest

from packages.gateway.client import (
    GATEWAY_COST_USD_TOTAL,
    GATEWAY_REQUESTS_TOTAL,
    BudgetExceededError,
    GatewayConfig,
    ModelTier,
    OpenRouterGateway,
)


def _make_config(max_cost_usd: float = 0.25) -> GatewayConfig:
    return GatewayConfig(
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        model_fast="xiaomi/mimo-v2.6-flash",
        model_reasoning="deepseek/deepseek-v4.1-flash-1017",
        model_judge="meta/muse-ember",
        max_cost_usd=max_cost_usd,
    )


@pytest.mark.unit
def test_gateway_routes_by_tier_redacts_pii_and_tracks_cost() -> None:
    seen_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "total_tokens": 150,
                    "cost": 0.0004,
                },
            },
        )

    gateway = OpenRouterGateway(
        _make_config(),
        transport=httpx.MockTransport(handler),
        backoff_seconds=0.0,
    )

    resp = gateway.chat(
        tier=ModelTier.JUDGE,
        messages=[
            {
                "role": "user",
                "content": "Contact admin@example.com from 10.0.4.12 using key sk-or-v1-secret1234567890",
            }
        ],
    )

    assert resp.model == "meta/muse-ember"
    assert resp.content == '{"ok": true}'
    assert resp.total_tokens == 150
    assert resp.cost_usd == pytest.approx(0.0004)
    assert gateway.total_cost_usd == pytest.approx(0.0004)

    sent_content = str(seen_bodies[0]["messages"][0]["content"])  # type: ignore[index]
    assert "admin@example.com" not in sent_content
    assert "10.0.4.12" not in sent_content
    assert "sk-or-v1-secret" not in sent_content


@pytest.mark.unit
def test_gateway_enforces_hard_cost_budget_cap() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek/deepseek-v4.1-flash-1017",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"total_tokens": 100, "cost": 0.06},
            },
        )

    gateway = OpenRouterGateway(
        _make_config(max_cost_usd=0.05),
        transport=httpx.MockTransport(handler),
        backoff_seconds=0.0,
    )

    gateway.chat(tier=ModelTier.REASONING, messages=[{"role": "user", "content": "first"}])
    with pytest.raises(BudgetExceededError):
        gateway.chat(tier=ModelTier.REASONING, messages=[{"role": "user", "content": "second"}])


@pytest.mark.unit
def test_gateway_falls_back_to_secondary_model_on_429() -> None:
    tried_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = str(body["model"])
        tried_models.append(model)
        if model == "deepseek/deepseek-v4.1-flash-1017":
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            json={
                "model": model,
                "choices": [{"message": {"content": "fallback ok"}}],
                "usage": {"total_tokens": 50, "cost": 0.0001},
            },
        )

    gateway = OpenRouterGateway(
        _make_config(),
        max_retries=0,
        backoff_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    resp = gateway.chat(
        tier=ModelTier.REASONING,
        messages=[{"role": "user", "content": "diagnose"}],
    )

    assert tried_models == ["deepseek/deepseek-v4.1-flash-1017", "xiaomi/mimo-v2.6-flash"]
    assert resp.model == "xiaomi/mimo-v2.6-flash"
    assert resp.content == "fallback ok"


@pytest.mark.unit
def test_gateway_caps_reasoning_tokens_and_falls_back_on_empty_completion() -> None:
    captured: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        model = str(body["model"])
        if model == "deepseek/deepseek-v4.1-flash-1017":
            return httpx.Response(
                200,
                json={
                    "model": model,
                    "choices": [{"message": {"content": ""}}],
                    "usage": {"total_tokens": 4096, "completion_tokens": 4096, "cost": 0.001},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": model,
                "choices": [{"message": {"content": '{"recovered": true}'}}],
                "usage": {"total_tokens": 200, "completion_tokens": 60, "cost": 0.0002},
            },
        )

    gateway = OpenRouterGateway(
        _make_config(),
        max_retries=0,
        backoff_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    resp = gateway.chat(
        tier=ModelTier.REASONING,
        messages=[{"role": "user", "content": "diagnose"}],
        max_tokens=4096,
        reasoning_max_tokens=1536,
    )

    assert captured[0]["reasoning"] == {"max_tokens": 1536}
    assert resp.model == "xiaomi/mimo-v2.6-flash"
    assert resp.content == '{"recovered": true}'
    assert gateway.total_cost_usd == pytest.approx(0.0012)


@pytest.mark.unit
def test_gateway_embed_redacts_pii_shares_budget_and_handles_400_dimensions_fallback() -> None:
    captured_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/embeddings")
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if "dimensions" in body:
            return httpx.Response(400, json={"error": {"message": "invalid dimensions"}})
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "data": [{"index": 0, "embedding": [3.0] * 1024}],
                "usage": {"total_tokens": 42, "cost": 0.03},
            },
        )

    gateway = OpenRouterGateway(
        _make_config(max_cost_usd=0.025),
        max_retries=0,
        backoff_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    before_reqs = GATEWAY_REQUESTS_TOTAL.labels(
        endpoint="embeddings",
        tier="embedding",
        model="qwen/qwen3-embedding-8b",
        status="ok",
    )._value.get()
    before_cost = GATEWAY_COST_USD_TOTAL.labels(
        endpoint="embeddings", tier="embedding"
    )._value.get()

    emb = gateway.embed(
        ["ERROR user@example.com from 10.0.0.5\x00key sk-or-v1-abc123456"],
        model="qwen/qwen3-embedding-8b",
        dimensions=384,
        request_delay_seconds=0.0,
    )

    assert len(captured_payloads) == 2
    sent_text = str(captured_payloads[1]["input"][0])  # type: ignore[index]
    assert "user@example.com" not in sent_text
    assert "10.0.0.5" not in sent_text
    assert "sk-or-v1-abc123456" not in sent_text
    assert "\x00" not in sent_text
    assert len(emb.vectors) == 1
    assert len(emb.vectors[0]) == 384
    assert sum(x * x for x in emb.vectors[0]) == pytest.approx(1.0)
    assert gateway.total_cost_usd == pytest.approx(0.03)
    assert (
        GATEWAY_REQUESTS_TOTAL.labels(
            endpoint="embeddings",
            tier="embedding",
            model="qwen/qwen3-embedding-8b",
            status="ok",
        )._value.get()
        == before_reqs + 1
    )
    assert GATEWAY_COST_USD_TOTAL.labels(
        endpoint="embeddings", tier="embedding"
    )._value.get() == pytest.approx(before_cost + 0.03)

    # Subsequent chat OR embed call must be blocked by the shared USD cap.
    with pytest.raises(BudgetExceededError):
        gateway.embed(["second batch"], request_delay_seconds=0.0)


@pytest.mark.unit
def test_escalation_tier_routes_to_escalation_model_with_reasoning_fallback() -> None:
    gateway = OpenRouterGateway(_make_config(), max_retries=0, backoff_seconds=0.0)
    chain = gateway._fallback_chain(ModelTier.ESCALATION)
    assert chain[0] == "google/gemini-3.8-flash"
    assert chain[1] == "deepseek/deepseek-v4.1-flash-1017"
    assert chain[2] == "xiaomi/mimo-v2.6-flash"
