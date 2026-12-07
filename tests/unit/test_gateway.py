"""Seam tests for OpenRouter gateway tier routing, PII redaction, retries, and budget caps."""

from __future__ import annotations

import json

import httpx
import pytest

from packages.gateway.client import BudgetExceededError, GatewayConfig, ModelTier, OpenRouterGateway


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
