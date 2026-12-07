"""Seam tests for OpenRouter Qwen3 embedding client batching, ordering, and error handling."""

from __future__ import annotations

import json

import httpx
import pytest

from packages.rag.embedder import OpenRouterEmbedder


@pytest.mark.unit
def test_openrouter_embedder_batches_requests_and_preserves_index_order() -> None:
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/embeddings")
        assert request.headers["Authorization"] == "Bearer sk-test-key"
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        inputs = body["input"]
        # Return items out of order to verify index-based alignment.
        data = [
            {"index": i, "embedding": [float(i + 1)] * 384} for i in reversed(range(len(inputs)))
        ]
        return httpx.Response(200, json={"data": data})

    embedder = OpenRouterEmbedder(
        api_key="sk-test-key",
        model="qwen/qwen3-embedding-8b",
        dimensions=384,
        batch_size=2,
        request_delay_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    vectors = embedder.embed_texts(["doc a", "doc b", "doc c"])

    assert len(seen_payloads) == 2
    assert seen_payloads[0]["model"] == "qwen/qwen3-embedding-8b"
    assert seen_payloads[0]["dimensions"] == 384
    assert len(vectors) == 3
    assert vectors[0][0] == 1.0
    assert vectors[1][0] == 2.0
    assert vectors[2][0] == 1.0
    assert all(len(v) == 384 for v in vectors)


@pytest.mark.unit
def test_openrouter_embedder_rejects_missing_or_placeholder_api_key() -> None:
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterEmbedder(api_key="", model="qwen/qwen3-embedding-8b", dimensions=384)

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterEmbedder(
            api_key="paste_your_openrouter_api_key_here",
            model="qwen/qwen3-embedding-8b",
            dimensions=384,
        )


@pytest.mark.unit
def test_openrouter_embedder_retries_on_429_rate_limit() -> None:
    attempts = 0

    def flaky_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5] * 384}]})

    embedder = OpenRouterEmbedder(
        api_key="sk-test-key",
        model="qwen/qwen3-embedding-8b",
        dimensions=384,
        max_retries=3,
        backoff_seconds=0.0,
        transport=httpx.MockTransport(flaky_handler),
    )

    vectors = embedder.embed_texts(["retry test"])

    assert attempts == 3
    assert len(vectors) == 1
    assert len(vectors[0]) == 384


@pytest.mark.unit
def test_openrouter_embedder_sanitizes_control_characters_and_empty_inputs() -> None:
    captured: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.extend(body["input"])
        data = [{"index": i, "embedding": [0.1] * 384} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": data})

    embedder = OpenRouterEmbedder(
        api_key="sk-test-key",
        dimensions=384,
        request_delay_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    embedder.embed_texts(["ok\x00with\x1bctrl", "   "])

    assert captured == ["ok with ctrl", "empty"]


@pytest.mark.unit
def test_openrouter_embedder_retries_without_dimensions_on_400_and_truncates_locally() -> None:
    payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        payloads.append(body)
        if "dimensions" in body:
            return httpx.Response(400, json={"error": {"message": "invalid parameter"}})
        # Return native 1024-dim vector; client must Matryoshka-truncate and L2-normalize to 384d.
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [2.0] * 1024}]})

    embedder = OpenRouterEmbedder(
        api_key="sk-test-key",
        dimensions=384,
        request_delay_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    vectors = embedder.embed_texts(["fallback dims test"])

    assert len(payloads) == 2
    assert "dimensions" in payloads[0]
    assert "dimensions" not in payloads[1]
    assert len(vectors) == 1
    assert len(vectors[0]) == 384
    norm_sq = sum(x * x for x in vectors[0])
    assert norm_sq == pytest.approx(1.0)
