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
