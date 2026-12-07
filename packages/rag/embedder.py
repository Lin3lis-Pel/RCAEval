"""Pluggable text embedders with OpenRouter (`qwen/qwen3-embedding-8b`) as primary backend."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import httpx

DEFAULT_EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"
DEFAULT_EMBEDDING_DIMENSIONS = 384
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_PLACEHOLDER_PREFIXES = ("replace_with_", "paste_your_")


class Embedder(Protocol):
    """Minimal embedding seam enabling apples-to-apples swaps across API and local models."""

    @property
    def dimensions(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


def _fit_dimensions(vector: Sequence[float], target_dims: int) -> list[float]:
    """Ensure every embedding vector matches the PostgreSQL `vector(D)` column width.

    Some OpenRouter embedding routes ignore the optional `dimensions` hint and return the
    model's native width. For Matryoshka-trained models (Qwen3 Embedding, text-embedding-3),
    truncating the leading `target_dims` entries and re-normalizing preserves cosine geometry.
    """
    if len(vector) < target_dims:
        raise ValueError(
            f"Embedding vector length {len(vector)} is smaller than configured dimensions {target_dims}"
        )
    if len(vector) == target_dims:
        return [float(x) for x in vector]

    truncated = [float(x) for x in vector[:target_dims]]
    norm = math.sqrt(sum(x * x for x in truncated))
    if norm == 0.0:
        return truncated
    return [x / norm for x in truncated]


class OpenRouterEmbedder:
    """OpenAI-compatible `/embeddings` client targeting OpenRouter models (default: Qwen3)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        batch_size: int = 64,
        timeout_seconds: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key or cleaned_key.startswith(_PLACEHOLDER_PREFIXES):
            raise ValueError(
                "OPENROUTER_API_KEY must be set to a valid key in .env before embedding"
            )
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        self._api_key = cleaned_key
        self._model = model
        self._dimensions = dimensions
        self._base_url = base_url.rstrip("/")
        self._batch_size = batch_size
        self._timeout = timeout_seconds
        self._transport = transport

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model(self) -> str:
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts in batches while preserving exact input ordering."""
        if not texts:
            return []

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        all_vectors: list[list[float]] = []

        with httpx.Client(
            base_url=self._base_url,
            headers=headers,
            timeout=self._timeout,
            transport=self._transport,
        ) as client:
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                response = client.post(
                    "/embeddings",
                    json={
                        "model": self._model,
                        "input": batch,
                        "dimensions": self._dimensions,
                    },
                )
                response.raise_for_status()
                payload = response.json()
                items = sorted(payload["data"], key=lambda item: int(item["index"]))
                if len(items) != len(batch):
                    raise RuntimeError(
                        f"Expected {len(batch)} embeddings from OpenRouter, received {len(items)}"
                    )
                for item in items:
                    all_vectors.append(_fit_dimensions(item["embedding"], self._dimensions))

        return all_vectors
