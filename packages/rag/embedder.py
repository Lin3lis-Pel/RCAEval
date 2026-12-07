"""Pluggable text embedders backed by the unified OpenRouter gateway."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import httpx

from packages.gateway.client import (
    GatewayConfig,
    OpenRouterGateway,
    fit_embedding_dimensions,
    sanitize_embedding_text,
)

DEFAULT_EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"
DEFAULT_EMBEDDING_DIMENSIONS = 384
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Re-exported for callers/tests inspecting sanitization or Matryoshka helpers directly.
_sanitize_text = sanitize_embedding_text
_fit_dimensions = fit_embedding_dimensions


class Embedder(Protocol):
    """Minimal embedding seam enabling apples-to-apples swaps across API and local models."""

    @property
    def dimensions(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


class OpenRouterEmbedder:
    """Thin `Embedder` adapter delegating all `/embeddings` traffic to `OpenRouterGateway`."""

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        batch_size: int = 25,
        timeout_seconds: float = 60.0,
        max_retries: int = 5,
        backoff_seconds: float = 2.0,
        request_delay_seconds: float = 0.3,
        max_cost_usd: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        gateway: OpenRouterGateway | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._request_delay_seconds = request_delay_seconds

        if gateway is not None:
            self._gateway = gateway
        else:
            config = GatewayConfig(
                api_key=api_key,
                base_url=base_url,
                model_fast=model,
                model_reasoning=model,
                model_judge=model,
                max_cost_usd=max_cost_usd,
                embedding_model=model,
                embedding_dimensions=dimensions,
            )
            self._gateway = OpenRouterGateway(
                config,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                backoff_seconds=backoff_seconds,
                transport=transport,
            )

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model(self) -> str:
        return self._model

    @property
    def gateway(self) -> OpenRouterGateway:
        return self._gateway

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts via `OpenRouterGateway`, enforcing PII redaction, retries, and budget caps."""
        response = self._gateway.embed(
            texts,
            model=self._model,
            dimensions=self._dimensions,
            batch_size=self._batch_size,
            request_delay_seconds=self._request_delay_seconds,
        )
        return response.vectors
