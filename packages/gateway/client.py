"""OpenRouter multi-model gateway enforcing tier routing, fallbacks, PII redaction, and budgets."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import httpx
from prometheus_client import Counter

from packages.common.config import Settings

GATEWAY_REQUESTS_TOTAL = Counter(
    "aegis_gateway_requests_total",
    "Total OpenRouter gateway requests by endpoint, tier, model, and status.",
    ["endpoint", "tier", "model", "status"],
)
GATEWAY_COST_USD_TOTAL = Counter(
    "aegis_gateway_cost_usd_total",
    "Cumulative USD spend recorded by the OpenRouter gateway.",
    ["endpoint", "tier"],
)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_PLACEHOLDER_PREFIXES = ("replace_with_", "paste_your_")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def is_configured_api_key(api_key: str) -> bool:
    """Return True when `api_key` is non-empty and not an example `.env` placeholder."""
    cleaned = api_key.strip()
    return bool(cleaned) and not cleaned.startswith(_PLACEHOLDER_PREFIXES)


_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{12,}\b"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
)


class BudgetExceededError(RuntimeError):
    """Raised when cumulative gateway spend reaches or exceeds `max_cost_usd`."""


class ModelTier(StrEnum):
    """Logical routing tiers decoupled from concrete OpenRouter model slugs."""

    FAST = "fast"
    REASONING = "reasoning"
    ESCALATION = "escalation"
    JUDGE = "judge"


@dataclass(frozen=True)
class GatewayConfig:
    """Configuration for OpenRouter model tiers, embeddings, and spend caps."""

    api_key: str
    base_url: str
    model_fast: str
    model_reasoning: str
    model_judge: str
    model_escalation: str = "google/gemini-3.8-flash"
    max_cost_usd: float = 0.25
    embedding_model: str = "qwen/qwen3-embedding-8b"
    embedding_dimensions: int = 384

    @classmethod
    def from_settings(cls, settings: Settings) -> GatewayConfig:
        return cls(
            api_key=settings.openrouter_api_key.get_secret_value(),
            base_url=settings.openrouter_base_url,
            model_fast=settings.model_fast,
            model_reasoning=settings.model_reasoning,
            model_escalation=settings.model_escalation,
            model_judge=settings.model_judge,
            max_cost_usd=settings.max_cost_usd,
            embedding_model=settings.embedding_model,
            embedding_dimensions=settings.embedding_dimensions,
        )


@dataclass(frozen=True)
class ChatResponse:
    """Normalized LLM response with model provenance, latency, tokens, and USD cost."""

    model: str
    tier: ModelTier
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    latency_ms: float


@dataclass(frozen=True)
class EmbeddingResponse:
    """Normalized embedding response with fitted vectors, token count, cost, and latency."""

    model: str
    vectors: list[list[float]]
    total_tokens: int
    cost_usd: float
    latency_ms: float


def redact_sensitive_text(text: str) -> str:
    """Scrub API keys, bearer tokens, email addresses, and raw IPv4s before outbound API calls."""
    scrubbed = text
    for pattern, replacement in _PII_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def sanitize_embedding_text(text: str) -> str:
    """Redact PII, strip ASCII control characters, and guarantee non-empty embedding input."""
    redacted = redact_sensitive_text(text)
    cleaned = _CONTROL_CHARS_RE.sub(" ", redacted).strip()
    return cleaned if cleaned else "empty"


def fit_embedding_dimensions(vector: Sequence[float], target_dims: int) -> list[float]:
    """Ensure every embedding vector matches PostgreSQL `vector(D)` width.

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


class OpenRouterGateway:
    """Unified OpenRouter client governing all LLM chat traffic."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        backoff_seconds: float = 1.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned_key = config.api_key.strip()
        if not is_configured_api_key(cleaned_key):
            raise ValueError("OPENROUTER_API_KEY must be set to a valid key in .env")
        if config.max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be positive")

        self._config = config
        self._api_key = cleaned_key
        self._base_url = config.base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._transport = transport
        self._total_cost_usd = 0.0
        self._total_tokens = 0

    @property
    def total_cost_usd(self) -> float:
        return self._total_cost_usd

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def _fallback_chain(self, tier: ModelTier) -> list[str]:
        if tier == ModelTier.FAST:
            candidates = [self._config.model_fast, self._config.model_reasoning]
        elif tier == ModelTier.REASONING:
            candidates = [self._config.model_reasoning, self._config.model_fast]
        elif tier == ModelTier.ESCALATION:
            candidates = [
                self._config.model_escalation,
                self._config.model_reasoning,
                self._config.model_fast,
            ]
        else:
            candidates = [
                self._config.model_judge,
                self._config.model_reasoning,
                self._config.model_fast,
            ]
        # Preserve order while deduplicating identical model slugs.
        return list(dict.fromkeys(candidates))

    def _assert_budget(self) -> None:
        if self._total_cost_usd >= self._config.max_cost_usd:
            raise BudgetExceededError(
                f"Gateway spend (${self._total_cost_usd:.4f}) reached cap "
                f"(${self._config.max_cost_usd:.4f})"
            )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def chat(
        self,
        *,
        tier: ModelTier,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = "low",
        reasoning_max_tokens: int | None = None,
    ) -> ChatResponse:
        """Send a redacted chat completion through the tier's fallback chain under budget caps."""
        self._assert_budget()

        redacted_messages = [
            {"role": m["role"], "content": redact_sensitive_text(m["content"])} for m in messages
        ]

        last_error: Exception | None = None
        with httpx.Client(
            base_url=self._base_url,
            headers=self._headers(),
            timeout=self._timeout,
            transport=self._transport,
        ) as client:
            for model in self._fallback_chain(tier):
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": redacted_messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                # Explicit reasoning_max_tokens caps hidden chain-of-thought so reasoning models
                # cannot exhaust max_tokens and return an empty JSON completion.
                if reasoning_max_tokens is not None:
                    payload["reasoning"] = {"max_tokens": reasoning_max_tokens}
                elif reasoning_effort is not None:
                    payload["reasoning"] = {"effort": reasoning_effort}
                if response_format is not None:
                    payload["response_format"] = response_format

                try:
                    start = time.perf_counter()
                    response = self._post_with_retry(client, "/chat/completions", payload)
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    data = response.json()
                    content = str(data["choices"][0]["message"]["content"] or "")
                    usage = data.get("usage") or {}
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    completion_tokens = int(usage.get("completion_tokens") or 0)
                    total_tokens = int(
                        usage.get("total_tokens") or (prompt_tokens + completion_tokens)
                    )
                    cost_usd = float(usage.get("cost") or 0.0)
                    resolved_model = str(data.get("model") or model)

                    self._total_tokens += total_tokens
                    self._total_cost_usd += cost_usd
                    if cost_usd > 0:
                        GATEWAY_COST_USD_TOTAL.labels(endpoint="chat", tier=tier.value).inc(
                            cost_usd
                        )

                    if not content.strip():
                        raise ValueError(
                            f"Model '{resolved_model}' returned empty content "
                            f"(completion_tokens={completion_tokens})"
                        )

                    GATEWAY_REQUESTS_TOTAL.labels(
                        endpoint="chat", tier=tier.value, model=resolved_model, status="ok"
                    ).inc()

                    return ChatResponse(
                        model=resolved_model,
                        tier=tier,
                        content=content,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        cost_usd=cost_usd,
                        latency_ms=latency_ms,
                    )
                except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                    GATEWAY_REQUESTS_TOTAL.labels(
                        endpoint="chat", tier=tier.value, model=model, status="error"
                    ).inc()
                    last_error = exc
                    continue

        raise RuntimeError(
            f"All models in tier '{tier.value}' failed. Last error: {last_error}"
        ) from last_error

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int = 25,
        request_delay_seconds: float = 0.3,
    ) -> EmbeddingResponse:
        """Embed texts through OpenRouter with PII redaction, budget tracking, and 400 fallback."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        resolved_model = model or self._config.embedding_model
        target_dims = dimensions if dimensions is not None else self._config.embedding_dimensions
        if not texts:
            return EmbeddingResponse(
                model=resolved_model,
                vectors=[],
                total_tokens=0,
                cost_usd=0.0,
                latency_ms=0.0,
            )

        self._assert_budget()

        all_vectors: list[list[float]] = []
        total_tokens = 0
        total_cost = 0.0
        start = time.perf_counter()

        with httpx.Client(
            base_url=self._base_url,
            headers=self._headers(),
            timeout=self._timeout,
            transport=self._transport,
        ) as client:
            for offset in range(0, len(texts), batch_size):
                if offset > 0:
                    self._assert_budget()
                    if request_delay_seconds > 0:
                        time.sleep(request_delay_seconds)

                batch = [sanitize_embedding_text(t) for t in texts[offset : offset + batch_size]]
                try:
                    response = self._post_embeddings_batch(
                        client, batch=batch, model=resolved_model, dimensions=target_dims
                    )
                    payload = response.json()
                    items = sorted(payload["data"], key=lambda item: int(item["index"]))
                    if len(items) != len(batch):
                        raise RuntimeError(
                            f"Expected {len(batch)} embeddings from OpenRouter, received {len(items)}"
                        )
                    for item in items:
                        all_vectors.append(fit_embedding_dimensions(item["embedding"], target_dims))

                    usage = payload.get("usage") or {}
                    batch_tokens = int(usage.get("total_tokens") or 0)
                    batch_cost = float(usage.get("cost") or 0.0)
                    total_tokens += batch_tokens
                    total_cost += batch_cost
                    self._total_tokens += batch_tokens
                    self._total_cost_usd += batch_cost
                    GATEWAY_REQUESTS_TOTAL.labels(
                        endpoint="embeddings",
                        tier="embedding",
                        model=resolved_model,
                        status="ok",
                    ).inc()
                    if batch_cost > 0:
                        GATEWAY_COST_USD_TOTAL.labels(endpoint="embeddings", tier="embedding").inc(
                            batch_cost
                        )
                except Exception:
                    GATEWAY_REQUESTS_TOTAL.labels(
                        endpoint="embeddings",
                        tier="embedding",
                        model=resolved_model,
                        status="error",
                    ).inc()
                    raise

        latency_ms = (time.perf_counter() - start) * 1000.0
        return EmbeddingResponse(
            model=resolved_model,
            vectors=all_vectors,
            total_tokens=total_tokens,
            cost_usd=total_cost,
            latency_ms=latency_ms,
        )

    def _post_embeddings_batch(
        self,
        client: httpx.Client,
        *,
        batch: list[str],
        model: str,
        dimensions: int,
    ) -> httpx.Response:
        """Send an embeddings batch, retrying once without `dimensions` if a route returns 400.

        Some OpenRouter upstream providers for Qwen3 Embedding reject the optional `dimensions`
        hint with HTTP 400; retrying without `dimensions` and applying local Matryoshka
        truncation + L2 normalization keeps behavior consistent even when `max_retries=0`.
        """
        payload_with_dims: dict[str, Any] = {
            "model": model,
            "input": batch,
            "dimensions": dimensions,
        }
        try:
            return self._post_with_retry(client, "/embeddings", payload_with_dims)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 400:
                raise
            return self._post_with_retry(client, "/embeddings", {"model": model, "input": batch})

    def _post_with_retry(
        self, client: httpx.Client, path: str, payload: dict[str, Any]
    ) -> httpx.Response:
        for attempt in range(self._max_retries + 1):
            response = client.post(path, json=payload)
            if response.status_code not in _RETRYABLE_STATUS_CODES or attempt == self._max_retries:
                if response.is_error:
                    raise httpx.HTTPStatusError(
                        f"OpenRouter {path} failed ({response.status_code}): {response.text[:250]}",
                        request=response.request,
                        response=response,
                    )
                return response

            self._sleep_for_retry(response, attempt)

        raise RuntimeError("Unreachable retry termination")

    def _sleep_for_retry(self, response: httpx.Response, attempt: int) -> None:
        retry_after = response.headers.get("Retry-After")
        header_delay: float | None = (
            float(retry_after)
            if retry_after and retry_after.replace(".", "", 1).isdigit()
            else None
        )
        body_delay: float | None = None
        if header_delay is None and response.status_code == 429:
            try:
                body = response.json()
                meta = body.get("error", {}).get("metadata", {})
                raw_sec = meta.get("retry_after_seconds")
                if isinstance(raw_sec, (int, float)) and raw_sec > 0:
                    body_delay = float(raw_sec) + 0.5
            except Exception:
                body_delay = None

        exp_delay = min(30.0, self._backoff_seconds * (2**attempt))
        delay = max(filter(None, (header_delay, body_delay, exp_delay)), default=exp_delay)
        if delay > 0:
            time.sleep(delay)
