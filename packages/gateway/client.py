"""OpenRouter multi-model gateway enforcing tier routing, fallbacks, PII redaction, and budgets."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import httpx

from packages.common.config import Settings

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_PLACEHOLDER_PREFIXES = ("replace_with_", "paste_your_")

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
    JUDGE = "judge"


@dataclass(frozen=True)
class GatewayConfig:
    """Configuration for OpenRouter model tiers and spend caps."""

    api_key: str
    base_url: str
    model_fast: str
    model_reasoning: str
    model_judge: str
    max_cost_usd: float = 0.25

    @classmethod
    def from_settings(cls, settings: Settings) -> GatewayConfig:
        return cls(
            api_key=settings.openrouter_api_key.get_secret_value(),
            base_url=settings.openrouter_base_url,
            model_fast=settings.model_fast,
            model_reasoning=settings.model_reasoning,
            model_judge=settings.model_judge,
            max_cost_usd=settings.max_cost_usd,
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


def redact_sensitive_text(text: str) -> str:
    """Scrub API keys, bearer tokens, email addresses, and raw IPv4s before outbound API calls."""
    scrubbed = text
    for pattern, replacement in _PII_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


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
        if not cleaned_key or cleaned_key.startswith(_PLACEHOLDER_PREFIXES):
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
        else:
            candidates = [
                self._config.model_judge,
                self._config.model_reasoning,
                self._config.model_fast,
            ]
        # Preserve order while deduplicating identical model slugs.
        return list(dict.fromkeys(candidates))

    def chat(
        self,
        *,
        tier: ModelTier,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = "low",
    ) -> ChatResponse:
        """Send a redacted chat completion through the tier's fallback chain under budget caps."""
        if self._total_cost_usd >= self._config.max_cost_usd:
            raise BudgetExceededError(
                f"Gateway spend (${self._total_cost_usd:.4f}) reached cap "
                f"(${self._config.max_cost_usd:.4f})"
            )

        redacted_messages = [
            {"role": m["role"], "content": redact_sensitive_text(m["content"])} for m in messages
        ]
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        with httpx.Client(
            base_url=self._base_url,
            headers=headers,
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
                if reasoning_effort is not None:
                    payload["reasoning"] = {"effort": reasoning_effort}
                if response_format is not None:
                    payload["response_format"] = response_format

                try:
                    start = time.perf_counter()
                    response = self._post_with_retry(client, payload)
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

                    self._total_tokens += total_tokens
                    self._total_cost_usd += cost_usd

                    return ChatResponse(
                        model=str(data.get("model") or model),
                        tier=tier,
                        content=content,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        cost_usd=cost_usd,
                        latency_ms=latency_ms,
                    )
                except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                    last_error = exc
                    continue

        raise RuntimeError(
            f"All models in tier '{tier.value}' failed. Last error: {last_error}"
        ) from last_error

    def _post_with_retry(self, client: httpx.Client, payload: dict[str, Any]) -> httpx.Response:
        for attempt in range(self._max_retries + 1):
            response = client.post("/chat/completions", json=payload)
            if response.status_code not in _RETRYABLE_STATUS_CODES or attempt == self._max_retries:
                if response.is_error:
                    raise httpx.HTTPStatusError(
                        f"OpenRouter chat failed ({response.status_code}): {response.text[:250]}",
                        request=response.request,
                        response=response,
                    )
                return response

            retry_after = response.headers.get("Retry-After")
            delay = (
                float(retry_after)
                if retry_after and retry_after.replace(".", "", 1).isdigit()
                else self._backoff_seconds * (2**attempt)
            )
            if delay > 0:
                time.sleep(delay)

        raise RuntimeError("Unreachable retry termination")
