"""OpenRouter multi-model gateway, routing policies, and cost guardrails."""

from packages.gateway.client import (
    GATEWAY_COST_USD_TOTAL,
    GATEWAY_REQUESTS_TOTAL,
    BudgetExceededError,
    ChatResponse,
    EmbeddingResponse,
    GatewayConfig,
    ModelTier,
    OpenRouterGateway,
    fit_embedding_dimensions,
    is_configured_api_key,
    redact_sensitive_text,
    sanitize_embedding_text,
)

__all__ = [
    "GATEWAY_COST_USD_TOTAL",
    "GATEWAY_REQUESTS_TOTAL",
    "BudgetExceededError",
    "ChatResponse",
    "EmbeddingResponse",
    "GatewayConfig",
    "ModelTier",
    "OpenRouterGateway",
    "fit_embedding_dimensions",
    "is_configured_api_key",
    "redact_sensitive_text",
    "sanitize_embedding_text",
]
