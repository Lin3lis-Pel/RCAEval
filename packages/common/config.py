"""Twelve-factor application settings validated via Pydantic."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings shared across pipeline, streaming, MCP, and API services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["local", "ci", "staging", "prod"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Dataset configuration
    rca_profile: Literal["dev", "full"] = "dev"
    data_dir: Path = Path("data")

    # Unified PostgreSQL store (relational state, telemetry windows, pgvector, tsvector)
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "aegis_rca"
    postgres_user: str = "aegis"
    postgres_password: SecretStr = SecretStr("aegis_local_dev_password")

    # Apache Kafka (KRaft)
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_client_id: str = "aegis-rca-local"

    # OpenRouter Multi-Model Gateway
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    model_fast: str = "xiaomi/mimo-v2.6-flash"
    model_reasoning: str = "deepseek/deepseek-v4.1-flash-1017"
    model_escalation: str = "google/gemini-3.8-flash"
    # Opt-in ambiguity escalation trades higher auto-fix throughput and Top-1 accuracy for higher
    # spend and slightly higher harmful-action risk on trace-blind incidents; keep off by default.
    enable_model_escalation: bool = False
    model_judge: str = "meta/muse-ember"
    embedding_model: str = "qwen/qwen3-embedding-8b"
    embedding_dimensions: int = Field(default=384, ge=64, le=4096)
    # Hard per-run budget cap prevents runaway agent loops from accumulating unexpected API spend.
    max_cost_usd: float = Field(default=0.25, gt=0.0, le=100.0)
    # Deterministic stub mode supports high-RPS Kubernetes/HPA load testing at $0 LLM spend.
    gateway_mode: Literal["live", "deterministic_stub"] = "live"
    stub_latency_ms: int = Field(default=150, ge=0, le=30000)
    cors_allow_origins: str = "*"

    # OpenTelemetry export endpoint (Arize Phoenix locally, Cloud Trace in GCP)
    otel_service_name: str = "aegis-rca"
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def postgres_dsn(self) -> str:
        """Build psycopg3-compatible PostgreSQL connection string."""
        password = self.postgres_password.get_secret_value()
        return (
            f"postgresql://{self.postgres_user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide cached settings instance."""
    return Settings()
