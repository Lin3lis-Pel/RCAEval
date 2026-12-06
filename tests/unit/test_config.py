"""Seam tests for 12-factor Settings validation and DSN construction."""

import pytest
from pydantic import ValidationError

from packages.common.config import Settings


@pytest.mark.unit
def test_settings_builds_postgres_dsn_from_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("POSTGRES_DB", "rca_prod")
    monkeypatch.setenv("POSTGRES_USER", "svc_rca")
    monkeypatch.setenv("POSTGRES_PASSWORD", "s3cr3t")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.postgres_dsn == "postgresql://svc_rca:s3cr3t@db.internal:5433/rca_prod"


@pytest.mark.unit
def test_settings_rejects_non_positive_cost_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_COST_USD", "0")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]
