"""Seam tests for ordered, idempotent SQL schema migrations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from services.pipeline.migrations import apply_migrations, discover_migrations


class _FakeCursor:
    def __init__(self, applied: set[str], executed: list[str]) -> None:
        self._applied = applied
        self._executed = executed
        self._last_rows: list[tuple[str]] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        normalized = sql.strip()
        if normalized.startswith("SELECT version FROM schema_migrations"):
            self._last_rows = [(v,) for v in sorted(self._applied)]
        elif normalized.startswith("INSERT INTO schema_migrations"):
            assert params is not None
            self._applied.add(str(params[0]))
        elif normalized.startswith("CREATE TABLE IF NOT EXISTS schema_migrations"):
            return
        else:
            self._executed.append(normalized)

    def fetchall(self) -> list[tuple[str]]:
        return self._last_rows


class _FakeConnection:
    def __init__(self, applied: set[str], executed: list[str]) -> None:
        self._applied = applied
        self._executed = executed

    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._applied, self._executed)

    def transaction(self) -> _FakeConnection:
        return self


@pytest.mark.unit
def test_discover_migrations_returns_sorted_sql_files_only(tmp_path: Path) -> None:
    (tmp_path / "002_indexes.sql").write_text("SELECT 2;", encoding="utf-8")
    (tmp_path / "001_init.sql").write_text("SELECT 1;", encoding="utf-8")
    (tmp_path / "README.md").write_text("ignore", encoding="utf-8")

    found = discover_migrations(tmp_path)

    assert [p.name for p in found] == ["001_init.sql", "002_indexes.sql"]


@pytest.mark.unit
def test_apply_migrations_applies_pending_in_order_and_is_idempotent(tmp_path: Path) -> None:
    (tmp_path / "002_second.sql").write_text("CREATE TABLE t2 (id INT);", encoding="utf-8")
    (tmp_path / "001_first.sql").write_text("CREATE TABLE t1 (id INT);", encoding="utf-8")

    applied_versions: set[str] = set()
    executed_sql: list[str] = []

    def fake_connect(_dsn: str) -> _FakeConnection:
        return _FakeConnection(applied_versions, executed_sql)

    first_run = apply_migrations("postgresql://fake", tmp_path, connect=fake_connect)
    second_run = apply_migrations("postgresql://fake", tmp_path, connect=fake_connect)

    assert first_run == ["001_first.sql", "002_second.sql"]
    assert second_run == []
    assert executed_sql == ["CREATE TABLE t1 (id INT);", "CREATE TABLE t2 (id INT);"]
