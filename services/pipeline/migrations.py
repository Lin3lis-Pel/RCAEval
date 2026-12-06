"""Idempotent SQL migration runner for the unified PostgreSQL schema."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol

import psycopg
import structlog

logger = structlog.get_logger(__name__)

DEFAULT_MIGRATIONS_DIR = Path("infra/postgres/migrations")

_CREATE_MIGRATIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


class ConnectionLike(Protocol):
    """Minimal psycopg3 connection interface supporting transactional context managers."""

    def __enter__(self) -> Any: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> Any: ...
    def cursor(self) -> Any: ...
    def transaction(self) -> Any: ...


ConnectionFactory = Callable[[str], ConnectionLike]


def _default_connect(dsn: str) -> ConnectionLike:
    return psycopg.connect(dsn, connect_timeout=5)


def discover_migrations(migrations_dir: Path = DEFAULT_MIGRATIONS_DIR) -> list[Path]:
    """Return `.sql` migration files sorted lexicographically by filename."""
    if not migrations_dir.exists():
        raise FileNotFoundError(f"Migrations directory does not exist: {migrations_dir}")
    return sorted(p for p in migrations_dir.iterdir() if p.is_file() and p.suffix == ".sql")


def apply_migrations(
    dsn: str,
    migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
    *,
    connect: ConnectionFactory | None = None,
) -> list[str]:
    """Apply all pending SQL migrations in filename order, one transaction per file.

    Running each migration inside its own transaction guarantees that a failing DDL script
    leaves `schema_migrations` consistent without half-applied tables.
    """
    migration_files = discover_migrations(migrations_dir)
    if not migration_files:
        return []

    connector: ConnectionFactory = connect or _default_connect
    newly_applied: list[str] = []

    with connector(dsn) as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(_CREATE_MIGRATIONS_TABLE_SQL)
            cur.execute("SELECT version FROM schema_migrations")
            applied_versions = {str(row[0]) for row in cur.fetchall()}

        for sql_path in migration_files:
            version = sql_path.name
            if version in applied_versions:
                continue

            sql_body = sql_path.read_text(encoding="utf-8")
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(sql_body)
                cur.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)",
                    (version,),
                )

            newly_applied.append(version)
            logger.info("migration_applied", version=version)

    return newly_applied
