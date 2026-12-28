"""Tenant context propagation and RLS-safe connection checkout for LangGraph checkpoints."""
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import psycopg
from psycopg import Connection
from psycopg_pool import ConnectionPool

from .db_security import validate_tenant_id

LOGGER = logging.getLogger(__name__)
_CHECKPOINT_TENANT: ContextVar[str | None] = ContextVar("checkpoint_tenant_id", default=None)


@contextmanager
def tenant_checkpoint_context(tenant_id: str) -> Iterator[None]:
    """Bind the authenticated tenant to checkpoint operations in this execution context."""
    token = _CHECKPOINT_TENANT.set(validate_tenant_id(tenant_id))
    try:
        yield
    finally:
        _CHECKPOINT_TENANT.reset(token)


def setup_checkpoint_tables(conninfo: str) -> None:
    """Run LangGraph migrations in autocommit mode for CREATE INDEX CONCURRENTLY."""
    from langgraph.checkpoint.postgres import PostgresSaver

    with psycopg.connect(conninfo, autocommit=True) as connection:
        PostgresSaver(connection).setup()


class TenantAwareConnectionPool(ConnectionPool):
    """Set tenant identity on checkout and clear it before returning pooled connections."""

    @contextmanager
    def connection(self, timeout: float | None = None) -> Iterator[Connection]:
        with super().connection(timeout=timeout) as connection:
            tenant_id = _CHECKPOINT_TENANT.get() or ""
            try:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT set_config('app.tenant_id', %s, false)", (tenant_id,))
                connection.commit()
                yield connection
                # Commit, or the rollback in `finally` discards the caller's writes.
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            finally:
                try:
                    connection.rollback()
                    with connection.cursor() as cursor:
                        cursor.execute("SELECT set_config('app.tenant_id', '', false)")
                    connection.commit()
                except Exception:
                    # A connection with stale tenant identity must never re-enter the pool.
                    LOGGER.exception(
                        "Could not reset checkpoint tenant context; discarding connection"
                    )
                    connection.close()


def apply_checkpoint_rls(pool: ConnectionPool) -> None:
    """Apply checkpoint RLS after PostgresSaver.setup() creates its shared tables."""
    migration = (
        Path(__file__).resolve().parents[2]
        / "infra"
        / "migrations"
        / "006_checkpoint_rls.sql"
    )
    if not migration.is_file():
        raise RuntimeError(f"Checkpoint RLS migration is missing: {migration}")
    with pool.connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(migration.read_text(encoding="utf-8"), prepare=False)
        connection.commit()
