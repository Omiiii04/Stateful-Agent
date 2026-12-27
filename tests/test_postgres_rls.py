"""Integration tests for PostgreSQL Row-Level Security."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from stateful_agent.index_state import get_tenant_index_generation
from stateful_agent.ingestion import ingest_file, prune_deleted_sources
from stateful_agent.retrieval_backends import PostgresBM25Retriever, PostgresVectorRetriever


@pytest.fixture(scope="module")
def rls_database_url():
    admin_url = os.getenv("TEST_DATABASE_URL")
    if not admin_url:
        pytest.skip("TEST_DATABASE_URL is not configured")

    token = uuid.uuid4().hex[:12]
    app_password = "ci-agent-app-password"
    admin = psycopg.connect(admin_url, autocommit=True)
    try:
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
        role_exists = admin.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = 'agent_app'"
        ).fetchone()
        if role_exists:
            admin.execute(
                "ALTER ROLE agent_app WITH LOGIN PASSWORD 'ci-agent-app-password' "
                "NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS"
            )
        else:
            admin.execute(
                "CREATE ROLE agent_app LOGIN PASSWORD 'ci-agent-app-password' "
                "NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS"
            )

        root = Path(__file__).resolve().parents[1]
        for script in (
            root / "infra" / "init.sql",
            root / "infra" / "migrations" / "002_tenant_rls.sql",
            root / "infra" / "migrations" / "003_mcp_tool_audit.sql",
            root / "infra" / "migrations" / "004_api_key_lifecycle.sql",
            root / "infra" / "migrations" / "005_ingestion_runs.sql",
        ):
            statements = script.read_text(encoding="utf-8").split(";")
            for statement in statements:
                if statement.strip():
                    admin.execute(statement)
        app_url = make_conninfo(
            admin_url,
            user="agent_app",
            password=app_password,
        )
        yield app_url, token
    finally:
        admin.execute("DELETE FROM documents WHERE id LIKE 'rls-it-%'")
        admin.execute("DELETE FROM ingestion_sources WHERE source_path LIKE 'rls_it_%::%'")
        admin.execute("DELETE FROM tenant_index_state WHERE tenant_id LIKE 'rls_it_%'")
        admin.execute("DELETE FROM mcp_tool_audit WHERE tenant_id LIKE 'mcp_it_%'")
        admin.execute("DELETE FROM api_key_audit WHERE tenant_id LIKE 'key_it_%'")
        admin.execute("DELETE FROM tenant_api_keys WHERE tenant_id LIKE 'key_it_%'")
        admin.execute("DELETE FROM ingestion_runs WHERE tenant_id LIKE 'rls_it_%'")
        admin.close()


def _set_tenant(connection, tenant_id: str) -> None:
    connection.execute(
        "SELECT set_config('app.tenant_id', %s, true)",
        (tenant_id,),
    )


def _insert_tenant_rows(app_url: str, tenant_id: str, token: str) -> str:
    document_id = f"rls-it-{token}-{tenant_id}"
    source_path = f"{tenant_id}::/tmp/{token}::runbook.md"
    with psycopg.connect(app_url) as connection:
        _set_tenant(connection, tenant_id)
        connection.execute(
            """
            INSERT INTO documents (id, source, content, metadata)
            VALUES (%s, %s, %s, %s)
            """,
            (
                document_id,
                "runbook.md",
                f"E_CONN_RESET for {tenant_id}",
                Jsonb({"tenant_id": tenant_id}),
            ),
        )
        connection.execute(
            """
            INSERT INTO ingestion_sources
                (source_path, root_path, content_hash, embedding_model,
                 chunker_version, chunk_count)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (source_path, f"/tmp/{token}", "hash", "test", "test", 1),
        )
        connection.execute(
            """
            INSERT INTO tenant_index_state (tenant_id, generation)
            VALUES (%s, 1)
            ON CONFLICT (tenant_id) DO UPDATE SET generation = EXCLUDED.generation
            """,
            (tenant_id,),
        )
    return document_id


def test_rls_is_enforced_for_non_superuser_application_role(rls_database_url):
    app_url, _ = rls_database_url
    with psycopg.connect(app_url) as connection:
        role = connection.execute(
            """
            SELECT rolsuper, rolbypassrls
            FROM pg_roles
            WHERE rolname = current_user
            """
        ).fetchone()
    assert role == (False, False)


def test_rls_isolates_documents_sources_and_index_state(rls_database_url):
    app_url, token = rls_database_url
    tenant_a = f"rls_it_a_{token}"
    tenant_b = f"rls_it_b_{token}"
    document_a = _insert_tenant_rows(app_url, tenant_a, token)
    document_b = _insert_tenant_rows(app_url, tenant_b, token)

    with psycopg.connect(app_url) as connection:
        assert connection.execute(
            "SELECT id FROM documents WHERE id IN (%s, %s)",
            (document_a, document_b),
        ).fetchall() == []
        assert connection.execute(
            "SELECT source_path FROM ingestion_sources"
        ).fetchall() == []
        assert connection.execute("SELECT tenant_id FROM tenant_index_state").fetchall() == []

    with psycopg.connect(app_url) as connection:
        _set_tenant(connection, tenant_a)
        assert connection.execute(
            "SELECT id FROM documents WHERE id IN (%s, %s)",
            (document_a, document_b),
        ).fetchall() == [(document_a,)]
        assert connection.execute(
            "SELECT tenant_id FROM tenant_index_state"
        ).fetchall() == [(tenant_a,)]
        sources = connection.execute(
            "SELECT source_path FROM ingestion_sources"
        ).fetchall()
        assert len(sources) == 1
        assert sources[0][0].startswith(f"{tenant_a}::")

    with psycopg.connect(app_url) as connection:
        _set_tenant(connection, tenant_b)
        assert connection.execute(
            "SELECT id FROM documents WHERE id IN (%s, %s)",
            (document_a, document_b),
        ).fetchall() == [(document_b,)]


def test_rls_blocks_cross_tenant_writes_and_context_is_transaction_local(rls_database_url):
    app_url, token = rls_database_url
    tenant_a = f"rls_it_write_a_{token}"
    tenant_b = f"rls_it_write_b_{token}"

    with psycopg.connect(app_url) as connection:
        _set_tenant(connection, tenant_a)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            connection.execute(
                """
                INSERT INTO documents (id, source, content, metadata)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    f"rls-it-cross-write-{token}",
                    "malicious.md",
                    "must be rejected",
                    Jsonb({"tenant_id": tenant_b}),
                ),
            )

    with psycopg.connect(app_url) as connection:
        current_tenant = connection.execute(
            "SELECT current_setting('app.tenant_id', true)"
        ).fetchone()[0]
        assert current_tenant in (None, "")


def test_ingestion_and_bm25_backend_use_rls_context(rls_database_url, tmp_path):
    app_url, token = rls_database_url
    tenant_id = f"rls_it_ingest_{token}"
    root = tmp_path / "knowledge"
    root.mkdir()
    document = root / "runbook.md"
    document.write_text(
        "E_CONN_RESET indicates an upstream connection failure.",
        encoding="utf-8",
    )

    class FixedEncoder:
        def encode(self, texts: list[str]) -> list[list[float]]:
            return [[0.01] * 384 for _ in texts]

    def connection_factory():
        return psycopg.connect(app_url)

    result = ingest_file(
        connection_factory,
        FixedEncoder(),
        document,
        root,
        tenant_id=tenant_id,
        embedding_model="test-embedding",
    )
    assert result.status == "indexed"
    assert get_tenant_index_generation(connection_factory, tenant_id) == 1

    with connection_factory() as connection:
        _set_tenant(connection, tenant_id)
        for suffix, content in (
            ("decoy-1", "Redis startup timeout in unrelated service"),
            ("decoy-2", "PostgreSQL unique constraint failure"),
        ):
            connection.execute(
                """
                INSERT INTO documents (id, source, content, metadata)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    f"rls-it-{suffix}-{token}",
                    f"{suffix}.md",
                    content,
                    Jsonb({"tenant_id": tenant_id}),
                ),
            )

    hits = PostgresBM25Retriever(connection_factory).search(
        "E_CONN_RESET",
        5,
        tenant_id=tenant_id,
    )
    assert hits and hits[0].source == "runbook.md"

    vector_hits = PostgresVectorRetriever(
        connection_factory,
        FixedEncoder(),
    ).search_with_embedding(
        "E_CONN_RESET",
        5,
        tenant_id=tenant_id,
        query_embedding=[0.01] * 384,
    )
    assert vector_hits and vector_hits[0].source == "runbook.md"

    pruned = prune_deleted_sources(
        connection_factory,
        root,
        set(),
        tenant_id=tenant_id,
    )
    assert pruned == 1
    assert get_tenant_index_generation(connection_factory, tenant_id) == 2


class FakeMCPResult:
    is_error = False

    def model_dump(self, mode="json"):
        return {
            "is_error": False,
            "structured_content": {"ticket_id": "INC-100"},
            "content": [],
        }


class FakeMCPClient:
    def __init__(self, on_call):
        self.on_call = on_call

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def call_tool(self, tool_name, arguments):
        return await self.on_call(tool_name, arguments)


@pytest.mark.asyncio
async def test_mcp_registry_is_idempotent_and_audit_is_tenant_scoped(rls_database_url):
    from stateful_agent.mcp_tools import MCPToolRegistry

    app_url, token = rls_database_url
    tenant_id = f"mcp_it_success_{token}"
    calls = []

    async def on_call(tool_name, arguments):
        calls.append((tool_name, arguments))
        return FakeMCPResult()

    registry = MCPToolRegistry(
        "https://mcp.example.test/mcp",
        {"create_ticket"},
        {tenant_id: {"create_ticket"}},
        lambda: psycopg.connect(app_url),
        client_factory=lambda: FakeMCPClient(on_call),
    )
    first = await registry.ainvoke(
        "create_ticket",
        {"title": "API unavailable"},
        tenant_id=tenant_id,
        idempotency_key="mcp-idempotency-0001",
    )
    second = await registry.ainvoke(
        "create_ticket",
        {"title": "API unavailable"},
        tenant_id=tenant_id,
        idempotency_key="mcp-idempotency-0001",
    )

    assert first == second
    assert len(calls) == 1
    with psycopg.connect(app_url) as connection:
        assert connection.execute("SELECT * FROM mcp_tool_audit").fetchall() == []
        _set_tenant(connection, tenant_id)
        row = connection.execute(
            """
            SELECT tool_name, status, result
            FROM mcp_tool_audit
            WHERE tenant_id = %s AND idempotency_key = %s
            """,
            (tenant_id, "mcp-idempotency-0001"),
        ).fetchone()
    assert row[0] == "create_ticket"
    assert row[1] == "succeeded"
    assert row[2] == first


@pytest.mark.asyncio
async def test_mcp_registry_denies_non_allowlisted_tool_before_remote_call(rls_database_url):
    from stateful_agent.mcp_tools import MCPToolDenied, MCPToolRegistry

    app_url, token = rls_database_url
    tenant_id = f"mcp_it_denied_{token}"
    calls = []

    async def on_call(tool_name, arguments):
        calls.append(tool_name)
        return FakeMCPResult()

    registry = MCPToolRegistry(
        "https://mcp.example.test/mcp",
        {"create_ticket", "restart_service"},
        {tenant_id: {"create_ticket"}},
        lambda: psycopg.connect(app_url),
        client_factory=lambda: FakeMCPClient(on_call),
    )
    with pytest.raises(MCPToolDenied):
        await registry.ainvoke(
            "restart_service",
            {"service": "api"},
            tenant_id=tenant_id,
            idempotency_key="mcp-idempotency-deny-1",
        )

    assert calls == []
    with psycopg.connect(app_url) as connection:
        _set_tenant(connection, tenant_id)
        audit = connection.execute(
            "SELECT status, error_code FROM mcp_tool_audit WHERE tenant_id = %s",
            (tenant_id,),
        ).fetchone()
    assert audit == ("denied", "tool_not_allowed")


@pytest.mark.asyncio
async def test_mcp_registry_rejects_idempotency_key_reuse_with_changed_arguments(rls_database_url):
    from stateful_agent.mcp_tools import IdempotencyConflict, MCPToolRegistry

    app_url, token = rls_database_url
    tenant_id = f"mcp_it_conflict_{token}"
    calls = []

    async def on_call(tool_name, arguments):
        calls.append(arguments)
        return FakeMCPResult()

    registry = MCPToolRegistry(
        "https://mcp.example.test/mcp",
        {"create_ticket"},
        {tenant_id: {"create_ticket"}},
        lambda: psycopg.connect(app_url),
        client_factory=lambda: FakeMCPClient(on_call),
    )
    await registry.ainvoke(
        "create_ticket",
        {"title": "Original"},
        tenant_id=tenant_id,
        idempotency_key="mcp-idempotency-0002",
    )
    with pytest.raises(IdempotencyConflict):
        await registry.ainvoke(
            "create_ticket",
            {"title": "Changed"},
            tenant_id=tenant_id,
            idempotency_key="mcp-idempotency-0002",
        )
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_mcp_registry_does_not_retry_failed_remote_call(rls_database_url):
    from stateful_agent.mcp_tools import (
        IdempotencyConflict,
        MCPToolExecutionError,
        MCPToolRegistry,
    )

    app_url, token = rls_database_url
    tenant_id = f"mcp_it_failed_{token}"
    calls = []

    class ErrorResult:
        is_error = True

        def model_dump(self, mode="json"):
            return {"is_error": True, "content": []}

    async def on_call(tool_name, arguments):
        calls.append(tool_name)
        return ErrorResult()

    registry = MCPToolRegistry(
        "https://mcp.example.test/mcp",
        {"create_ticket"},
        {tenant_id: {"create_ticket"}},
        lambda: psycopg.connect(app_url),
        client_factory=lambda: FakeMCPClient(on_call),
    )
    with pytest.raises(MCPToolExecutionError):
        await registry.ainvoke(
            "create_ticket",
            {"title": "May have side effect"},
            tenant_id=tenant_id,
            idempotency_key="mcp-idempotency-0003",
        )
    with pytest.raises(IdempotencyConflict):
        await registry.ainvoke(
            "create_ticket",
            {"title": "May have side effect"},
            tenant_id=tenant_id,
            idempotency_key="mcp-idempotency-0003",
        )
    assert len(calls) == 1


def test_api_key_lifecycle_and_rls_in_postgres(rls_database_url):
    from fastapi import HTTPException

    from stateful_agent.tenancy import APIKeyStore

    app_url, token = rls_database_url
    tenant_a = f"key_it_a_{token}"
    tenant_b = f"key_it_b_{token}"
    store = APIKeyStore(lambda: psycopg.connect(app_url))

    first = store.create_key(tenant_a, label="primary", ttl_seconds=3600, actor="ops:a")
    other = store.create_key(tenant_b, label="other", actor="ops:b")

    # Without tenant or key_hash context, RLS hides all keys and audit rows.
    with psycopg.connect(app_url) as connection:
        assert connection.execute("SELECT key_id FROM tenant_api_keys").fetchall() == []
        assert connection.execute("SELECT id FROM api_key_audit").fetchall() == []

    # Rotation issues replacement key and keeps old key valid during grace window.
    rotated = store.rotate_key(
        tenant_a, first["key_id"], grace_seconds=600, reason="scheduled", actor="ops:a"
    )
    second = rotated["new_key"]
    assert store.authenticate(first["api_key"]).status == "rotating"
    assert store.authenticate(second["api_key"]).status == "active"

    # Simulate grace expiry directly in PostgreSQL and verify single audited expiration.
    with psycopg.connect(app_url) as connection:
        _set_tenant(connection, tenant_a)
        connection.execute(
            "UPDATE tenant_api_keys SET expires_at = NOW() - INTERVAL '5 seconds' "
            "WHERE tenant_id = %s AND key_id = %s",
            (tenant_a, first["key_id"]),
        )

    with pytest.raises(HTTPException) as exc_info:
        store.authenticate(first["api_key"])
    assert exc_info.value.status_code == 401
    with pytest.raises(HTTPException):
        store.authenticate(first["api_key"])

    # Audit log is tenant-isolated and append-only for agent_app.
    events_a = store.list_audit_events(tenant_a)
    assert [e["event"] for e in events_a] == ["expired", "created", "rotated", "created"]
    events_b = store.list_audit_events(tenant_b)
    assert [e["key_id"] for e in events_b] == [other["key_id"]]

    with psycopg.connect(app_url) as connection:
        _set_tenant(connection, tenant_a)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            with connection.transaction():
                connection.execute(
                    "DELETE FROM api_key_audit WHERE tenant_id = %s",
                    (tenant_a,),
                )
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            with connection.transaction():
                connection.execute(
                    "UPDATE api_key_audit SET reason = 'tampered' WHERE tenant_id = %s",
                    (tenant_a,),
                )

    revoked = store.revoke_key(tenant_a, second["key_id"], reason="cleanup", actor="ops:a")
    assert revoked["status"] == "revoked"
    with pytest.raises(HTTPException):
        store.authenticate(second["api_key"])


def test_ingestion_run_audit_is_tenant_isolated(rls_database_url, tmp_path):
    app_url, token = rls_database_url
    tenant_a = f"rls_it_audit_{token}"
    tenant_b = f"rls_it_audit_other_{token}"
    root = tmp_path / "audit-knowledge"
    root.mkdir()
    doc = root / "audit.md"
    doc.write_text(
        "PostgreSQL SQLSTATE 23505 indicates a unique constraint violation.",
        encoding="utf-8",
    )

    class FixedEncoder:
        def encode(self, texts):
            return [[0.02] * 384 for _ in texts]

    def factory():
        return psycopg.connect(app_url)
    result = ingest_file(
        factory, FixedEncoder(), doc, root,
        tenant_id=tenant_a, embedding_model="test",
    )
    assert result.status == "indexed"
    with psycopg.connect(app_url) as connection:
        assert connection.execute("SELECT run_id FROM ingestion_runs").fetchall() == []
        _set_tenant(connection, tenant_a)
        rows = connection.execute(
            "SELECT status, source_name, chunks FROM ingestion_runs WHERE tenant_id = %s",
            (tenant_a,),
        ).fetchall()
        assert rows == [("indexed", "audit.md", result.chunks)]
    with psycopg.connect(app_url) as connection:
        _set_tenant(connection, tenant_b)
        assert connection.execute("SELECT run_id FROM ingestion_runs").fetchall() == []


def test_langgraph_checkpoint_tables_enforce_tenant_rls(rls_database_url):
    from langgraph.checkpoint.postgres import PostgresSaver

    from stateful_agent.checkpoint_security import (
        TenantAwareConnectionPool,
        apply_checkpoint_rls,
        setup_checkpoint_tables,
        tenant_checkpoint_context,
    )

    app_url, token = rls_database_url
    tenant_a = f"ckpt_it_a_{token}"
    tenant_b = f"ckpt_it_b_{token}"
    pool = TenantAwareConnectionPool(conninfo=app_url, min_size=1, max_size=1, open=True)
    try:
        setup_checkpoint_tables(app_url)
        saver = PostgresSaver(pool)
        apply_checkpoint_rls(pool)

        with tenant_checkpoint_context(tenant_a):
            with pool.connection() as connection:
                thread_id = f"{tenant_a}:shared-thread"
                connection.execute(
                    """
                    INSERT INTO checkpoints
                        (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint, metadata)
                    VALUES (%s, '', 'cp-1', 'json', %s, '{}'::jsonb)
                    """,
                    (thread_id, Jsonb({})),
                )
                connection.execute(
                    """
                    INSERT INTO checkpoint_blobs
                        (thread_id, checkpoint_ns, channel, version, type, blob)
                    VALUES (%s, '', 'state', '1', 'json', %s)
                    """,
                    (thread_id, b"{}"),
                )
                connection.execute(
                    """
                    INSERT INTO checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, blob)
                    VALUES (%s, '', 'cp-1', 'task-1', 0, 'state', 'json', %s)
                    """,
                    (thread_id, b"{}"),
                )

        with tenant_checkpoint_context(tenant_a):
            with pool.connection() as connection:
                assert connection.execute("SELECT thread_id FROM checkpoints").fetchall() == [
                    (f"{tenant_a}:shared-thread",)
                ]
                assert connection.execute("SELECT thread_id FROM checkpoint_blobs").fetchall() == [
                    (f"{tenant_a}:shared-thread",)
                ]
                assert connection.execute("SELECT thread_id FROM checkpoint_writes").fetchall() == [
                    (f"{tenant_a}:shared-thread",)
                ]

        with tenant_checkpoint_context(tenant_b):
            with pool.connection() as connection:
                assert connection.execute("SELECT thread_id FROM checkpoints").fetchall() == []
                assert connection.execute("SELECT thread_id FROM checkpoint_blobs").fetchall() == []
                assert connection.execute(
                    "SELECT thread_id FROM checkpoint_writes"
                ).fetchall() == []

        # No tenant context sees no rows, and checkout has reset the prior session setting.
        with pool.connection() as connection:
            current_tenant = connection.execute(
                "SELECT current_setting('app.tenant_id', true)"
            ).fetchone()[0]
            assert current_tenant == ""
            assert connection.execute("SELECT thread_id FROM checkpoints").fetchall() == []

        with tenant_checkpoint_context(tenant_a):
            with pool.connection() as connection:
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    with connection.transaction():
                        connection.execute(
                            """
                            INSERT INTO checkpoints
                                (
                                    thread_id, checkpoint_ns, checkpoint_id, type,
                                    checkpoint, metadata
                                )
                            VALUES (%s, '', 'cross-tenant', 'json', %s, '{}'::jsonb)
                            """,
                            (f"{tenant_b}:attempt", Jsonb({})),
                        )
    finally:
        pool.close()
        admin_url = os.getenv("TEST_DATABASE_URL")
        if admin_url:
            with psycopg.connect(admin_url) as admin:
                admin.execute("DELETE FROM checkpoint_writes WHERE thread_id LIKE 'ckpt_it_%'")
                admin.execute("DELETE FROM checkpoint_blobs WHERE thread_id LIKE 'ckpt_it_%'")
                admin.execute("DELETE FROM checkpoints WHERE thread_id LIKE 'ckpt_it_%'")
