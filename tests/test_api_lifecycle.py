import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langgraph.types import Command

from stateful_agent.api import create_app


class FakeRuntime:
    def __init__(self, agent=None, pool=None):
        self.agent = agent or object()
        self.pool = pool
        self.closed = False

    def close(self):
        self.closed = True


class FakeLockConnection:
    def __init__(self, acquired=True):
        self.acquired = acquired
        self.statements = []

    def execute(self, statement, params):
        self.statements.append((statement, params))
        if "pg_try_advisory_lock" in statement:
            return SimpleNamespace(fetchone=lambda: (self.acquired,))
        return SimpleNamespace(fetchone=lambda: (True,))


class FakePool:
    def __init__(self, acquired=True):
        self.connection_object = FakeLockConnection(acquired)

    @contextmanager
    def connection(self):
        yield self.connection_object


class FakeAgent:
    def __init__(self, *, tenant_id="tenant_a", pending=True):
        self.tenant_id = tenant_id
        self.pending = pending
        self.last_input = None
        self.last_config = None

    async def aget_state(self, config):
        interrupts = (
            [SimpleNamespace(value={"type": "human_approval", "tool": "restart_service"})]
            if self.pending
            else []
        )
        return SimpleNamespace(
            values={"tenant_id": self.tenant_id},
            tasks=[SimpleNamespace(interrupts=interrupts)],
        )

    async def ainvoke(self, value, config):
        self.last_input = value
        self.last_config = config
        self.pending = False
        return {"status": "resumed"}


def make_authenticated_client(monkeypatch, runtime):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv(
        "TENANT_API_KEYS",
        json.dumps({"a" * 32: "tenant_a"}),
    )
    app = create_app(lambda: runtime)
    client = TestClient(app)
    client.__enter__()
    return client


@pytest.mark.asyncio
async def test_runtime_is_not_created_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    called = False

    def factory():
        nonlocal called
        called = True
        raise AssertionError("factory must not run")

    app = create_app(factory)
    async with app.router.lifespan_context(app):
        assert app.state.agent is None
        assert app.state.runtime is None
    assert called is False


@pytest.mark.asyncio
async def test_runtime_is_closed_on_application_shutdown(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    runtime = FakeRuntime()
    app = create_app(lambda: runtime)

    async with app.router.lifespan_context(app):
        assert app.state.agent is runtime.agent
        assert app.state.runtime is runtime
        assert runtime.closed is False

    assert runtime.closed is True


def test_initial_query_cannot_supply_approval(monkeypatch):
    agent = FakeAgent()
    runtime = FakeRuntime(agent, FakePool())
    client = make_authenticated_client(monkeypatch, runtime)
    try:
        response = client.post(
            "/v1/query",
            headers={"Authorization": f"Bearer {'a' * 32}"},
            json={
                "query": "Restart the API service",
                "thread_id": "incident-001",
                "approval": "approved",
            },
        )
        assert response.status_code == 422
        assert agent.last_input is None
    finally:
        client.__exit__(None, None, None)


def test_approval_resume_uses_authenticated_tenant_and_langgraph_command(monkeypatch):
    agent = FakeAgent()
    pool = FakePool()
    runtime = FakeRuntime(agent, pool)
    client = make_authenticated_client(monkeypatch, runtime)
    try:
        response = client.post(
            "/v1/threads/incident-001/approval",
            headers={"Authorization": f"Bearer {'a' * 32}"},
            json={"decision": "approved"},
        )
        assert response.status_code == 200
        assert response.json() == {"status": "resumed"}
        assert isinstance(agent.last_input, Command)
        assert agent.last_input.resume == "approved"
        assert agent.last_config["configurable"]["thread_id"] == "tenant_a:incident-001"
        assert pool.connection_object.statements[0][0] == "SELECT pg_try_advisory_lock(%s)"
        assert "pg_advisory_unlock" in pool.connection_object.statements[-1][0]
    finally:
        client.__exit__(None, None, None)


def test_approval_resume_hides_other_tenants_and_rejects_duplicate_resume(monkeypatch):
    agent = FakeAgent(tenant_id="tenant_b")
    runtime = FakeRuntime(agent, FakePool())
    client = make_authenticated_client(monkeypatch, runtime)
    headers = {"Authorization": f"Bearer {'a' * 32}"}
    try:
        response = client.post(
            "/v1/threads/incident-001/approval",
            headers=headers,
            json={"decision": "approved"},
        )
        assert response.status_code == 404
        assert agent.last_input is None

        agent.tenant_id = "tenant_a"
        agent.pending = False
        response = client.post(
            "/v1/threads/incident-001/approval",
            headers=headers,
            json={"decision": "approved"},
        )
        assert response.status_code == 409
        assert agent.last_input is None
    finally:
        client.__exit__(None, None, None)


def test_concurrent_approval_resume_is_rejected(monkeypatch):
    agent = FakeAgent()
    runtime = FakeRuntime(agent, FakePool(acquired=False))
    client = make_authenticated_client(monkeypatch, runtime)
    try:
        response = client.post(
            "/v1/threads/incident-001/approval",
            headers={"Authorization": f"Bearer {'a' * 32}"},
            json={"decision": "rejected"},
        )
        assert response.status_code == 409
        assert agent.last_input is None
    finally:
        client.__exit__(None, None, None)


def test_managed_key_admin_endpoints_fail_closed(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    client = TestClient(create_app())
    assert client.get("/v1/admin/tenants/tenant_a/keys").status_code == 503

    monkeypatch.setenv("ADMIN_API_KEY", "x" * 32)
    assert client.get("/v1/admin/tenants/tenant_a/keys").status_code == 401
    assert (
        client.get(
            "/v1/admin/tenants/tenant_a/keys",
            headers={"Authorization": "Bearer wrong-admin-token"},
        ).status_code
        == 401
    )
    assert (
        client.get(
            "/v1/admin/tenants/tenant_a/keys",
            headers={"Authorization": f"Bearer {'x' * 32}"},
        ).status_code
        == 503
    )


def test_managed_key_rotation_and_audit_lifecycle_via_api(monkeypatch):
    from datetime import UTC, datetime

    from fastapi import HTTPException

    from stateful_agent.tenancy import AuthenticatedKey, KeyNotFoundError, KeyStateError

    class FakeKeyStore:
        def __init__(self):
            self.keys = {}
            self.by_secret = {}
            self.events = []
            self._seq = 0

        def _now(self):
            return datetime(2026, 12, 27, 12, 0, tzinfo=UTC).isoformat()

        def create_key(self, tenant_id, *, label="", ttl_seconds=None, actor="admin"):
            self._seq += 1
            key_id = f"key_{self._seq:016x}"
            secret = f"sa_{key_id}_{'s' * 24}"
            rec = {
                "key_id": key_id,
                "tenant_id": tenant_id,
                "key_prefix": secret[:10],
                "label": label,
                "status": "active",
                "rotated_from_key_id": None,
                "created_at": self._now(),
                "expires_at": None,
                "revoked_at": None,
                "last_used_at": None,
                "created_by": actor,
                "revoked_by": None,
            }
            self.keys[(tenant_id, key_id)] = rec
            self.by_secret[secret] = (tenant_id, key_id)
            self.events.append(
                {
                    "id": len(self.events) + 1,
                    "tenant_id": tenant_id,
                    "key_id": key_id,
                    "event": "created",
                    "actor": actor,
                    "reason": "initial_issue",
                    "metadata": {},
                    "created_at": self._now(),
                }
            )
            return {**rec, "api_key": secret}

        def authenticate(self, raw_key):
            entry = self.by_secret.get(raw_key)
            if entry is None:
                raise HTTPException(status_code=401, detail="Invalid API key")
            rec = self.keys[entry]
            if rec["status"] not in ("active", "rotating"):
                raise HTTPException(status_code=401, detail="Invalid API key")
            return AuthenticatedKey(
                tenant_id=rec["tenant_id"], key_id=rec["key_id"], status=rec["status"]
            )

        def rotate_key(
            self,
            tenant_id,
            key_id,
            *,
            grace_seconds=3600,
            ttl_seconds=None,
            label=None,
            reason="",
            actor="admin",
        ):
            rec = self.keys.get((tenant_id, key_id))
            if rec is None:
                raise KeyNotFoundError("API key not found")
            if rec["status"] != "active":
                raise KeyStateError("Key cannot be rotated")
            new_key = self.create_key(
                tenant_id,
                label=rec["label"] if label is None else label,
                ttl_seconds=ttl_seconds,
                actor=actor,
            )
            rec["status"] = "rotating" if grace_seconds > 0 else "revoked"
            self.events.append(
                {
                    "id": len(self.events) + 1,
                    "tenant_id": tenant_id,
                    "key_id": key_id,
                    "event": "rotated",
                    "actor": actor,
                    "reason": reason,
                    "metadata": {"replaced_by_key_id": new_key["key_id"]},
                    "created_at": self._now(),
                }
            )
            return {
                "new_key": new_key,
                "previous_key": {
                    "key_id": key_id,
                    "status": rec["status"],
                    "expires_at": rec["expires_at"],
                    "revoked_at": rec["revoked_at"],
                },
            }

        def revoke_key(self, tenant_id, key_id, *, reason="", actor="admin"):
            rec = self.keys.get((tenant_id, key_id))
            if rec is None:
                raise KeyNotFoundError("API key not found")
            if rec["status"] == "revoked":
                raise KeyStateError("API key is already revoked")
            rec["status"] = "revoked"
            rec["revoked_at"] = self._now()
            rec["revoked_by"] = actor
            self.events.append(
                {
                    "id": len(self.events) + 1,
                    "tenant_id": tenant_id,
                    "key_id": key_id,
                    "event": "revoked",
                    "actor": actor,
                    "reason": reason,
                    "metadata": {},
                    "created_at": self._now(),
                }
            )
            return dict(rec)

        def list_keys(self, tenant_id, *, include_inactive=True):
            return [
                dict(rec)
                for (tid, _), rec in self.keys.items()
                if tid == tenant_id
                and (include_inactive or rec["status"] in ("active", "rotating"))
            ]

        def list_audit_events(self, tenant_id, *, key_id=None, limit=100):
            matched = [
                e
                for e in reversed(self.events)
                if e["tenant_id"] == tenant_id and (key_id is None or e["key_id"] == key_id)
            ]
            return matched[:limit]

    store = FakeKeyStore()
    agent = FakeAgent()
    runtime = FakeRuntime(agent, FakePool())
    admin_secret = "admin-secret-" + "z" * 24

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ADMIN_API_KEY", admin_secret)
    monkeypatch.delenv("TENANT_API_KEYS", raising=False)

    app = create_app(lambda: runtime, key_store=store)
    admin_headers = {"Authorization": f"Bearer {admin_secret}"}

    with TestClient(app) as client:
        created = client.post(
            "/v1/admin/tenants/tenant_a/keys",
            headers=admin_headers,
            json={"label": "ci-runner", "ttl_seconds": 3600, "actor": "ops:alice"},
        )
        assert created.status_code == 201
        first_key = created.json()
        assert first_key["api_key"].startswith("sa_")

        # Authenticate against /v1/query using the DB-managed key.
        query_resp = client.post(
            "/v1/query",
            headers={"Authorization": f"Bearer {first_key['api_key']}"},
            json={"query": "Why did pods restart?", "thread_id": "t-1"},
        )
        assert query_resp.status_code == 200

        # Rotate with grace window: both old and new keys work.
        rotated = client.post(
            f"/v1/admin/tenants/tenant_a/keys/{first_key['key_id']}/rotate",
            headers=admin_headers,
            json={"grace_seconds": 300, "reason": "quarterly_rotation", "actor": "ops:bob"},
        )
        assert rotated.status_code == 200
        second_key = rotated.json()["new_key"]
        assert rotated.json()["previous_key"]["status"] == "rotating"

        for token in (first_key["api_key"], second_key["api_key"]):
            resp = client.post(
                "/v1/query",
                headers={"Authorization": f"Bearer {token}"},
                json={"query": "Status check", "thread_id": "t-2"},
            )
            assert resp.status_code == 200

        # Revoke the rotating key early; only the replacement key remains valid.
        revoked = client.post(
            f"/v1/admin/tenants/tenant_a/keys/{first_key['key_id']}/revoke",
            headers=admin_headers,
            json={"reason": "cutover_complete", "actor": "ops:bob"},
        )
        assert revoked.status_code == 200
        assert revoked.json()["status"] == "revoked"

        assert (
            client.post(
                "/v1/query",
                headers={"Authorization": f"Bearer {first_key['api_key']}"},
                json={"query": "Should fail", "thread_id": "t-3"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/v1/query",
                headers={"Authorization": f"Bearer {second_key['api_key']}"},
                json={"query": "Should pass", "thread_id": "t-4"},
            ).status_code
            == 200
        )

        keys_resp = client.get("/v1/admin/tenants/tenant_a/keys", headers=admin_headers)
        assert keys_resp.status_code == 200
        listed = keys_resp.json()["keys"]
        assert len(listed) == 2
        assert all("api_key" not in item and "key_hash" not in item for item in listed)

        audit_resp = client.get(
            "/v1/admin/tenants/tenant_a/keys/audit",
            headers=admin_headers,
            params={"key_id": first_key["key_id"]},
        )
        assert audit_resp.status_code == 200
        assert [ev["event"] for ev in audit_resp.json()["events"]] == [
            "revoked",
            "rotated",
            "created",
        ]

        # Cross-tenant key access returns 404, double revoke returns 409.
        assert (
            client.post(
                f"/v1/admin/tenants/tenant_b/keys/{first_key['key_id']}/revoke",
                headers=admin_headers,
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/v1/admin/tenants/tenant_a/keys/{first_key['key_id']}/revoke",
                headers=admin_headers,
            ).status_code
            == 409
        )
