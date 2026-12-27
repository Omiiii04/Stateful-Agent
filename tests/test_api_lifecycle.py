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
