import pytest

from stateful_agent.api import create_app


class FakeRuntime:
    def __init__(self):
        self.agent = object()
        self.closed = False

    def close(self):
        self.closed = True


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
