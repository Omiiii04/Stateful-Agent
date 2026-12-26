import pytest

from stateful_agent.mcp_tools import (
    parse_mcp_tenant_auth_tokens,
    parse_mcp_tool_config,
)


def test_mcp_configuration_requires_global_and_per_tenant_allowlists():
    tools, tenants = parse_mcp_tool_config(
        "create_ticket, query_incident",
        '{"tenant_a":["create_ticket"]}',
    )

    assert tools == {"create_ticket", "query_incident"}
    assert tenants == {"tenant_a": {"create_ticket"}}


@pytest.mark.parametrize(
    "global_tools,tenant_tools",
    [
        ("", '{"tenant_a":["create_ticket"]}'),
        ("create_ticket", "not-json"),
        ("create_ticket", '{"tenant_a":["restart_service"]}'),
        ("create_ticket", '[]'),
    ],
)
def test_invalid_mcp_tool_configuration_is_rejected(global_tools, tenant_tools):
    with pytest.raises(ValueError):
        parse_mcp_tool_config(global_tools, tenant_tools)


def test_mcp_tenant_auth_tokens_are_validated():
    assert parse_mcp_tenant_auth_tokens('{"tenant_a":"secret-token"}') == {
        "tenant_a": "secret-token"
    }
    with pytest.raises(ValueError):
        parse_mcp_tenant_auth_tokens('{"tenant_a":""}')
    with pytest.raises(ValueError):
        parse_mcp_tenant_auth_tokens("[]")


def test_mcp_tenant_tokens_must_be_distinct():
    with pytest.raises(ValueError, match="distinct"):
        parse_mcp_tenant_auth_tokens(
            '{"tenant_a":"shared-token","tenant_b":"shared-token"}'
        )


def test_mcp_server_requires_tls_except_loopback():
    from stateful_agent.mcp_tools import MCPToolRegistry

    kwargs = (
        {"create_ticket"},
        {"tenant_a": {"create_ticket"}},
        lambda: None,
    )
    auth = {"tenant_auth_tokens": {"tenant_a": "test-token"}}
    with pytest.raises(ValueError, match="HTTPS"):
        MCPToolRegistry("http://mcp.internal.example/mcp", *kwargs, **auth)
    MCPToolRegistry("http://127.0.0.1:9000/mcp", *kwargs, **auth)


def test_mcp_tool_registry_rejects_success_audit_record_without_result():
    # Successful idempotency rows must always have a replayable response.
    from stateful_agent.mcp_tools import MCPToolRegistry

    class FakeCursor:
        def __init__(self):
            self.last_sql = ""

        def execute(self, statement, params=None):
            self.last_sql = statement

        def fetchone(self):
            if "INSERT INTO mcp_tool_audit" in self.last_sql:
                return None
            return ("create_ticket", "0" * 64, "succeeded", None)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    registry = MCPToolRegistry(
        "https://mcp.example.test/mcp",
        {"create_ticket"},
        {"tenant_a": {"create_ticket"}},
        FakeConnection,
        client_factory=lambda: None,
    )
    # The insert branch sees a conflict, so the status lookup must not replay NULL.
    try:
        registry._reserve(
            "tenant_a",
            "mcp-idempotency-0004",
            "create_ticket",
            "0" * 64,
        )
    except RuntimeError as exc:
        assert "no stored result" in str(exc)
    else:
        raise AssertionError("A succeeded audit row with no result must fail closed")
