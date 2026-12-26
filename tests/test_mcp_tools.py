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
    with pytest.raises(ValueError, match="HTTPS"):
        MCPToolRegistry("http://mcp.internal.example/mcp", *kwargs)
    MCPToolRegistry("http://127.0.0.1:9000/mcp", *kwargs)
