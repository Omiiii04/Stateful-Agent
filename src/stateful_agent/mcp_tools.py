"""Tenant-authorized MCP tool execution with durable idempotency and audit records."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from collections.abc import Callable
from urllib.parse import urlsplit

from psycopg.types.json import Jsonb

from .db_security import set_tenant_context, validate_tenant_id

_TOOL_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9._:-]{16,128}")


class MCPToolDenied(PermissionError):
    """Raised when a tenant is not allowed to invoke a tool."""


class MCPToolsUnavailable(RuntimeError):
    """Raised when MCP is disabled or has no configured server."""


class IdempotencyConflict(RuntimeError):
    """Raised when an idempotency key is reused or its earlier call is unresolved."""


class MCPToolExecutionError(RuntimeError):
    """Raised when the MCP server reports an error for a tool call."""


def parse_mcp_tool_config(
    allowed_tools_raw: str,
    tenant_allowlist_raw: str,
) -> tuple[frozenset[str], dict[str, frozenset[str]]]:
    """Parse a global tool allowlist and explicit per-tenant subsets."""
    allowed = frozenset(
        item.strip() for item in allowed_tools_raw.split(",") if item.strip()
    )
    if not allowed:
        raise ValueError("MCP_ALLOWED_TOOLS must contain at least one tool name")
    if any(not _TOOL_NAME.fullmatch(name) for name in allowed):
        raise ValueError("MCP_ALLOWED_TOOLS contains an invalid tool name")

    try:
        tenant_mapping = json.loads(tenant_allowlist_raw)
    except json.JSONDecodeError as exc:
        raise ValueError("MCP_TENANT_TOOL_ALLOWLIST must be valid JSON") from exc
    if not isinstance(tenant_mapping, dict) or not tenant_mapping:
        raise ValueError("MCP_TENANT_TOOL_ALLOWLIST must be a non-empty JSON object")

    parsed: dict[str, frozenset[str]] = {}
    for tenant_id, names in tenant_mapping.items():
        validate_tenant_id(tenant_id)
        if not isinstance(names, list) or any(
            not isinstance(name, str) or name not in allowed for name in names
        ):
            raise ValueError(
                "Each tenant tool list must contain only names from MCP_ALLOWED_TOOLS"
            )
        parsed[tenant_id] = frozenset(names)
    return allowed, parsed


def parse_mcp_tenant_auth_tokens(raw: str) -> dict[str, str]:
    """Parse per-tenant MCP bearer credentials supplied by the deployment."""
    try:
        mapping = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("MCP_TENANT_AUTH_TOKENS must be valid JSON") from exc
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("MCP_TENANT_AUTH_TOKENS must be a non-empty JSON object")
    parsed: dict[str, str] = {}
    for tenant_id, token in mapping.items():
        validate_tenant_id(tenant_id)
        if not isinstance(token, str) or not token.strip() or len(token) > 4096:
            raise ValueError("Each tenant MCP bearer token must be a non-empty string")
        parsed[tenant_id] = token
    if len(set(parsed.values())) != len(parsed):
        raise ValueError("Each tenant must have a distinct MCP bearer token")
    return parsed


class MCPToolRegistry:
    """Invoke only allowlisted MCP tools and persist tenant-scoped idempotency state.

    A pending or failed audit row is never automatically retried. After an ambiguous
    network failure, retrying a non-idempotent remote operation could duplicate it.
    An operator must reconcile the remote outcome before changing that audit row.
    """

    def __init__(
        self,
        server_url: str,
        allowed_tools: set[str] | frozenset[str],
        tenant_tool_allowlist: dict[str, set[str] | frozenset[str]],
        connection_factory: Callable,
        *,
        tenant_auth_tokens: dict[str, str] | None = None,
        client_factory: Callable | None = None,
        read_timeout_seconds: float = 30.0,
        max_result_bytes: int = 128 * 1024,
    ):
        parsed_url = urlsplit(server_url)
        if parsed_url.scheme not in {"https", "http"} or not parsed_url.hostname:
            raise ValueError("MCP_SERVER_URL must be an absolute HTTP(S) URL")
        if parsed_url.username or parsed_url.password or parsed_url.fragment:
            raise ValueError("MCP_SERVER_URL must not contain credentials or a fragment")
        host = parsed_url.hostname.lower()
        try:
            loopback_host = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback_host = host == "localhost"
        if parsed_url.scheme != "https" and not loopback_host:
            raise ValueError("MCP_SERVER_URL must use HTTPS except for loopback development hosts")
        try:
            _ = parsed_url.port
        except ValueError as exc:
            raise ValueError("MCP_SERVER_URL contains an invalid port") from exc
        if read_timeout_seconds <= 0 or max_result_bytes <= 0:
            raise ValueError("MCP timeouts and result size limits must be positive")

        self.server_url = server_url
        self.allowed_tools = frozenset(allowed_tools)
        if not self.allowed_tools or any(
            not _TOOL_NAME.fullmatch(name) for name in self.allowed_tools
        ):
            raise ValueError("A valid, non-empty MCP tool allowlist is required")

        self.tenant_tool_allowlist = {
            validate_tenant_id(tenant): frozenset(names)
            for tenant, names in tenant_tool_allowlist.items()
        }
        if not self.tenant_tool_allowlist:
            raise ValueError("At least one tenant-specific MCP allowlist is required")
        if any(
            not names.issubset(self.allowed_tools)
            for names in self.tenant_tool_allowlist.values()
        ):
            raise ValueError("Tenant allowlists cannot grant tools outside MCP_ALLOWED_TOOLS")

        self.connection_factory = connection_factory
        self.tenant_auth_tokens = {}
        for tenant, token in (tenant_auth_tokens or {}).items():
            validate_tenant_id(tenant)
            if not isinstance(token, str) or not token.strip() or len(token) > 4096:
                raise ValueError("MCP tenant bearer tokens must be non-empty strings")
            self.tenant_auth_tokens[tenant] = token
        if client_factory is None and any(
            tenant not in self.tenant_auth_tokens for tenant in self.tenant_tool_allowlist
        ):
            raise ValueError("Every MCP-enabled tenant must have a server bearer token")
        self.client_factory = client_factory
        self.read_timeout_seconds = read_timeout_seconds
        self.max_result_bytes = max_result_bytes

    def _client_context(self, tenant_id: str):
        if self.client_factory is not None:
            return self.client_factory()
        from mcp import Client
        from mcp.client.oauth import BearerAuth

        # Each tenant has a distinct server identity; disable response caching
        # because MCP tools may have side effects.
        return Client(
            self.server_url,
            auth=BearerAuth(self.tenant_auth_tokens[tenant_id]),
            cache=None,
            read_timeout_seconds=self.read_timeout_seconds,
        )

    @staticmethod
    def _request_hash(tool_name: str, arguments: dict) -> str:
        try:
            canonical = json.dumps(
                {"tool_name": tool_name, "arguments": arguments},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("MCP tool arguments must be finite JSON values") from exc
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _validate_idempotency_key(idempotency_key: str) -> str:
        if not isinstance(idempotency_key, str) or not _IDEMPOTENCY_KEY.fullmatch(
            idempotency_key
        ):
            raise ValueError("idempotency_key must be 16-128 safe characters")
        return idempotency_key

    def _record_denial(
        self,
        tenant_id: str,
        idempotency_key: str,
        tool_name: str,
        arguments_hash: str,
    ) -> None:
        with self.connection_factory() as connection, connection.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
            cursor.execute(
                """
                INSERT INTO mcp_tool_audit
                    (tenant_id, idempotency_key, tool_name, arguments_hash, status, error_code)
                VALUES (%s, %s, %s, %s, 'denied', 'tool_not_allowed')
                ON CONFLICT (tenant_id, idempotency_key) DO NOTHING
                """,
                (tenant_id, idempotency_key, tool_name, arguments_hash),
            )

    def _reserve(
        self,
        tenant_id: str,
        idempotency_key: str,
        tool_name: str,
        arguments_hash: str,
    ) -> dict | None:
        with self.connection_factory() as connection, connection.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
            cursor.execute(
                """
                INSERT INTO mcp_tool_audit
                    (tenant_id, idempotency_key, tool_name, arguments_hash, status)
                VALUES (%s, %s, %s, %s, 'pending')
                ON CONFLICT (tenant_id, idempotency_key) DO NOTHING
                RETURNING tenant_id
                """,
                (tenant_id, idempotency_key, tool_name, arguments_hash),
            )
            if cursor.fetchone() is not None:
                return None

            cursor.execute(
                """
                SELECT tool_name, arguments_hash, status, result
                FROM mcp_tool_audit
                WHERE tenant_id = %s AND idempotency_key = %s
                FOR UPDATE
                """,
                (tenant_id, idempotency_key),
            )
            existing = cursor.fetchone()

        if existing is None:
            raise RuntimeError("Idempotency record is not visible in the tenant context")
        existing_tool, existing_hash, status, stored_result = existing
        if existing_tool != tool_name or existing_hash != arguments_hash:
            raise IdempotencyConflict(
                "Idempotency key was already used for a different request"
            )
        if status == "succeeded":
            if stored_result is None:
                raise RuntimeError("Successful MCP audit record has no stored result")
            return stored_result
        raise IdempotencyConflict(
            f"Previous MCP call is {status}; reconcile it before another call"
        )

    def _finish(
        self,
        tenant_id: str,
        idempotency_key: str,
        arguments_hash: str,
        *,
        status: str,
        result: dict | None = None,
        error_code: str | None = None,
    ) -> None:
        with self.connection_factory() as connection, connection.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
            cursor.execute(
                """
                UPDATE mcp_tool_audit
                SET status = %s,
                    result = %s,
                    error_code = %s,
                    completed_at = NOW()
                WHERE tenant_id = %s
                  AND idempotency_key = %s
                  AND arguments_hash = %s
                  AND status = 'pending'
                RETURNING tenant_id
                """,
                (
                    status,
                    Jsonb(result) if result is not None else None,
                    error_code,
                    tenant_id,
                    idempotency_key,
                    arguments_hash,
                ),
            )
            if cursor.fetchone() is None:
                raise RuntimeError("MCP audit reservation could not be finalized")

    def _bounded_result(self, payload: dict) -> dict:
        encoded = json.dumps(
            payload,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        if len(encoded) <= self.max_result_bytes:
            return payload
        return {
            "truncated": True,
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "size_bytes": len(encoded),
        }

    @staticmethod
    def _result_payload(result) -> tuple[dict, bool]:
        is_error = bool(getattr(result, "is_error", False))
        if hasattr(result, "model_dump"):
            payload = result.model_dump(mode="json")
        elif isinstance(result, dict):
            payload = result
            is_error = is_error or bool(
                payload.get("is_error", payload.get("isError", False))
            )
        else:
            raise TypeError("MCP server returned an unsupported result object")
        if not isinstance(payload, dict):
            raise TypeError("MCP tool result must serialize to a JSON object")
        return payload, is_error

    async def ainvoke(
        self,
        tool_name: str,
        arguments: dict,
        *,
        tenant_id: str,
        idempotency_key: str,
    ) -> dict:
        """Authorize, reserve, invoke and audit one MCP call."""
        validate_tenant_id(tenant_id)
        self._validate_idempotency_key(idempotency_key)
        if not isinstance(arguments, dict):
            raise ValueError("MCP arguments must be a JSON object")
        if not isinstance(tool_name, str) or not _TOOL_NAME.fullmatch(tool_name):
            raise ValueError("Invalid MCP tool name")
        arguments_hash = self._request_hash(tool_name, arguments)

        tenant_tools = self.tenant_tool_allowlist.get(tenant_id, frozenset())
        if (
            tool_name not in self.allowed_tools
            or tool_name not in tenant_tools
            or (
                self.client_factory is None
                and tenant_id not in self.tenant_auth_tokens
            )
        ):
            self._record_denial(tenant_id, idempotency_key, tool_name, arguments_hash)
            raise MCPToolDenied("Tool is not enabled for this tenant")

        cached_result = self._reserve(
            tenant_id,
            idempotency_key,
            tool_name,
            arguments_hash,
        )
        if cached_result is not None:
            return cached_result

        try:
            async with self._client_context(tenant_id) as client:
                raw_result = await client.call_tool(tool_name, arguments)
            payload, is_error = self._result_payload(raw_result)
            if is_error:
                self._finish(
                    tenant_id,
                    idempotency_key,
                    arguments_hash,
                    status="failed",
                    error_code="mcp_tool_error",
                )
                raise MCPToolExecutionError("MCP server reported a tool execution error")
            bounded_result = self._bounded_result(payload)
        except MCPToolExecutionError:
            raise
        except Exception as exc:
            self._finish(
                tenant_id,
                idempotency_key,
                arguments_hash,
                status="failed",
                error_code=type(exc).__name__[:128],
            )
            raise MCPToolExecutionError("MCP tool invocation failed") from exc

        self._finish(
            tenant_id,
            idempotency_key,
            arguments_hash,
            status="succeeded",
            result=bounded_result,
        )
        return bounded_result
