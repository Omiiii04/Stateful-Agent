"""FastAPI application with authenticated tenant-scoped requests."""

import hashlib
import os
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field

from .checkpoint_security import tenant_checkpoint_context
from .guardrails import ActionProposal, ApprovalDecision
from .mcp_tools import (
    IdempotencyConflict,
    MCPToolDenied,
    MCPToolExecutionError,
    MCPToolsUnavailable,
)
from .runtime import AgentRuntime, build_runtime
from .telemetry import configure_telemetry, get_tracer
from .tenancy import (
    APIKeyStore,
    KeyNotFoundError,
    KeyStateError,
    authenticated_admin,
    authenticated_tenant,
)


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3, max_length=4000)
    thread_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._:-]+$",
    )
    proposal: ActionProposal | None = None


class ApprovalResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: str = Field(pattern="^(approved|rejected)$")


class CreateApiKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(default="", max_length=128)
    ttl_seconds: int | None = Field(default=None, ge=60, le=31_536_000)
    actor: str = Field(default="admin", min_length=1, max_length=128)


class RotateApiKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grace_seconds: int = Field(default=3600, ge=0, le=2_592_000)
    ttl_seconds: int | None = Field(default=None, ge=60, le=31_536_000)
    label: str | None = Field(default=None, max_length=128)
    reason: str = Field(default="", max_length=500)
    actor: str = Field(default="admin", min_length=1, max_length=128)


class RevokeApiKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="", max_length=500)
    actor: str = Field(default="admin", min_length=1, max_length=128)


def _key_store(request: Request) -> APIKeyStore:
    store = getattr(request.app.state, "key_store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Key management store is not configured.",
        )
    return store


def _run_key_op(fn: Callable[[], dict]) -> dict:
    try:
        return fn()
    except KeyNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _advisory_lock_key(thread_id: str) -> int:
    digest = hashlib.sha256(thread_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=True)


@asynccontextmanager
async def _approval_thread_lock(pool, thread_id: str):
    """Serialize approval resumes across API workers using a PostgreSQL session lock."""
    lock_key = _advisory_lock_key(thread_id)
    with pool.connection() as connection:
        acquired = connection.execute(
            "SELECT pg_try_advisory_lock(%s)",
            (lock_key,),
        ).fetchone()[0]
        if not acquired:
            raise HTTPException(status_code=409, detail="This approval is already being processed")
        try:
            yield
        finally:
            connection.execute("SELECT pg_advisory_unlock(%s)", (lock_key,))


def _has_pending_human_approval(snapshot) -> bool:
    for task in getattr(snapshot, "tasks", ()):
        for pending_interrupt in getattr(task, "interrupts", ()):
            value = getattr(pending_interrupt, "value", pending_interrupt)
            if isinstance(value, dict) and value.get("type") == "human_approval":
                return True
    return False


def create_app(
    runtime_factory: Callable[[], AgentRuntime] | None = None,
    *,
    key_store: APIKeyStore | None = None,
) -> FastAPI:
    configure_telemetry()
    factory = runtime_factory or build_runtime

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = None
        app.state.agent = None
        app.state.key_store = key_store
        if os.getenv("OPENAI_API_KEY"):
            app.state.runtime = factory()
            app.state.agent = app.state.runtime.agent
            if app.state.key_store is None:
                app.state.key_store = getattr(app.state.runtime, "key_store", None)
        try:
            yield
        finally:
            if app.state.runtime is not None:
                app.state.runtime.close()

    application = FastAPI(
        title="Stateful Incident Support Agent",
        version="0.6.0",
        lifespan=lifespan,
    )
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(application)
    application.state.runtime = None
    application.state.agent = None
    application.state.key_store = key_store

    @application.get("/health")
    async def health():
        return {"status": "ok", "agent_ready": application.state.agent is not None}

    @application.post("/v1/query")
    async def query(payload: QueryRequest, tenant_id: str = Depends(authenticated_tenant)):
        if application.state.agent is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Agent runtime is not configured. "
                    "Set OPENAI_API_KEY and DATABASE_URL."
                ),
            )
        config = {"configurable": {"thread_id": f"{tenant_id}:{payload.thread_id}"}}
        state = {
            "query": payload.query,
            "tenant_id": tenant_id,
            "proposal": (
                payload.proposal.model_dump(mode="json") if payload.proposal is not None else None
            ),
            "approval": ApprovalDecision.PENDING.value,
            "action_result": None,
        }
        try:
            with tenant_checkpoint_context(tenant_id):
                with get_tracer().start_as_current_span("api.query") as span:
                    span.set_attribute(
                        "workflow.thread_id_hash",
                        hashlib.sha256(payload.thread_id.encode("utf-8")).hexdigest()[:16],
                    )
                    return await application.state.agent.ainvoke(state, config)
        except MCPToolDenied as exc:
            raise HTTPException(
                status_code=403,
                detail="Tool is not enabled for this tenant",
            ) from exc
        except IdempotencyConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except MCPToolExecutionError as exc:
            raise HTTPException(status_code=502, detail="MCP tool invocation failed") from exc
        except MCPToolsUnavailable as exc:
            raise HTTPException(status_code=503, detail="MCP tools are not configured") from exc

    @application.post("/v1/threads/{thread_id}/approval")
    async def resume_approval(
        payload: ApprovalResumeRequest,
        thread_id: str = Path(
            min_length=1,
            max_length=128,
            pattern=r"^[A-Za-z0-9._:-]+$",
        ),
        tenant_id: str = Depends(authenticated_tenant),
    ):
        runtime = application.state.runtime
        agent = application.state.agent
        if runtime is None or agent is None:
            raise HTTPException(
                status_code=503,
                detail="Agent runtime is not configured.",
            )
        pool = getattr(runtime, "pool", None)
        if pool is None:
            raise HTTPException(
                status_code=503,
                detail="Approval resume requires PostgreSQL-backed workflow locking.",
            )

        config = {"configurable": {"thread_id": f"{tenant_id}:{thread_id}"}}
        async with _approval_thread_lock(pool, config["configurable"]["thread_id"]):
            with tenant_checkpoint_context(tenant_id):
                with get_tracer().start_as_current_span("api.approval.resume") as span:
                    span.set_attribute(
                        "workflow.thread_id_hash",
                        hashlib.sha256(thread_id.encode("utf-8")).hexdigest()[:16],
                    )
                    snapshot = await agent.aget_state(config)
                    values = getattr(snapshot, "values", None) or {}
                    if values.get("tenant_id") != tenant_id:
                        # Do not reveal whether another tenant owns this checkpoint.
                        raise HTTPException(status_code=404, detail="Pending approval not found")
                    if not _has_pending_human_approval(snapshot):
                        raise HTTPException(
                            status_code=409,
                            detail="Thread has no pending human approval",
                        )

                    try:
                        return await agent.ainvoke(Command(resume=payload.decision), config)
                    except MCPToolDenied as exc:
                        raise HTTPException(
                            status_code=403,
                            detail="Tool is not enabled for this tenant",
                        ) from exc
                    except IdempotencyConflict as exc:
                        raise HTTPException(status_code=409, detail=str(exc)) from exc
                    except MCPToolExecutionError as exc:
                        raise HTTPException(
                            status_code=502, detail="MCP tool invocation failed"
                        ) from exc
                    except MCPToolsUnavailable as exc:
                        raise HTTPException(
                            status_code=503, detail="MCP tools are not configured"
                        ) from exc

    @application.post(
        "/v1/admin/tenants/{tenant_id}/keys",
        status_code=201,
        dependencies=[Depends(authenticated_admin)],
    )
    async def create_tenant_key(
        request: Request,
        tenant_id: str = Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$"),
        payload: CreateApiKeyRequest | None = None,
    ):
        data = payload or CreateApiKeyRequest()
        store = _key_store(request)
        return _run_key_op(
            lambda: store.create_key(
                tenant_id,
                label=data.label,
                ttl_seconds=data.ttl_seconds,
                actor=data.actor,
            )
        )

    @application.get(
        "/v1/admin/tenants/{tenant_id}/keys",
        dependencies=[Depends(authenticated_admin)],
    )
    async def list_tenant_keys(
        request: Request,
        tenant_id: str = Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$"),
        include_inactive: bool = True,
    ):
        store = _key_store(request)
        return {
            "tenant_id": tenant_id,
            "keys": store.list_keys(tenant_id, include_inactive=include_inactive),
        }

    @application.get(
        "/v1/admin/tenants/{tenant_id}/keys/audit",
        dependencies=[Depends(authenticated_admin)],
    )
    async def list_tenant_key_audit(
        request: Request,
        tenant_id: str = Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$"),
        key_id: str | None = Query(
            default=None,
            min_length=8,
            max_length=64,
            pattern=r"^[A-Za-z0-9_-]+$",
        ),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        store = _key_store(request)
        return {
            "tenant_id": tenant_id,
            "events": store.list_audit_events(tenant_id, key_id=key_id, limit=limit),
        }

    @application.post(
        "/v1/admin/tenants/{tenant_id}/keys/{key_id}/rotate",
        dependencies=[Depends(authenticated_admin)],
    )
    async def rotate_tenant_key(
        request: Request,
        tenant_id: str = Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$"),
        key_id: str = Path(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
        payload: RotateApiKeyRequest | None = None,
    ):
        data = payload or RotateApiKeyRequest()
        store = _key_store(request)
        return _run_key_op(
            lambda: store.rotate_key(
                tenant_id,
                key_id,
                grace_seconds=data.grace_seconds,
                ttl_seconds=data.ttl_seconds,
                label=data.label,
                reason=data.reason,
                actor=data.actor,
            )
        )

    @application.post(
        "/v1/admin/tenants/{tenant_id}/keys/{key_id}/revoke",
        dependencies=[Depends(authenticated_admin)],
    )
    async def revoke_tenant_key(
        request: Request,
        tenant_id: str = Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$"),
        key_id: str = Path(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
        payload: RevokeApiKeyRequest | None = None,
    ):
        data = payload or RevokeApiKeyRequest()
        store = _key_store(request)
        return _run_key_op(
            lambda: store.revoke_key(
                tenant_id,
                key_id,
                reason=data.reason,
                actor=data.actor,
            )
        )

    return application


app = create_app()
