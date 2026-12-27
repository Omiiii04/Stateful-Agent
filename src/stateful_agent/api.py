"""FastAPI application with authenticated tenant-scoped requests."""

import hashlib
import os
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Path
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field

from .guardrails import ActionProposal, ApprovalDecision
from .mcp_tools import (
    IdempotencyConflict,
    MCPToolDenied,
    MCPToolExecutionError,
    MCPToolsUnavailable,
)
from .runtime import AgentRuntime, build_runtime
from .tenancy import authenticated_tenant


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


def create_app(runtime_factory: Callable[[], AgentRuntime] | None = None) -> FastAPI:
    factory = runtime_factory or build_runtime

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = None
        app.state.agent = None
        if os.getenv("OPENAI_API_KEY"):
            app.state.runtime = factory()
            app.state.agent = app.state.runtime.agent
        try:
            yield
        finally:
            if app.state.runtime is not None:
                app.state.runtime.close()

    application = FastAPI(
        title="Stateful Incident Support Agent",
        version="0.5.0",
        lifespan=lifespan,
    )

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
            snapshot = await agent.aget_state(config)
            values = getattr(snapshot, "values", None) or {}
            if values.get("tenant_id") != tenant_id:
                # Do not reveal whether another tenant owns this checkpoint.
                raise HTTPException(status_code=404, detail="Pending approval not found")
            if not _has_pending_human_approval(snapshot):
                raise HTTPException(status_code=409, detail="Thread has no pending human approval")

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
                raise HTTPException(status_code=502, detail="MCP tool invocation failed") from exc
            except MCPToolsUnavailable as exc:
                raise HTTPException(status_code=503, detail="MCP tools are not configured") from exc

    return application


app = create_app()
