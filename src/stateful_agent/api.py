"""FastAPI application with authenticated tenant-scoped requests."""
import os
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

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
    query: str = Field(min_length=3, max_length=4000)
    thread_id: str = Field(min_length=1, max_length=128)
    approval: ApprovalDecision = ApprovalDecision.PENDING
    proposal: ActionProposal | None = None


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
        version="0.4.0",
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
        if (
            payload.proposal is not None
            and payload.proposal.requires_approval
            and payload.approval is ApprovalDecision.PENDING
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "This action requires explicit approval. Submit approval='approved' "
                    "with the same proposal and idempotency_key."
                ),
            )
        config = {"configurable": {"thread_id": f"{tenant_id}:{payload.thread_id}"}}
        state = {
            "query": payload.query,
            "approval": payload.approval.value,
            "tenant_id": tenant_id,
        }
        if payload.proposal is not None:
            state["proposal"] = payload.proposal.model_dump(mode="json")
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

    return application


app = create_app()
