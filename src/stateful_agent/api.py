"""FastAPI application with an explicit, testable runtime lifecycle."""
import os
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .runtime import AgentRuntime, build_runtime


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    thread_id: str = Field(min_length=1, max_length=128)
    approval: str | None = None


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
        version="0.3.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    async def health():
        ready = application.state.agent is not None
        return {"status": "ok", "agent_ready": ready}

    @application.post("/v1/query")
    async def query(payload: QueryRequest):
        if application.state.agent is None:
            raise HTTPException(
                status_code=503,
                detail="Agent runtime is not configured. Set OPENAI_API_KEY and DATABASE_URL.",
            )
        config = {"configurable": {"thread_id": payload.thread_id}}
        return await application.state.agent.ainvoke(
            {"query": payload.query, "approval": payload.approval or "pending"},
            config,
        )

    return application


app = create_app()
