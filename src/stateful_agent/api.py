from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    thread_id: str = Field(min_length=1, max_length=128)
    approval: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Inject configured retrieval/model/checkpointer adapters in deployment.
    app.state.agent = None
    yield


app = FastAPI(title="Stateful Incident Support Agent", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "agent_ready": app.state.agent is not None}


@app.post("/v1/query")
async def query(payload: QueryRequest):
    if app.state.agent is None:
        return {
            "status": "not_configured",
            "detail": "Configure retrieval, model and Postgres checkpointer adapters.",
        }
    config = {"configurable": {"thread_id": payload.thread_id}}
    return await app.state.agent.ainvoke(
        {"query": payload.query, "approval": payload.approval or "pending"},
        config,
    )
