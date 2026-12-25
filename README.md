# Stateful-Agent

A software incident triage and codebase support agent using hybrid retrieval and resumable, approval-gated workflows.

## What's implemented

- Reciprocal Rank Fusion for merging independent retrieval rankings.
- Concrete BM25 corpus search using `rank-bm25`.
- PostgreSQL pgvector cosine retrieval adapter.
- BGE small embedding and BGE cross-encoder reranker adapters.
- LangGraph workflow foundation and fail-closed approval primitive.
- FastAPI service scaffold, Postgres/pgvector schema and Redis/Postgres Compose services.
- Fifty golden queries and deterministic retrieval smoke checks.

The model adapters download their Hugging Face weights on first initialization. PostgreSQL adapters expect the schema in `infra/init.sql` and a connection factory returning psycopg connections.

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

The API health endpoint is available at `GET /health`. The agent is not marked ready until the application wiring supplies model, retrieval, tool registry and Postgres checkpointer instances.

## Local retrieval usage

```python
from psycopg import connect
from sentence_transformers import CrossEncoder, SentenceTransformer
from stateful_agent.retrieval import HybridRetriever
from stateful_agent.retrieval_backends import (
    BGEEncoder, BGEReranker, PostgresBM25Retriever, PostgresVectorRetriever,
)

def connection_factory():
    return connect("postgresql://agent:agent@localhost:5432/agent")

encoder = BGEEncoder("BAAI/bge-small-en-v1.5")
retriever = HybridRetriever(
    dense=PostgresVectorRetriever(connection_factory, encoder),
    lexical=PostgresBM25Retriever(connection_factory),
    reranker=BGEReranker("BAAI/bge-reranker-base"),
)
hits = retriever.search("E_CONN_RESET upstream proxy failure")
for hit in hits:
    print(hit.source, hit.id, hit.score, hit.text)
```

## Checks

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
python scripts/evaluate.py
```

## Evaluation status

The 50-case golden dataset covers exact identifiers, unanswerable prompts, multi-hop queries and approval-sensitive actions. Current automated checks validate dataset integrity and deterministic RRF/BM25 behavior. Provider-backed context recall, faithfulness, tool-selection accuracy, p95 latency and ablation results are not yet measured; no synthetic benchmark figures are presented as results.

## Next engineering increments

- Wire the adapters into FastAPI and initialize a pooled PostgresSaver.
- Add ingestion CLI and incremental document refresh.
- Add Redis semantic cache with tenant/model/version-aware keys.
- Integrate MCP tools with authorization, idempotency and audit records.
- Add OpenTelemetry spans and model token/cost instrumentation.
- Run RAGAS/DeepEval evaluations against a labeled retrieval corpus.
