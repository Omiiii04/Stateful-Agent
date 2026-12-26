# Stateful-Agent

A software incident triage and codebase support agent using hybrid retrieval and resumable, approval-gated workflows.

## Implemented

- Reciprocal Rank Fusion, PostgreSQL pgvector retrieval, BM25 lexical retrieval and BGE cross-encoder reranking.
- LangGraph workflow with a fail-closed approval primitive.
- FastAPI runtime assembly with a bounded psycopg connection pool and PostgreSQL-backed LangGraph checkpointing.
- Evidence-grounded OpenAI answer generation; retrieved content is treated as untrusted data.
- Runtime startup is conditional on `OPENAI_API_KEY`; `/health` reports readiness and `/v1/query` returns HTTP 503 when the runtime is not configured.
- No mutating MCP tools are registered by default. A tool registry must be explicitly integrated before actions can execute.

The embedding and reranker models download Hugging Face weights on first initialization. PostgreSQL adapters expect the schema in `infra/init.sql`.

## Quick start

```bash
cp .env.example .env
# Set OPENAI_API_KEY in .env
docker compose up --build
```

- Health: `GET http://localhost:8000/health`
- Query: `POST http://localhost:8000/v1/query` with `{"query":"Why is the API returning E_CONN_RESET?","thread_id":"incident-001"}`

The API initializes the PostgreSQL connection pool and `PostgresSaver` during application startup, runs the checkpointer schema setup, and closes the OpenAI client and pool during shutdown. If `OPENAI_API_KEY` is absent, the API remains available but unready; query requests return 503.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection string | required at runtime |
| `OPENAI_API_KEY` | Answer generation credential | required to enable runtime |
| `ANSWER_MODEL` | OpenAI chat model | `gpt-4o-mini` |
| `EMBEDDING_MODEL` | Sentence-transformers embedding model | `BAAI/bge-small-en-v1.5` |
| `RERANKER_MODEL` | Cross-encoder reranker | `BAAI/bge-reranker-base` |
| `RETRIEVAL_TOP_K` | Candidate count before reranking | `20` |
| `RERANK_TOP_K` | Final evidence count | `5` |

## Checks

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
python scripts/evaluate.py
```

## Evaluation status

The 50-case golden dataset covers exact identifiers, unanswerable prompts, multi-hop queries and approval-sensitive actions. Current automated checks validate dataset integrity and deterministic RRF/BM25 behavior. Provider-backed context recall, faithfulness, tool-selection accuracy, p95 latency and ablation results are not yet measured; no synthetic benchmark figures are presented as results.

## Remaining production work

- Add document ingestion and incremental refresh.
- Enforce tenant identity and authorization in retrieval queries.
- Add Redis semantic cache with tenant/model/version-aware keys.
- Integrate MCP tools with authorization, idempotency and audit records.
- Expose a secure approval-resume endpoint for interrupted workflows.
- Add OpenTelemetry spans and model token/cost instrumentation.
- Run RAGAS/DeepEval evaluations against a labeled retrieval corpus.
