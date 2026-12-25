# Stateful-Agent

A production-oriented software incident triage and codebase support agent using hybrid retrieval and resumable, approval-gated workflows.

> This PR establishes the foundation: RRF fusion, retrieval/reranker contracts, LangGraph orchestration, a fail-closed approval gate, FastAPI endpoints, Postgres/pgvector + Redis infrastructure, unit tests and a 50-case CI smoke dataset. Concrete retrieval adapters, live model wiring, MCP servers, Redis caching and judge-based evaluations remain explicit follow-up work; they are not represented as complete.

## Architecture

```mermaid
flowchart TD
 U[Client] --> API[FastAPI] --> CACHE[Redis cache]
 CACHE --> G[LangGraph]
 G --> HY[Hybrid retrieval]
 HY --> D[Dense search]
 HY --> B[BM25]
 D --> RRF[RRF fusion]
 B --> RRF
 RRF --> CE[Cross encoder]
 CE --> G
 G <--> PG[(PostgreSQL checkpoint)]
 G --> HITL{Human approval}
 HITL -->|approved| MCP[MCP tool registry]
 HITL -->|rejected| STOP[Stop safely]
 API --> OTEL[OpenTelemetry]
```

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

Health: `GET http://localhost:8000/health`. The API intentionally reports `agent_ready=false` until retrieval, model and Postgres checkpointer adapters are configured.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
pytest -q
python scripts/evaluate.py
uvicorn stateful_agent.api:app --reload
```

## Engineering layers and verification

| Layer | Failure mode addressed | Current verification |
|---|---|---|
| Dense + BM25 | Semantic paraphrases and exact IDs/error codes | Retriever contracts |
| RRF | Incomparable raw-score scales | Deterministic RRF tests |
| Cross-encoder | Noisy candidate ordering | Reranker interface |
| LangGraph + Postgres | Lost state across multi-step tasks | Checkpointer injection point |
| Human approval | Unintended state changes | Fail-closed approval tests |
| Golden set + CI | Regressions | 50-case integrity + RRF smoke check |
| Redis | Repeated query latency/cost | Compose service only; adapter pending |
| OpenTelemetry | Per-step latency/token visibility | Dependencies only; instrumentation pending |

## Evaluation

`data/golden_queries.jsonl` includes 50 incident queries covering exact identifiers, unanswerable prompts, multi-hop questions and approval-sensitive actions. Current CI validates dataset integrity and deterministic retrieval behavior. It does **not** yet calculate model-based context recall, faithfulness, tool-selection accuracy or latency. Add provider-backed RAGAS/DeepEval metrics with pinned model versions before making them merge gates.

## Ablation report

Never publish illustrative values as measured results. Fill this table after running every configuration against the same labeled corpus, models, hardware and query set.

| Configuration | Recall@5 | MRR@5 | p95 latency |
|---|---:|---:|---:|
| Baseline chunking | TBD | TBD | TBD |
| Dense only | TBD | TBD | TBD |
| BM25 only | TBD | TBD | TBD |
| Dense + BM25 + RRF | TBD | TBD | TBD |
| Hybrid + reranker | TBD | TBD | TBD |
| Hybrid + reranker + cache | TBD | TBD | TBD |

## Remaining production work

- [ ] Implement Postgres document ingestion and dense/BM25 adapters.
- [ ] Wire BGE embeddings and reranker behind the defined interfaces.
- [ ] Configure PostgresSaver lifecycle and graph resume/approval API.
- [ ] Add MCP tool discovery, scoped credentials, idempotency and audit logs.
- [ ] Implement Redis semantic cache with tenant/model/version-aware keys.
- [ ] Add OpenTelemetry spans, token accounting and p50/p95 dashboards.
- [ ] Add RAGAS/DeepEval judge metrics and threshold-based PR gates.
- [ ] Add integration tests against disposable Postgres and Redis services.

## Security

Never commit `.env`. Separate read-only and mutating tools, require explicit approval for every state-changing action, validate tool arguments, use least-privilege credentials, and treat retrieved documents/tool output as untrusted input.
