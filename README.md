# Stateful-Agent

A software incident triage and codebase support agent using hybrid retrieval and resumable, approval-gated workflows.

## Implemented

- Reciprocal Rank Fusion, PostgreSQL pgvector retrieval, BM25 lexical retrieval and BGE cross-encoder reranking.
- LangGraph workflow with a fail-closed approval primitive.
- FastAPI runtime assembly with a bounded psycopg connection pool and PostgreSQL-backed LangGraph checkpointing.
- Evidence-grounded OpenAI answer generation; retrieved content is treated as untrusted data.
- Document ingestion for Markdown, PDF and DOCX with deterministic chunk IDs, content hashing and incremental re-indexing.
- Atomic per-source replacement, embedding-model/chunker version tracking, and deletion pruning scoped to the ingestion root.
- Tenant-scoped Redis semantic cache for reranked evidence, with conservative cosine matching, bounded entries, TTLs and index-generation invalidation.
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

## Document ingestion

Place source material in a directory and run the ingestion CLI from the project environment:

```bash
pip install -e .
export DATABASE_URL="postgresql://agent:agent@localhost:5432/agent"
python scripts/ingest.py ./knowledge
```

Supported formats are Markdown (`.md`, `.markdown`), PDF (`.pdf`) and Word (`.docx`). The default chunk size is 1,200 characters with 180 characters of overlap; files larger than 20 MiB are rejected. PDF ingestion extracts embedded text only; scanned PDFs require a future OCR stage.

The first run embeds and indexes each source. Later runs skip unchanged files using SHA-256, embedding-model and chunker-version fingerprints. Changed sources are replaced transactionally, so a failed re-index does not discard the previous version. Deleted sources are pruned only within the supplied root directory. Use `--no-prune` when the directory is a partial batch, and `--force` to re-embed unchanged sources.

Useful options:

```bash
python scripts/ingest.py ./knowledge --chunk-size 1000 --overlap 150
python scripts/ingest.py ./knowledge --force
python scripts/ingest.py ./knowledge --no-prune
```

The CLI prints per-file status and a final summary. It returns a non-zero exit code if any source fails; in that case automatic deletion pruning is skipped to avoid treating a partial scan as intentional deletion.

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
| `REDIS_URL` | Redis cache endpoint; omit to disable caching | optional |
| `CACHE_TTL_SECONDS` | Semantic cache entry lifetime | `300` |
| `CACHE_SIMILARITY_THRESHOLD` | Minimum cosine similarity for a cache hit | `0.985` |
| `CACHE_MAX_ENTRIES` | Maximum recent query embeddings per tenant/configuration | `128` |

## Checks

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
python scripts/evaluate.py
```

## Evaluation status

The 50-case golden dataset covers exact identifiers, unanswerable prompts, multi-hop queries and approval-sensitive actions. Current automated checks validate dataset integrity and deterministic RRF/BM25 behavior. Provider-backed context recall, faithfulness, tool-selection accuracy, p95 latency and ablation results are not yet measured; no synthetic benchmark figures are presented as results.

## Tenant isolation in this branch

Set TENANT_API_KEYS to a JSON object mapping long random bearer API keys to tenant IDs. The API derives tenant identity from the bearer key, namespaces checkpoint thread IDs, and applies mandatory tenant metadata filters to dense and lexical retrieval. Document ingestion requires --tenant-id; re-ingestion of legacy sources is required because untagged legacy documents are intentionally not visible to tenant retrieval. See .env.example for configuration. The current implementation is application-layer isolation only; PostgreSQL RLS, managed key rotation, audit logging, and real-PostgreSQL integration tests remain required before hardened multi-tenant production use. Redis cache namespaces include tenant identity, embedding/reranker models, retrieval limits and a per-tenant index generation. Successful ingestion and pruning increment that generation transactionally, preventing old evidence from being reused after the document index changes. Cache outages fail open: retrieval proceeds without caching.

## Remaining production work

- Enforce tenant identity and authorization in retrieval queries.
- Add PostgreSQL row-level security and real-PostgreSQL tenant-isolation integration tests.
- Integrate MCP tools with authorization, idempotency and audit records.
- Expose a secure approval-resume endpoint for interrupted workflows.
- Add OpenTelemetry spans and model token/cost instrumentation.
- Add OCR for scanned PDFs and richer ingestion observability.
- Run RAGAS/DeepEval evaluations against a labeled retrieval corpus.
