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
- Optional MCP Streamable HTTP client with global and per-tenant tool allowlists, explicit approval, idempotency reservations and an RLS-protected audit log.

The embedding and reranker models download Hugging Face weights on first initialization. PostgreSQL adapters expect the schema in `infra/init.sql`.

## Quick start

```bash
cp .env.example .env
# Set OPENAI_API_KEY, POSTGRES_ADMIN_PASSWORD and APP_DB_PASSWORD in .env
docker compose up --build
```

- Health: `GET http://localhost:8000/health`
- Query: `POST http://localhost:8000/v1/query` with `{"query":"Why is the API returning E_CONN_RESET?","thread_id":"incident-001"}`

## Document ingestion

Place source material in a directory and run the ingestion CLI from the project environment:

```bash
pip install -e .
export DATABASE_URL="postgresql://agent_app:<APP_DB_PASSWORD>@localhost:5432/agent"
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
| `MCP_SERVER_URL` | Optional MCP Streamable HTTP endpoint | disabled |
| `MCP_ALLOWED_TOOLS` | Comma-separated global tool allowlist | empty |
| `MCP_TENANT_TOOL_ALLOWLIST` | JSON mapping tenant IDs to allowed tools | `{}` |
| `MCP_TENANT_AUTH_TOKENS` | JSON mapping tenant IDs to remote MCP bearer tokens | empty |
| `MCP_READ_TIMEOUT_SECONDS` | MCP call timeout | `30` |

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

Set TENANT_API_KEYS to a JSON object mapping long random bearer API keys to tenant IDs. The API derives tenant identity from the bearer key, namespaces checkpoint thread IDs, and applies mandatory tenant metadata filters to dense and lexical retrieval. Document ingestion requires --tenant-id; re-ingestion of legacy sources is required because untagged legacy documents are intentionally not visible to tenant retrieval. See .env.example for configuration. PostgreSQL Row-Level Security (RLS) protects documents, ingestion-source metadata and tenant index generations. The API connects as a dedicated non-superuser, non-BYPASSRLS role; each database transaction sets a validated tenant context with SET LOCAL semantics, so pooled connections do not retain tenant state. RLS protects against accidental unscoped SQL and blocks rows or writes without the matching context. The custom tenant GUC is still set by trusted application code, so a party holding the shared database credential and arbitrary SQL access could choose another tenant context; stronger isolation against a compromised application credential requires per-tenant database identities or a trusted database-side identity mechanism. LangGraph checkpoint rows remain isolated by tenant-prefixed thread IDs rather than these document-table policies. Redis cache namespaces include tenant identity, embedding/reranker models, retrieval limits and a per-tenant index generation. Successful ingestion and pruning increment that generation transactionally, preventing old evidence from being reused after the document index changes. Cache outages fail open: retrieval proceeds without caching.

## Remaining production work

- Add managed API-key rotation and an auditable key lifecycle.
- Add tenant isolation policies for LangGraph checkpoints if checkpoint storage is moved into shared tenant-aware tables.
- Add OpenTelemetry spans and model token/cost instrumentation.
- Add OCR for scanned PDFs and richer ingestion observability.
- Run RAGAS/DeepEval evaluations against a labeled retrieval corpus.


### PostgreSQL role and RLS setup

For a fresh Docker volume, set unique values for `POSTGRES_ADMIN_PASSWORD` and `APP_DB_PASSWORD` in `.env`. The PostgreSQL entrypoint creates a bootstrap administrator, creates the restricted `agent_app` login, creates the application schema, and applies the RLS migration. The API and ingestion CLI use the `agent_app` URL from `DATABASE_URL`; do not run the API as the bootstrap administrator. The Compose API service receives only its required runtime variables, not the PostgreSQL bootstrap or app-role passwords as separate environment variables.

For an existing database volume, initialization scripts do not run again automatically. Apply the role bootstrap and RLS migration manually as a database administrator before switching the API to the `agent_app` URL. Substitute the bootstrap administrator that owns the existing volume:

```bash
docker compose exec -e POSTGRES_USER=agent postgres \
  bash /docker-entrypoint-initdb.d/001-create-app-role.sh
docker compose exec postgres psql -U agent -d agent \
  -f /docker-entrypoint-initdb.d/003-tenant-rls.sql
```

The integration suite starts a real pgvector/PostgreSQL service in GitHub Actions and verifies that the restricted application role cannot read or write another tenant's rows, including when a query omits an explicit tenant predicate.


## Authorized MCP tool execution

MCP execution is disabled by default. To enable it, configure the endpoint, allowlists and tenant tokens:

```dotenv
MCP_SERVER_URL=https://mcp.internal.example/mcp
MCP_ALLOWED_TOOLS=create_ticket,query_incident,restart_service
MCP_TENANT_TOOL_ALLOWLIST={"tenant_demo":["create_ticket","query_incident"]}
MCP_TENANT_AUTH_TOKENS={"tenant_demo":"replace-with-tenant-scoped-bearer-token"}
MCP_READ_TIMEOUT_SECONDS=30
```

A tool must be present in both the global allowlist and the authenticated tenant's allowlist. Tenant IDs come from the bearer API-key mapping, never from the request body. Tools outside either allowlist are denied before contacting the MCP server.

An action proposal must contain a unique `idempotency_key`. Every tool proposal requires explicit approval through the approval-resume endpoint below. Submit the proposal in `POST /v1/query`; the graph pauses before calling the remote tool:

```json
{
  "query": "Create an incident ticket for this outage",
  "thread_id": "incident-2026-001",
  "proposal": {
    "tool_name": "create_ticket",
    "arguments": {"title": "API outage", "severity": "SEV2"},
    "rationale": "Create a tracked incident for the confirmed outage.",
    "idempotency_key": "incident-2026-001-create-01",
    "requires_approval": true
  }
}
```

The idempotency reservation is committed before the remote call. Replays with the same tenant, key and arguments return the stored result without repeating the MCP call. Reusing the key with different arguments is rejected. Failed or ambiguous calls are not automatically retried; reconcile the remote outcome before manually changing the audit row. Audit records store an argument hash and bounded result, not raw tool arguments.

The audit table is tenant-scoped with PostgreSQL RLS. MCP server authentication and authorization must also be configured at the MCP server boundary; the registry sends a tenant-specific bearer token to the remote MCP server, while local allowlists remain an additional application control. Every action proposal must be approved through the separate approval-resume endpoint. The agent does not yet autonomously select tools from model-generated function calls; proposals are explicitly supplied by the authenticated API caller in this phase.

## Human approval workflow

A new query cannot submit an approval decision. The API rejects unknown request fields, including an attempted `approval: "approved"`. When a graph interrupts for a human decision, resume the same tenant-owned thread with:

```http
POST /v1/threads/{thread_id}/approval
Authorization: Bearer <tenant-api-key>
Content-Type: application/json

{"decision":"approved"}
```

Use `"rejected"` to deny the proposed action. The server derives the tenant from the bearer API key, checks the stored checkpoint tenant and pending interrupt type, and resumes with LangGraph `Command(resume=...)`. A PostgreSQL advisory lock serializes concurrent decisions for one tenant/thread across API workers. Requests for another tenant's checkpoint return 404; threads without a pending approval return 409. Completed or rejected actions clear the proposal and approval value from persisted state so the prior decision cannot be reused on a later query.
