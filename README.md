<div align="center">

---

<a id="overview"></a>

## 🧭 Overview & Key Features

**Stateful-Agent** is built for SRE, platform, and engineering support teams that need evidence-grounded incident triage over runbooks and technical docs without cross-tenant data leakage or unapproved side effects. Requests authenticate per tenant via bearer API keys, query a tenant-isolated hybrid retrieval pipeline backed by PostgreSQL (`pgvector` + BM25) and Redis, and pause any proposed MCP tool action behind a fail-closed human approval workflow.

- 🔍 **Hybrid Retrieval & Cross-Encoder Reranking**: Fuses `BAAI/bge-small-en-v1.5` dense vector search (`VECTOR(384)`) and `rank_bm25` lexical search (`[a-z0-9_./:-]+` tokenizer preserving codes like `E_CONN_RESET`) with Reciprocal Rank Fusion (`k=60`), then reranks with `BAAI/bge-reranker-base`.
- 🔒 **Multi-Tenant Isolation & PostgreSQL RLS**: Resolves `tenant_id` from `TENANT_API_KEYS` (`hmac.compare_digest`), namespaces LangGraph thread IDs (`{tenant_id}:{thread_id}`), and runs queries as the restricted `agent_app` (`NOBYPASSRLS`) role with `SET LOCAL app.tenant_id`.
- ⚡ **Generation-Aware Redis Semantic Cache**: Caches reranked `Candidate` evidence per tenant, model configuration, and `tenant_index_state.generation` (`0.985` cosine threshold, `300s` TTL, `128` max entries); fails open on Redis outages and invalidates on document writes.
- ⏸️ **Fail-Closed Human Approval Gate**: LangGraph `interrupt({"type": "human_approval", ...})` suspends proposed tool actions; `/v1/threads/{thread_id}/approval` serializes resumes via `pg_try_advisory_lock`, returns `404` for cross-tenant checkpoints, and clears proposal state after completion or rejection.
- 🛡️ **Allowlisted & Idempotent MCP Execution**: Enforces `MCP_ALLOWED_TOOLS` ∩ `MCP_TENANT_TOOL_ALLOWLIST`, HTTPS-only endpoints outside loopback, distinct per-tenant bearer tokens, SHA-256 argument hashing, `128 KiB` result bounding, and durable `mcp_tool_audit` rows without blind retries.
- 📄 **Incremental Document Ingestion**: Indexes `.md`, `.markdown`, `.pdf` (embedded text), and `.docx` files up to `20 MiB` (`1,200`-char chunks, `180`-char overlap), skips unchanged files via SHA-256 + model/chunker fingerprints, and atomically replaces or prunes sources per root.
- 🧠 **Untrusted-Evidence Grounding**: Uses `temperature=0` OpenAI completions instructed to cite evidence IDs, treat retrieved chunks as untrusted data rather than instructions, and return `"Insufficient evidence; provide relevant logs or documentation."` when no hits match.

---

<a id="demo"></a>

## API Preview


| Preview                              | Asset Path                          | Description                                                                         |
| :----------------------------------- | :---------------------------------- | :---------------------------------------------------------------------------------- |
| **End-to-End Triage Flow**     | `docs/assets/workflow-demo.gif`   | `TODO`: Terminal recording showing ingestion, `/v1/query`, and approval resume  |
| **Grounded Query Output**      | `docs/assets/query-response.png`  | `TODO`: Screenshot of cited incident evidence returned by `POST /v1/query`      |
| **Approval Interrupt & Audit** | `docs/assets/approval-resume.png` | `TODO`: Screenshot of `/v1/threads/{thread_id}/approval` resuming an MCP action |

<details>
<summary>Illustrative API state returned by POST /v1/query (derived from AgentState)</summary>

```json
{
  "query": "Why is the API returning E_CONN_RESET?",
  "tenant_id": "tenant_demo",
  "evidence": [
    {
      "id": "e3b0c44298fc1c14...",
      "text": "Upstream gateway reset connections after keepalive timeout mismatch...",
      "source": "runbooks/gateway-errors.md",
      "score": 0.9142
    }
  ],
  "answer": "Upstream keepalive timeout mismatches trigger E_CONN_RESET [runbooks/gateway-errors.md | e3b0c44298fc1c14...].",
  "proposal": null,
  "approval": "pending",
  "action_result": null,
  "status": "answered"
}
```

</details>

---

<a id="architecture"></a>

## 🏗️ Architecture & Tech Stack

```mermaid
flowchart TD
    Client["Client (Bearer API Key)"] --> API["FastAPI Service (:8000)"]
    API --> Auth["Bearer Auth -> tenant_id (tenancy.py)"]
    Auth --> Graph["LangGraph StateGraph (PostgresSaver)"]
    Graph --> Cache{"Redis Semantic Cache (Optional)"}
    Cache -- "Hit (>= 0.985 cosine)" --> Respond["OpenAI Answerer (Evidence-Grounded)"]
    Cache -- "Miss / Disabled" --> Dense["pgvector Search (384-d, RLS)"]
    Cache -- "Miss / Disabled" --> Lexical["BM25 Search (PostgreSQL RLS)"]
    Dense --> RRF["Reciprocal Rank Fusion (k=60)"]
    Lexical --> RRF
    RRF --> Rerank["BGE Cross-Encoder Reranker"]
    Rerank --> Respond
    Respond -- "No ActionProposal" --> Out(["Return Query Response"])
    Respond -- "ActionProposal Present" --> Gate["Approval Gate (LangGraph Interrupt)"]
    Gate -- "Approved via /v1/threads/thread_id/approval" --> Lock["PostgreSQL Advisory Lock"]
    Lock --> MCP["MCPToolRegistry (Allowlist + Audit Table)"]
    MCP --> Remote["External MCP Streamable HTTP Server"]
    Remote --> Out
    Gate -- "Rejected" --> Cleared(["Clear Proposal & Return rejected"])
```

| Layer                         | Technology                                                  | Role in Repository                                                              |
| :---------------------------- | :---------------------------------------------------------- | :------------------------------------------------------------------------------ |
| **API & Validation**    | `FastAPI >=0.115`, `Uvicorn`, `Pydantic >=2.8`        | HTTP lifecycle, strict request schemas (`extra="forbid"`), bearer auth        |
| **Workflow & State**    | `LangGraph >=0.2`, `langgraph-checkpoint-postgres`      | Stateful graph orchestration, checkpoint persistence, human-approval interrupts |
| **Embeddings & Rerank** | `sentence-transformers`, `FlagEmbedding`, `rank-bm25` | `BAAI/bge-small-en-v1.5` embeddings, `BAAI/bge-reranker-base`, BM25 scoring |
| **LLM Generation**      | `openai >=1.50`                                           | Evidence-cited completion (`gpt-4o-mini` default, `temperature=0`)          |
| **Database & Cache**    | `PostgreSQL 16 (pgvector)`, `psycopg 3`, `Redis 7`    | Vector + JSONB storage, RLS isolation, advisory locks, semantic cache           |
| **Tooling & Parsers**   | `mcp >=2`, `pypdf >=5`, `python-docx >=1.1`           | Streamable HTTP MCP client, PDF/DOCX/Markdown extraction                        |

---

<a id="quickstart"></a>

## 🚀 Quickstart

### Prerequisites

- **Docker** and **Docker Compose** (for PostgreSQL 16 + `pgvector`, Redis 7, and containerized API)
- **OpenAI API key** (`OPENAI_API_KEY`; without it, `/health` reports `agent_ready: false` and `/v1/query` returns `503`)
- **Python `>=3.11`** (for running the ingestion CLI, evaluation smoke script, or tests locally)

> [!NOTE]
> The first runtime or ingestion initialization downloads `BAAI/bge-small-en-v1.5` and `BAAI/bge-reranker-base` weights from Hugging Face. Ensure `TENANT_API_KEYS` maps keys of at least **24 characters** to alphanumeric/`_`/`-` tenant IDs.

### 1. Start the Stack with Docker Compose

```bash
git clone https://github.com/Omiiii04/Stateful-Agent.git
cd Stateful-Agent
cp .env.example .env
# Edit .env to set OPENAI_API_KEY, POSTGRES_ADMIN_PASSWORD, APP_DB_PASSWORD, and TENANT_API_KEYS
docker compose up --build
```

Verify the API is ready:

```bash
curl http://localhost:8000/health
```

### 2. Local Python Environment (Ingestion, Tests & Dev)

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

---

<a id="usage"></a>

## 💻 Usage Examples

### 1. Ingest Tenant Documentation

Supported formats are `.md`, `.markdown`, `.pdf` (embedded text plus bounded Tesseract OCR for sparse/scanned pages; encrypted PDFs are rejected), and `.docx` (paragraphs and tables) up to `20 MiB`. Symlinks and files outside the root directory are skipped/rejected. OCR is controlled by `OCR_ENABLED`, `OCR_LANGUAGE`, `OCR_DPI`, `OCR_MIN_TEXT_CHARS`, `OCR_MAX_PAGES`, and `PDF_MAX_PAGES`; the Docker image installs Tesseract.

```bash
export DATABASE_URL="postgresql://agent_app:<APP_DB_PASSWORD>@localhost:5432/agent"
python scripts/ingest.py ./knowledge --tenant-id tenant_demo
```

Common ingestion flags:

```bash
python scripts/ingest.py ./knowledge --tenant-id tenant_demo --chunk-size 1000 --overlap 150
python scripts/ingest.py ./knowledge --tenant-id tenant_demo --force      # Re-embed unchanged files
python scripts/ingest.py ./knowledge --tenant-id tenant_demo --no-prune   # Keep sources missing from partial batch
```

If any file fails to ingest, the CLI exits with code `1` and automatically skips deletion pruning so partial failures never drop indexed sources.

### 2. Query the Support Agent

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Authorization: Bearer <TENANT_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Why is the API returning E_CONN_RESET?",
    "thread_id": "incident-001"
  }'
```

### 3. Propose an MCP Tool Action & Resume Approval

MCP execution is disabled unless `MCP_SERVER_URL` is configured. Submit a proposal on `POST /v1/query` (`requires_approval` must be `true`, and `idempotency_key` must be `16-128` safe characters). The graph interrupts before invoking the remote MCP tool:

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Authorization: Bearer <TENANT_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Create an incident ticket for this outage",
    "thread_id": "incident-2026-001",
    "proposal": {
      "tool_name": "create_ticket",
      "arguments": {"title": "API outage", "severity": "SEV2"},
      "rationale": "Create a tracked incident for the confirmed outage.",
      "idempotency_key": "incident-2026-001-create-01",
      "requires_approval": true
    }
  }'
```

Approve or reject the interrupted thread via the dedicated approval endpoint (`POST /v1/query` rejects an inline `approval` field with `422`):

```bash
curl -X POST http://localhost:8000/v1/threads/incident-2026-001/approval \
  -H "Authorization: Bearer <TENANT_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"decision": "approved"}'
```

> [!IMPORTANT]
> Replays with the same `(tenant_id, idempotency_key, tool_name, arguments)` return the cached `mcp_tool_audit` result without repeating the remote call. Reusing a key with different arguments returns `409`, and failed/pending calls are never automatically retried.

---

<a id="configuration"></a>

## ⚙️ Configuration & Environment Variables

| Variable                       |    Required    | Default                     | Description                                                                      |
| :----------------------------- | :------------: | :-------------------------- | :------------------------------------------------------------------------------- |
| `DATABASE_URL`               |      Yes      | —                          | PostgreSQL DSN (use the restricted `agent_app` role at runtime/ingestion)      |
| `OPENAI_API_KEY`             |    Runtime    | —                          | OpenAI key; if unset, API boots with `agent_ready: false` (`503` on queries) |
| `ADMIN_API_KEY`              |  Key Admin    | —                          | Optional admin bearer key (`>=24` chars) for `/v1/admin/tenants/{id}/keys`   |
| `TENANT_API_KEYS`            |    API Auth    | `{}`                      | JSON object `{bearer_key: tenant_id}`; keys must be `>=24` characters        |
| `ANSWER_MODEL`               |       No       | `gpt-4o-mini`             | OpenAI chat model used for grounded answers                                      |
| `EMBEDDING_MODEL`            |       No       | `BAAI/bge-small-en-v1.5`  | Sentence-Transformers model (must output 384-d vectors for `VECTOR(384)`)      |
| `RERANKER_MODEL`             |       No       | `BAAI/bge-reranker-base`  | Cross-encoder reranker model                                                     |
| `RETRIEVAL_TOP_K`            |       No       | `20`                      | Dense/lexical candidate count prior to RRF and reranking                         |
| `RERANK_TOP_K`               |       No       | `5`                       | Final evidence chunks passed to answer generation                                |
| `REDIS_URL`                  |       No       | disabled                    | Redis endpoint for semantic cache; omit to disable caching                       |
| `CACHE_TTL_SECONDS`          |       No       | `300`                     | Semantic cache TTL in seconds                                                    |
| `CACHE_SIMILARITY_THRESHOLD` |       No       | `0.985`                   | Minimum cosine similarity (`0.0–1.0`) for a cache hit                         |
| `CACHE_MAX_ENTRIES`          |       No       | `128`                     | Max cached query vectors tracked per tenant/config namespace                     |
| `MCP_SERVER_URL`             |       No       | disabled                    | Streamable HTTP MCP server URL (`https://` required except loopback)           |
| `MCP_ALLOWED_TOOLS`          |   If MCP on   | `""`                      | Comma-separated global allowlist of permitted MCP tool names                     |
| `MCP_TENANT_TOOL_ALLOWLIST`  |   If MCP on   | `{}`                      | JSON mapping `{tenant_id: [tool_names]}` (subset of `MCP_ALLOWED_TOOLS`)     |
| `MCP_TENANT_AUTH_TOKENS`     |   If MCP on   | `{}`                      | JSON mapping `{tenant_id: bearer_token}` (each tenant token must be unique)    |
| `MCP_READ_TIMEOUT_SECONDS`   |       No       | `30`                      | Timeout in seconds for remote MCP tool calls                                     |
| `POSTGRES_ADMIN_PASSWORD`    |    Compose    | `dev-only-admin-password` | Bootstrap `agent_admin` password used by `docker-compose.yml`                |
| `APP_DB_PASSWORD`            |    Compose    | `dev-only-agent-password` | Password provisioned for `agent_app` in `infra/001-create-app-role.sh`       |
| `APP_ENV`                    |       No       | `development`             | Environment label present in `.env.example`                                    |
| `TEST_DATABASE_URL`          | CI / RLS tests | —                          | Admin PostgreSQL DSN for `tests/test_postgres_rls.py` (skipped when unset)     |

<details>
<summary>Sample .env configuration (.env.example + optional MCP variables)</summary>

```dotenv
APP_ENV=development
POSTGRES_ADMIN_PASSWORD=replace-with-admin-password
APP_DB_PASSWORD=replace-with-long-random-app-password
DATABASE_URL=postgresql://agent_app:replace-with-long-random-app-password@localhost:5432/agent
REDIS_URL=redis://localhost:6379/0
OPENAI_API_KEY=
TENANT_API_KEYS={"replace-with-at-least-24-random-characters":"tenant_demo"}
ANSWER_MODEL=gpt-4o-mini
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RERANKER_MODEL=BAAI/bge-reranker-base
RETRIEVAL_TOP_K=20
RERANK_TOP_K=5
CACHE_TTL_SECONDS=300
CACHE_SIMILARITY_THRESHOLD=0.985
CACHE_MAX_ENTRIES=128
# Optional MCP Streamable HTTP settings
MCP_SERVER_URL=https://mcp.internal.example/mcp
MCP_ALLOWED_TOOLS=create_ticket,query_incident,restart_service
MCP_TENANT_TOOL_ALLOWLIST={"tenant_demo":["create_ticket","query_incident"]}
MCP_TENANT_AUTH_TOKENS={"tenant_demo":"replace-with-tenant-scoped-bearer-token"}
MCP_READ_TIMEOUT_SECONDS=30
```

</details>

---

<a id="security-and-rls"></a>

## 🛡️ Security & Tenant Isolation

- **Application Role & RLS**: `documents`, `ingestion_sources`, `tenant_index_state`, and `mcp_tool_audit` enable `FORCE ROW LEVEL SECURITY` scoped to `current_setting('app.tenant_id', true)`. The runtime and ingestion CLI connect as `agent_app` (`NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS`) and execute `SELECT set_config('app.tenant_id', %s, true)` (`SET LOCAL`) inside each transaction so pooled connections never retain tenant state.
- **Trust Boundary Caveat**: Because `app.tenant_id` is set by trusted application code using a shared database role, anyone holding the `agent_app` credentials with arbitrary SQL execution could set another tenant context. Stronger isolation against a compromised application credential requires per-tenant database identities.
- **Checkpoint Isolation**: LangGraph payload tables (`checkpoints`, `checkpoint_blobs`, and `checkpoint_writes`) enforce PostgreSQL `FORCE ROW LEVEL SECURITY` using the tenant prefix in `thread_id` and the `app.tenant_id` session setting. The custom connection pool sets the authenticated tenant for each checkpoint checkout and clears it before returning the connection. The global `checkpoint_migrations` table remains unscoped because it stores schema-version metadata, not tenant payloads. Runtime applies the policy after `PostgresSaver.setup()`.
- **Autonomous Tool Selection**: The agent does not autonomously generate MCP tool calls from LLM output; `ActionProposal` payloads must be supplied explicitly by the authenticated API caller and approved via `/v1/threads/{thread_id}/approval`.

<details>
<summary>Applying role bootstrap & RLS migrations to an existing PostgreSQL volume</summary>

Docker `initdb` scripts only execute on empty data volumes. On an existing volume, apply the role script and migrations manually as your volume's bootstrap admin user (`agent_admin` in `docker-compose.yml`, or substitute the user that owns your volume):

```bash
docker compose exec -e POSTGRES_USER=agent_admin postgres \
  bash /docker-entrypoint-initdb.d/001-create-app-role.sh
docker compose exec postgres psql -U agent_admin -d agent \
  -f /docker-entrypoint-initdb.d/003-tenant-rls.sql
docker compose exec postgres psql -U agent_admin -d agent \
  -f /docker-entrypoint-initdb.d/004-mcp-tool-audit.sql
docker compose exec postgres psql -U agent_admin -d agent \
  -f /docker-entrypoint-initdb.d/005-api-key-lifecycle.sql
```

</details>

---

<a id="structure"></a>

## 📁 Project Structure

```text
Stateful-Agent/
├── .github/workflows/ci.yml            # CI: pgvector service, ruff, pytest, smoke eval
├── data/golden_queries.jsonl           # 50 golden evaluation prompts & expected behaviors
├── infra/
│   ├── 001-create-app-role.sh          # Creates restricted agent_app DB role (NOBYPASSRLS)
│   ├── init.sql                        # vector extension, documents, ingestion_sources, tenant_index_state
│   └── migrations/
│       ├── 002_tenant_rls.sql          # FORCE ROW LEVEL SECURITY + checkpoint table ownership
│       ├── 003_mcp_tool_audit.sql      # RLS-protected idempotency & MCP audit log table
│       └── 004_api_key_lifecycle.sql   # RLS-protected API keys & append-only audit log
├── scripts/
│   ├── evaluate.py                     # Dataset validation + deterministic RRF/BM25 smoke check
│   └── ingest.py                       # Multi-format incremental document ingestion CLI
├── src/stateful_agent/
│   ├── agent.py                        # LangGraph retrieve -> respond -> approval_gate graph
│   ├── api.py                          # FastAPI endpoints (/health, /v1/query, /v1/threads/{id}/approval)
│   ├── db_security.py                  # tenant_id validation & transaction-local GUC setter
│   ├── guardrails.py                   # ActionProposal & ApprovalDecision models
│   ├── index_state.py                  # Per-tenant index generation counter for cache invalidation
│   ├── ingestion.py                    # Extraction, char-v1 chunking, atomic upsert & pruning
│   ├── mcp_tools.py                    # Allowlist validation, HTTPS check, audit & idempotency
│   ├── retrieval.py                    # Reciprocal Rank Fusion & HybridRetriever orchestration
│   ├── retrieval_backends.py           # BGEEncoder, BGEReranker, PostgresVectorRetriever, BM25
│   ├── runtime.py                      # ConnectionPool, PostgresSaver, Redis, and MCP assembly
│   ├── semantic_cache.py               # Bounded Redis cosine-similarity evidence cache
│   └── tenancy.py                      # Bearer key auth, managed rotation, and key audit store
├── tests/                              # Unit and pgvector/RLS integration test suite
├── .env.example                        # Sample environment variables
├── Dockerfile                          # python:3.11-slim Uvicorn container image
├── docker-compose.yml                  # API, pgvector/pg16, and redis:7-alpine stack
└── pyproject.toml                      # Dependencies, Ruff, and Pytest configuration
```

---

<a id="testing"></a>

## 🧪 Testing, Evaluation & Troubleshooting

### Run Checks & Integration Tests

```bash
ruff check .
pytest -q
python scripts/evaluate.py
```

To include PostgreSQL RLS and `mcp_tool_audit` integration tests (as run in `.github/workflows/ci.yml`):

```bash
export TEST_DATABASE_URL="postgresql://postgres:postgres@localhost:5432/stateful_agent_test"
pytest -q
```

### Evaluation Status

`data/golden_queries.jsonl` contains 50 test cases covering exact identifiers, unanswerable prompts, multi-hop queries, and approval-sensitive actions. `scripts/evaluate.py` validates dataset schema integrity and deterministic RRF/BM25 behavior; **provider-backed context recall, faithfulness, tool-selection accuracy, and p95 latency are not yet measured**.

<details>
<summary>Troubleshooting common startup & runtime errors</summary>

- **`GET /health` shows `"agent_ready": false` or `POST /v1/query` returns `503`**: `OPENAI_API_KEY` is empty or unset in the API environment.
- **`401 Invalid API key` or startup `RuntimeError` on `TENANT_API_KEYS`**: Every bearer key in `TENANT_API_KEYS` must be valid JSON and at least 24 characters long.
- **`409 Conflict` on `/v1/threads/{thread_id}/approval`**: Either another worker holds the advisory lock (`This approval is already being processed`), the thread has no pending `human_approval` interrupt, or an idempotency key collided.
- **`404 Pending approval not found`**: Thread does not exist or belongs to a different tenant.
- **Ingestion skips legacy documents**: Documents ingested without `tenant_id` metadata are intentionally excluded by tenant retrieval and RLS policies; re-ingest with `--tenant-id`.
- **MCP call blocked with `IdempotencyConflict` after timeout**: An ambiguous failure leaves `status = 'failed'` or `'pending'` in `mcp_tool_audit`. Reconcile the external side effect before manually updating the audit row.

</details>

---

### Contributing

1. Fork the repository and create a feature branch (`git checkout -b feat/your-change`).
2. Install dev dependencies (`pip install -e ".[dev]"`).
3. Ensure `ruff check .`, `pytest -q`, and `python scripts/evaluate.py` pass before opening a pull request.

### License

Released under the [MIT License](LICENSE) — Copyright © 2026 Om Apar.


---

## 🔭 Observability, OCR & model-based evaluation

### OpenTelemetry and token/cost accounting

The runtime creates spans for API queries, approval resumes, retrieval, answer generation, and ingestion. FastAPI requests are instrumented automatically. Token counters and LLM latency are recorded from provider usage. Estimated USD cost is calculated **only** when `MODEL_PRICING_USD_PER_1M` includes explicit per-million input/output rates for the model; no vendor price is assumed. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to export traces and metrics using OTLP/HTTP. Prompt and answer bodies, API keys, and tenant IDs are not attached to spans.

Example configuration (rates are illustrative; update them from the provider's current rate card):

```dotenv
MODEL_PRICING_USD_PER_1M={"gpt-4o-mini":{"input":0.15,"output":0.60}}
OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318
```

### OCR and ingestion run audit

Sparse-text PDF pages are selectively OCRed with PyMuPDF's Tesseract integration. OCR has configurable page and DPI limits because it is more expensive than text extraction. Per-file status, bytes, pages, OCR pages, chunk count, duration, and a non-sensitive error class are recorded in tenant-RLS-protected `ingestion_runs`. Audit-write failures are logged but do not mask the original ingestion result/error.

### Labeled RAG evaluation

`data/labeled_eval.jsonl` pairs questions with expected behavior, reference answers, and reference contexts. Install the optional evaluation dependencies and run:

```bash
pip install -e ".[eval]"
export DATABASE_URL="postgresql://agent_app:<password>@localhost:5432/agent"
export OPENAI_API_KEY="..."
python scripts/evaluate_rag.py --framework both --output artifacts/rag-evaluation.json
```

The runner ingests `data/eval_corpus/` into an isolated evaluation tenant and exercises the actual retrieval + generation path. RAGAS runs a labeled reference-grounding judge; DeepEval runs faithfulness, answer-relevancy, and reference-correctness checks. A scheduled/manual GitHub Actions workflow uploads a JSON artifact. LLM-judge scores are model-dependent and incur provider costs; they are not deterministic unit tests. The existing `scripts/evaluate.py` remains a cheap deterministic smoke check.

Checkpoint RLS is a database boundary against unscoped access, not protection against arbitrary SQL executed with the shared `agent_app` credential: compromised application credentials can set the custom tenant GUC. Stronger isolation against compromised app credentials requires per-tenant database identities or a trusted database-side identity mechanism.
