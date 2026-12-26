# Stateful-Agent

A software incident triage and codebase support agent using hybrid retrieval and resumable, approval-gated workflows.

## Implemented

- Reciprocal Rank Fusion, PostgreSQL pgvector retrieval, BM25 lexical retrieval and BGE cross-encoder reranking.
- LangGraph workflow with PostgreSQL checkpointing and fail-closed approval primitive.
- FastAPI bearer API-key authentication mapped to trusted tenant identities.
- Tenant-scoped dense and lexical retrieval; both Postgres adapters require and apply a JSONB tenant predicate.
- Tenant-prefixed LangGraph thread IDs to prevent cross-tenant checkpoint/thread collisions.
- Evidence-grounded answers; retrieved content is treated as untrusted data.
- No mutating MCP tools are registered by default.

## Tenant configuration

Set TENANT_API_KEYS to a JSON object mapping long, random bearer keys to tenant IDs. Never accept a tenant ID supplied by a client as the authorization identity.

Generate a key with:
python -c "import secrets; print(secrets.token_urlsafe(32))"

Example request:
curl http://localhost:8000/v1/query -H "Authorization: Bearer <api-key>" -H "Content-Type: application/json" -d '{"query":"Why is the API returning E_CONN_RESET?","thread_id":"incident-001"}'

The in-process key mapping is a minimal API-key authentication mechanism, not a replacement for OIDC/JWT. Store keys in a secret manager, rotate them, and use TLS.

## Important migration and security notes

Existing documents without metadata.tenant_id are intentionally invisible to tenant retrieval. Re-ingest legacy source material with the correct tenant namespace before enabling this change on an existing deployment.

This PR enforces tenant predicates in the application retrieval adapters. PostgreSQL row-level security (RLS) is not enabled yet; a database role that bypasses these adapters could still read across tenants. Before treating this as hardened multi-tenant production infrastructure, add RLS with restricted roles and transaction-local tenant context, managed identity/key rotation, audit logging, and real-PostgreSQL integration tests.

## Checks

Run pip install -e ".[dev]", ruff check ., pytest -q, and python scripts/evaluate.py. Provider-backed recall, faithfulness, tool-selection accuracy, p95 latency and ablation results remain unmeasured; no synthetic benchmark metrics are reported.
