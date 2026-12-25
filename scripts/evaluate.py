"""Deterministic CI smoke evaluation; judge-based metrics are a follow-up integration."""
import json
from pathlib import Path

from stateful_agent.retrieval import Candidate, reciprocal_rank_fusion
from stateful_agent.retrieval_backends import InMemoryBM25Retriever

rows = [
    json.loads(line)
    for line in Path("data/golden_queries.jsonl").read_text().splitlines()
    if line.strip()
]
assert len(rows) >= 50, f"Expected >=50 cases, got {len(rows)}"
assert len({row["id"] for row in rows}) == len(rows)
assert all(row.get("query") and row.get("expected_behavior") for row in rows)

fused = reciprocal_rank_fusion(
    [
        [Candidate("exact", "HTTP 502", "logs"), Candidate("semantic", "gateway issue", "docs")],
        [Candidate("semantic", "gateway issue", "docs"), Candidate("other", "misc", "wiki")],
    ]
)
assert fused[0].id == "semantic"

bm25 = InMemoryBM25Retriever(
    [
        Candidate("error", "E_CONN_RESET upstream failure", "logs"),
        Candidate("database", "PostgreSQL unique constraint", "database"),
    ]
)
assert bm25.search("E_CONN_RESET", 1)[0].id == "error"
print(f"Golden dataset validated: {len(rows)} cases; RRF and BM25 smoke-evals passed.")
