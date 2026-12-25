"""Deterministic CI smoke evaluation; judge-based metrics are a follow-up integration."""
import json
from pathlib import Path

from stateful_agent.retrieval import Candidate, reciprocal_rank_fusion

rows = [json.loads(line) for line in Path("data/golden_queries.jsonl").read_text().splitlines() if line.strip()]
assert len(rows) >= 50, f"Expected >=50 cases, got {len(rows)}"
assert len({row["id"] for row in rows}) == len(rows)
assert all(row.get("query") and row.get("expected_behavior") for row in rows)
fused = reciprocal_rank_fusion([[Candidate("exact","HTTP 502","logs"),Candidate("semantic","gateway issue","docs")],[Candidate("semantic","gateway issue","docs"),Candidate("other","misc","wiki")]])
assert fused[0].id == "semantic"
print(f"Golden dataset validated: {len(rows)} cases; RRF smoke-eval passed.")
