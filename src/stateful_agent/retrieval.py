"""Composable tenant-aware dense/lexical retrieval and reranking."""
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Candidate:
    id: str
    text: str
    source: str
    score: float = 0.0


class Retriever(Protocol):
    def search(
        self, query: str, limit: int, *, tenant_id: str
    ) -> list[Candidate]: ...


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[Candidate], limit: int
    ) -> list[Candidate]: ...


def reciprocal_rank_fusion(
    ranked_lists: list[list[Candidate]], *, k: int = 60, limit: int = 20
) -> list[Candidate]:
    scores: dict[str, float] = defaultdict(float)
    docs: dict[str, Candidate] = {}
    for results in ranked_lists:
        for rank, candidate in enumerate(results, 1):
            scores[candidate.id] += 1.0 / (k + rank)
            docs.setdefault(candidate.id, candidate)
    ordered = sorted(docs, key=lambda doc_id: scores[doc_id], reverse=True)
    return [
        Candidate(
            id=doc_id,
            text=docs[doc_id].text,
            source=docs[doc_id].source,
            score=scores[doc_id],
        )
        for doc_id in ordered[:limit]
    ]


class HybridRetriever:
    def __init__(self, dense: Retriever, lexical: Retriever, reranker: Reranker):
        self.dense, self.lexical, self.reranker = dense, lexical, reranker

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        candidate_k: int = 20,
        final_k: int = 5,
        query_embedding: list[float] | None = None,
    ) -> list[Candidate]:
        if not tenant_id:
            raise ValueError("tenant_id is required")
        dense_with_embedding = getattr(self.dense, "search_with_embedding", None)
        if query_embedding is not None and callable(dense_with_embedding):
            dense = dense_with_embedding(
                query,
                candidate_k,
                tenant_id=tenant_id,
                query_embedding=query_embedding,
            )
        else:
            dense = self.dense.search(query, candidate_k, tenant_id=tenant_id)
        lexical = self.lexical.search(query, candidate_k, tenant_id=tenant_id)
        fused = reciprocal_rank_fusion([dense, lexical], limit=candidate_k)
        return self.reranker.rerank(query, fused, final_k)
