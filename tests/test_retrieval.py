import pytest

from stateful_agent.retrieval import Candidate, HybridRetriever, reciprocal_rank_fusion


def test_rrf_promotes_consensus_document():
    a = Candidate("a", "502", "logs")
    b = Candidate("b", "gateway", "docs")
    c = Candidate("c", "misc", "wiki")
    result = reciprocal_rank_fusion([[a, b], [b, c]], k=60)
    assert result[0].id == "b"
    assert {item.id for item in result} == {"a", "b", "c"}


def test_rrf_deduplicates_and_limits():
    docs = [Candidate(str(i), str(i), "test") for i in range(4)]
    result = reciprocal_rank_fusion([docs, docs[::-1]], limit=2)
    assert len(result) == len({item.id for item in result}) == 2


def test_hybrid_retrieval_passes_tenant_to_both_backends():
    class Backend:
        def __init__(self): self.seen = []
        def search(self, query, limit, *, tenant_id):
            self.seen.append(tenant_id)
            return []
    class Reranker:
        def rerank(self, query, candidates, limit): return candidates
    dense, lexical = Backend(), Backend()
    HybridRetriever(dense, lexical, Reranker()).search("timeout", tenant_id="tenant_a")
    assert dense.seen == lexical.seen == ["tenant_a"]


def test_hybrid_retrieval_rejects_empty_tenant():
    class Backend:
        def search(self, query, limit, *, tenant_id): return []
    class Reranker:
        def rerank(self, query, candidates, limit): return candidates
    with pytest.raises(ValueError):
        HybridRetriever(Backend(), Backend(), Reranker()).search("x", tenant_id="")



def test_hybrid_retrieval_reuses_query_embedding_for_dense_backend():
    class DenseBackend:
        def __init__(self):
            self.embedding = None

        def search(self, query, limit, *, tenant_id):
            raise AssertionError("embedding-aware dense search should be used")

        def search_with_embedding(self, query, limit, *, tenant_id, query_embedding):
            self.embedding = query_embedding
            return []

    class LexicalBackend:
        def search(self, query, limit, *, tenant_id):
            return []

    class Reranker:
        def rerank(self, query, candidates, limit):
            return candidates

    dense = DenseBackend()
    vector = [0.25, 0.75]
    HybridRetriever(dense, LexicalBackend(), Reranker()).search(
        "timeout",
        tenant_id="tenant_a",
        query_embedding=vector,
    )

    assert dense.embedding == vector
