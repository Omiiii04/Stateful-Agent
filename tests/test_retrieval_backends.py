import pytest

from stateful_agent.retrieval import Candidate
from stateful_agent.retrieval_backends import InMemoryBM25Retriever, _tenant_filter, tokenize


def test_tokenizer_preserves_identifiers():
    assert "e_conn_reset" in tokenize("E_CONN_RESET")
    assert "http/2" in tokenize("HTTP/2")


def test_bm25_finds_exact_identifier():
    docs = [
        Candidate("a", "Redis connection timeout during startup", "runbook"),
        Candidate("b", "Exception E_CONN_RESET from upstream proxy", "logs"),
        Candidate("c", "PostgreSQL unique constraint violation", "database"),
    ]
    hits = InMemoryBM25Retriever(docs).search("E_CONN_RESET", 2)
    assert hits and hits[0].id == "b"


def test_empty_bm25_corpus_and_limit():
    assert InMemoryBM25Retriever([]).search("timeout", 5) == []
    retriever = InMemoryBM25Retriever([Candidate("a", "timeout error", "logs")])
    assert retriever.search("timeout", 0) == []


def test_tenant_filter_is_required_and_cannot_be_overridden():
    assert _tenant_filter("tenant_a", {"kind": "runbook"}) == {
        "kind": "runbook",
        "tenant_id": "tenant_a",
    }
    with pytest.raises(ValueError):
        _tenant_filter("tenant_a", {"tenant_id": "tenant_b"})
    with pytest.raises(ValueError):
        _tenant_filter("", {})
