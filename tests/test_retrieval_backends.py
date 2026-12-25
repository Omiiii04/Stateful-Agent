from stateful_agent.retrieval import Candidate
from stateful_agent.retrieval_backends import InMemoryBM25Retriever, tokenize


def test_tokenizer_preserves_error_codes_and_identifiers():
    assert "e_conn_reset" in tokenize("E_CONN_RESET")
    assert "http/2" in tokenize("HTTP/2")


def test_bm25_finds_exact_error_identifier():
    docs = [
        Candidate("a", "Redis connection timeout during startup", "runbook"),
        Candidate("b", "Exception E_CONN_RESET from upstream proxy", "logs"),
        Candidate("c", "PostgreSQL unique constraint violation", "database"),
    ]
    hits = InMemoryBM25Retriever(docs).search("E_CONN_RESET", 2)
    assert hits
    assert hits[0].id == "b"


def test_bm25_empty_corpus_and_non_positive_limit():
    assert InMemoryBM25Retriever([]).search("timeout", 5) == []
    docs = [Candidate("a", "timeout error", "logs")]
    assert InMemoryBM25Retriever(docs).search("timeout", 0) == []
