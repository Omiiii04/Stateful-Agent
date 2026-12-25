from stateful_agent.retrieval import Candidate, reciprocal_rank_fusion


def test_rrf_promotes_consensus_document():
    a = Candidate("a", "502", "logs")
    b = Candidate("b", "gateway", "docs")
    c = Candidate("c", "misc", "wiki")
    result = reciprocal_rank_fusion([[a, b], [b, c]], k=60)
    assert result[0].id == "b"
    assert {item.id for item in result} == {"a", "b", "c"}


def test_rrf_deduplicates_and_limits():
    docs = [Candidate(str(index), str(index), "test") for index in range(4)]
    result = reciprocal_rank_fusion([docs, docs[::-1]], limit=2)
    assert len(result) == len({item.id for item in result}) == 2
