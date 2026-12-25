from stateful_agent.retrieval import Candidate, reciprocal_rank_fusion


def test_rrf_promotes_consensus_document():
    a, b, c = Candidate("a","502","logs"), Candidate("b","gateway","docs"), Candidate("c","misc","wiki")
    result = reciprocal_rank_fusion([[a,b],[b,c]], k=60)
    assert result[0].id == "b"
    assert {x.id for x in result} == {"a","b","c"}

def test_rrf_deduplicates_and_limits():
    docs = [Candidate(str(i),str(i),"test") for i in range(4)]
    result = reciprocal_rank_fusion([docs,docs[::-1]], limit=2)
    assert len(result) == len({x.id for x in result}) == 2
