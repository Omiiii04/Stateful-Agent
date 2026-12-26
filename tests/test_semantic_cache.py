from stateful_agent.retrieval import Candidate
from stateful_agent.semantic_cache import RedisSemanticCache


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.sorted_sets = {}
        self.expirations = {}

    def set(self, key, value, ex=None):
        self.values[key] = value
        self.expirations[key] = ex
        return True

    def zadd(self, key, mapping):
        entries = self.sorted_sets.setdefault(key, {})
        entries.update(mapping)

    def zrevrange(self, key, start, end):
        entries = self.sorted_sets.get(key, {})
        ranked = sorted(entries.items(), key=lambda item: item[1], reverse=True)
        return [member for member, _ in ranked[start : end + 1]]

    def mget(self, keys):
        return [self.values.get(key) for key in keys]

    def zrem(self, key, *members):
        entries = self.sorted_sets.get(key, {})
        for member in members:
            entries.pop(member, None)

    def zcard(self, key):
        return len(self.sorted_sets.get(key, {}))

    def zremrangebyrank(self, key, start, end):
        entries = self.sorted_sets.get(key, {})
        ranked = sorted(entries.items(), key=lambda item: item[1])
        for member, _ in ranked[start : end + 1]:
            entries.pop(member, None)

    def expire(self, key, seconds):
        self.expirations[key] = seconds
        return True


def make_cache(*, max_entries=8, threshold=0.985):
    redis_client = FakeRedis()
    cache = RedisSemanticCache(
        redis_client,
        ttl_seconds=60,
        similarity_threshold=threshold,
        max_entries=max_entries,
    )
    return cache, redis_client


def test_semantic_cache_hits_for_near_duplicate_queries():
    cache, _ = make_cache(threshold=0.98)
    evidence = [Candidate("doc-1", "Redis connection reset runbook", "runbook", 0.91)]
    context = {"embedding_model": "bge-small", "index_generation": 3}

    cache.set(
        "How do I fix a Redis connection reset?",
        [1.0, 0.0],
        evidence,
        tenant_id="tenant_a",
        context=context,
    )
    result = cache.get(
        "How can I resolve a Redis connection reset?",
        [0.999, 0.045],
        tenant_id="tenant_a",
        context=context,
    )

    assert result == evidence


def test_semantic_cache_isolated_by_tenant_and_index_generation():
    cache, _ = make_cache()
    evidence = [Candidate("doc-1", "tenant-specific evidence", "runbook")]
    context = {"embedding_model": "bge-small", "index_generation": 4}
    cache.set(
        "How do I fix the service?",
        [1.0, 0.0],
        evidence,
        tenant_id="tenant_a",
        context=context,
    )

    assert (
        cache.get(
            "How do I fix the service?",
            [1.0, 0.0],
            tenant_id="tenant_b",
            context=context,
        )
        is None
    )
    assert (
        cache.get(
            "How do I fix the service?",
            [1.0, 0.0],
            tenant_id="tenant_a",
            context={"embedding_model": "bge-small", "index_generation": 5},
        )
        is None
    )


def test_semantic_cache_rejects_dissimilar_or_different_dimension_vectors():
    cache, _ = make_cache()
    evidence = [Candidate("doc-1", "evidence", "runbook")]
    context = {"index_generation": 1}
    cache.set(
        "Why is Redis unavailable?",
        [1.0, 0.0],
        evidence,
        tenant_id="tenant_a",
        context=context,
    )

    assert (
        cache.get(
            "Why is Redis unavailable?",
            [0.0, 1.0],
            tenant_id="tenant_a",
            context=context,
        )
        is None
    )
    assert (
        cache.get(
            "Why is Redis unavailable?",
            [1.0, 0.0, 0.0],
            tenant_id="tenant_a",
            context=context,
        )
        is None
    )


def test_semantic_cache_bounds_recent_entries():
    cache, redis_client = make_cache(max_entries=2, threshold=1.0)
    context = {"index_generation": 1}
    for index in range(3):
        cache.set(
            f"query {index}",
            [1.0, float(index + 1)],
            [Candidate(f"doc-{index}", f"evidence {index}", "runbook")],
            tenant_id="tenant_a",
            context=context,
        )

    index_key = cache._index_key("tenant_a", context)
    assert redis_client.zcard(index_key) == 2


def test_semantic_cache_validates_configuration_and_embeddings():
    cache, _ = make_cache()
    try:
        cache.get("query", [0.0, 0.0], tenant_id="tenant_a", context={})
    except ValueError as exc:
        assert "zero vector" in str(exc)
    else:
        raise AssertionError("zero-vector embeddings must be rejected")
