"""Tenant-isolated embedding-similarity cache backed by Redis."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict

from .retrieval import Candidate


class RedisSemanticCache:
    """Cache reranked retrieval evidence using conservative cosine similarity.

    Redis stores a bounded, per-tenant index of recent query embeddings. Cache
    namespaces include the caller-provided retrieval context, which should carry
    model versions, retrieval limits and the tenant's document-index generation.
    """

    KEY_PREFIX = "stateful-agent:semantic-cache:v1"

    def __init__(
        self,
        redis_client,
        *,
        ttl_seconds: int = 300,
        similarity_threshold: float = 0.985,
        max_entries: int = 128,
    ):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries

    @staticmethod
    def _validated_embedding(embedding: list[float]) -> list[float]:
        vector = [float(value) for value in embedding]
        if not vector or any(not math.isfinite(value) for value in vector):
            raise ValueError("A finite, non-empty query embedding is required")
        if math.sqrt(sum(value * value for value in vector)) == 0:
            raise ValueError("Query embedding cannot be a zero vector")
        return vector

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        if len(left) != len(right):
            return -1.0
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return -1.0
        dot = sum(a * b for a, b in zip(left, right, strict=True))
        return dot / (left_norm * right_norm)

    @classmethod
    def _index_key(cls, tenant_id: str, context: dict) -> str:
        if not tenant_id:
            raise ValueError("tenant_id is required")
        identity = json.dumps(
            {"tenant_id": tenant_id, "context": context},
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return f"{cls.KEY_PREFIX}:{digest}"

    @staticmethod
    def _entry_key(index_key: str, query: str) -> str:
        normalized_query = " ".join(query.casefold().split())
        digest = hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()
        return f"{index_key}:entry:{digest}"

    @staticmethod
    def _decode_candidates(raw_candidates) -> list[Candidate] | None:
        if not isinstance(raw_candidates, list):
            return None
        candidates = []
        for item in raw_candidates:
            if not isinstance(item, dict):
                return None
            if not all(isinstance(item.get(field), str) for field in ("id", "text", "source")):
                return None
            score = item.get("score", 0.0)
            if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                return None
            candidates.append(
                Candidate(
                    id=item["id"],
                    text=item["text"],
                    source=item["source"],
                    score=float(score),
                )
            )
        return candidates

    def get(
        self,
        query: str,
        query_embedding: list[float],
        *,
        tenant_id: str,
        context: dict,
    ) -> list[Candidate] | None:
        """Return a sufficiently similar cached result, or None on a miss."""
        if not query.strip():
            return None
        vector = self._validated_embedding(query_embedding)
        index_key = self._index_key(tenant_id, context)
        members = self.redis.zrevrange(index_key, 0, self.max_entries - 1)
        if not members:
            return None

        payloads = self.redis.mget(members)
        stale_members = []
        best_match = None
        for member, raw_payload in zip(members, payloads, strict=True):
            if raw_payload is None:
                stale_members.append(member)
                continue
            if isinstance(raw_payload, bytes):
                raw_payload = raw_payload.decode("utf-8")
            try:
                record = json.loads(raw_payload)
                cached_vector = self._validated_embedding(record["embedding"])
            except (KeyError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
                stale_members.append(member)
                continue

            candidates = self._decode_candidates(record.get("candidates"))
            if candidates is None:
                stale_members.append(member)
                continue
            similarity = self._cosine_similarity(vector, cached_vector)
            if similarity >= self.similarity_threshold:
                if best_match is None or similarity > best_match[0]:
                    best_match = (similarity, member, candidates)

        if stale_members:
            self.redis.zrem(index_key, *stale_members)
        if best_match is None:
            return None

        _, matched_member, candidates = best_match
        self.redis.zadd(index_key, {matched_member: time.time()})
        self.redis.expire(index_key, self.ttl_seconds)
        return candidates

    def set(
        self,
        query: str,
        query_embedding: list[float],
        candidates: list[Candidate],
        *,
        tenant_id: str,
        context: dict,
    ) -> None:
        """Store one retrieval result and evict entries beyond the configured cap."""
        if not query.strip():
            return
        vector = self._validated_embedding(query_embedding)
        if any(not isinstance(candidate, Candidate) for candidate in candidates):
            raise TypeError("candidates must contain Candidate instances")

        index_key = self._index_key(tenant_id, context)
        entry_key = self._entry_key(index_key, query)
        payload = json.dumps(
            {
                "embedding": vector,
                "candidates": [asdict(candidate) for candidate in candidates],
            },
            separators=(",", ":"),
            allow_nan=False,
        )
        self.redis.set(entry_key, payload, ex=self.ttl_seconds)
        self.redis.zadd(index_key, {entry_key: time.time()})
        overflow = self.redis.zcard(index_key) - self.max_entries
        if overflow > 0:
            self.redis.zremrangebyrank(index_key, 0, overflow - 1)
        self.redis.expire(index_key, self.ttl_seconds)
