"""Concrete PostgreSQL, BM25, embedding and cross-encoder adapters."""
import re
from collections.abc import Callable, Sequence

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .db_security import set_tenant_context
from .retrieval import Candidate


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_./:-]+", text.lower())


def _tenant_filter(tenant_id: str, metadata_filter: dict | None = None) -> dict:
    if not tenant_id:
        raise ValueError("tenant_id is required")
    supplied = metadata_filter or {}
    if "tenant_id" in supplied and supplied["tenant_id"] != tenant_id:
        raise ValueError("metadata_filter cannot override tenant_id")
    return {**supplied, "tenant_id": tenant_id}


class BGEEncoder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors.tolist()


class InMemoryBM25Retriever:
    def __init__(self, documents: Sequence[Candidate]):
        self.documents = list(documents)
        tokenized = [tokenize(document.text) for document in self.documents]
        self.index = BM25Okapi(tokenized) if tokenized else None

    def search(self, query: str, limit: int, *, tenant_id: str | None = None) -> list[Candidate]:
        if self.index is None or limit <= 0:
            return []
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [
            Candidate(
                id=self.documents[index].id,
                text=self.documents[index].text,
                source=self.documents[index].source,
                score=float(score),
            )
            for index, score in ranked[:limit]
            if score > 0
        ]


class PostgresBM25Retriever:
    def __init__(self, connection_factory: Callable, *, metadata_filter: dict | None = None):
        self.connection_factory, self.metadata_filter = connection_factory, metadata_filter or {}

    def search(self, query: str, limit: int, *, tenant_id: str) -> list[Candidate]:
        metadata = _tenant_filter(tenant_id, self.metadata_filter)
        with self.connection_factory() as conn, conn.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
            cursor.execute(
                "SELECT id, content, source FROM documents WHERE metadata @> %s::jsonb",
                (Jsonb(metadata),),
            )
            rows = cursor.fetchall()
        documents = [
            Candidate(id=row[0], text=row[1], source=row[2]) for row in rows
        ]
        return InMemoryBM25Retriever(documents).search(query, limit)


class PostgresVectorRetriever:
    def __init__(
        self,
        connection_factory: Callable,
        encoder: BGEEncoder,
        *,
        metadata_filter: dict | None = None,
    ):
        self.connection_factory, self.encoder = connection_factory, encoder
        self.metadata_filter = metadata_filter or {}

    def search(self, query: str, limit: int, *, tenant_id: str) -> list[Candidate]:
        return self.search_with_embedding(
            query,
            limit,
            tenant_id=tenant_id,
            query_embedding=None,
        )

    def search_with_embedding(
        self,
        query: str,
        limit: int,
        *,
        tenant_id: str,
        query_embedding: list[float] | None,
    ) -> list[Candidate]:
        if limit <= 0:
            return []
        metadata = _tenant_filter(tenant_id, self.metadata_filter)
        embedding = (
            query_embedding
            if query_embedding is not None
            else self.encoder.encode([query])[0]
        )
        vector = Vector(embedding)
        with self.connection_factory() as conn:
            register_vector(conn)
            with conn.cursor() as cursor:
                set_tenant_context(cursor, tenant_id)
                cursor.execute(
                    """
                    SELECT id, content, source, 1 - (embedding <=> %s) AS similarity
                    FROM documents
                    WHERE embedding IS NOT NULL AND metadata @> %s::jsonb
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (vector, Jsonb(metadata), vector, limit),
                )
                rows = cursor.fetchall()
        return [Candidate(id=r[0], text=r[1], source=r[2], score=float(r[3])) for r in rows]


class BGEReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[Candidate], limit: int) -> list[Candidate]:
        if not candidates or limit <= 0:
            return []
        scores = self.model.predict([(query, item.text) for item in candidates])
        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        return [
            Candidate(id=item.id, text=item.text, source=item.source, score=float(score))
            for item, score in ranked[:limit]
        ]
