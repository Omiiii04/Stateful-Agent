"""Concrete PostgreSQL, BM25, embedding and cross-encoder retrieval adapters."""
import re
from collections.abc import Callable, Sequence

from pgvector import Vector
from pgvector.psycopg import register_vector
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .retrieval import Candidate


def tokenize(text: str) -> list[str]:
    """Normalize technical identifiers while preserving useful punctuation-free tokens."""
    return re.findall(r"[a-z0-9_./:-]+", text.lower())


class BGEEncoder:
    """Lazy-friendly BGE embedding wrapper; default model emits 384-dimensional vectors."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True
        )
        return vectors.tolist()


class InMemoryBM25Retriever:
    """BM25 index over a supplied corpus; rebuild after document ingestion."""

    def __init__(self, documents: Sequence[Candidate]):
        self.documents = list(documents)
        self.index = (
            BM25Okapi([tokenize(doc.text) for doc in self.documents])
            if self.documents
            else None
        )

    def search(self, query: str, limit: int) -> list[Candidate]:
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
    """Loads the tenant-filtered corpus from Postgres and applies BM25 ranking."""

    def __init__(self, connection_factory: Callable, *, metadata_filter: dict | None = None):
        self.connection_factory = connection_factory
        self.metadata_filter = metadata_filter or {}

    def search(self, query: str, limit: int) -> list[Candidate]:
        with self.connection_factory() as conn, conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, content, source FROM documents "
                "WHERE metadata @> %s::jsonb",
                (self.metadata_filter,),
            )
            rows = cursor.fetchall()
        corpus = [
            Candidate(id=row[0], text=row[1], source=row[2])
            for row in rows
        ]
        return InMemoryBM25Retriever(corpus).search(query, limit)


class PostgresVectorRetriever:
    """Cosine-distance search against pgvector embeddings."""

    def __init__(
        self,
        connection_factory: Callable,
        encoder: BGEEncoder,
        *,
        metadata_filter: dict | None = None,
    ):
        self.connection_factory = connection_factory
        self.encoder = encoder
        self.metadata_filter = metadata_filter or {}

    def search(self, query: str, limit: int) -> list[Candidate]:
        if limit <= 0:
            return []
        vector = Vector(self.encoder.encode([query])[0])
        with self.connection_factory() as conn:
            register_vector(conn)
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id, content, source, 1 - (embedding <=> %s) AS similarity
                    FROM documents
                    WHERE embedding IS NOT NULL AND metadata @> %s::jsonb
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (vector, self.metadata_filter, vector, limit),
                )
                rows = cursor.fetchall()
        return [
            Candidate(id=row[0], text=row[1], source=row[2], score=float(row[3]))
            for row in rows
        ]


class BGEReranker:
    """Cross-encoder reranker. Scores candidates jointly with the query."""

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
            Candidate(
                id=item.id,
                text=item.text,
                source=item.source,
                score=float(score),
            )
            for item, score in ranked[:limit]
        ]
