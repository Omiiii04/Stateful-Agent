"""Document extraction, chunking and incremental PostgreSQL/pgvector indexing."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from .index_state import bump_tenant_index_generation, ensure_tenant_index_state_schema

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".pdf", ".docx"}
CHUNKER_VERSION = "char-v1"


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class IngestionResult:
    source: str
    status: str
    chunks: int = 0


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def extract_text(path: Path, content: bytes) -> str:
    """Extract text from Markdown, PDF or DOCX without executing embedded content."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        text = content.decode("utf-8-sig")
    elif suffix == ".pdf":
        from io import BytesIO

        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported")
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".docx":
        from io import BytesIO

        from docx import Document

        document = Document(BytesIO(content))
        parts = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        text = "\n\n".join(parts)
    else:
        raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")

    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def chunk_text(text: str, *, chunk_size: int = 1200, overlap: int = 180) -> list[str]:
    """Split extracted text into bounded, overlapping chunks near whitespace boundaries."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap)
        next_boundary = text.find(" ", next_start, min(next_start + 80, len(text)))
        start = next_boundary + 1 if next_boundary >= 0 else next_start
    return chunks


def _ensure_schema(conn) -> None:
    with conn.cursor() as cursor:
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS ingestion_sources (
                source_path TEXT PRIMARY KEY,
                root_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                chunker_version TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
    ensure_tenant_index_state_schema(conn)


def ingest_file(
    connection_factory,
    encoder: Encoder,
    path: Path,
    root: Path,
    *,
    tenant_id: str,
    embedding_model: str,
    max_file_bytes: int = 20 * 1024 * 1024,
    chunk_size: int = 1200,
    overlap: int = 180,
    force: bool = False,
) -> IngestionResult:
    """Atomically replace one source's chunks; unchanged sources are skipped."""
    if not tenant_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", tenant_id):
        raise ValueError("tenant_id must contain 1-128 letters, numbers, underscores or hyphens")
    resolved_root = root.resolve()
    if path.is_symlink():
        raise ValueError("Symbolic links are not ingested")
    resolved_path = path.resolve(strict=True)
    if not resolved_path.is_relative_to(resolved_root):
        raise ValueError("File is outside the ingestion root")
    if resolved_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {resolved_path.suffix}")
    if not resolved_path.is_file():
        raise ValueError("Input is not a regular file")
    if resolved_path.stat().st_size > max_file_bytes:
        raise ValueError(f"File exceeds the {max_file_bytes}-byte limit")

    content = resolved_path.read_bytes()
    digest = sha256_bytes(content)
    source = resolved_path.relative_to(resolved_root).as_posix()
    root_key = resolved_root.as_posix()
    source_key = f"{tenant_id}::{root_key}::{source}"
    text = extract_text(resolved_path, content)
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError("No extractable text found in source")

    with connection_factory() as conn:
        _ensure_schema(conn)
        register_vector(conn)
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT content_hash, embedding_model, chunker_version
                FROM ingestion_sources WHERE source_path = %s
                """,
                (source_key,),
            )
            existing = cursor.fetchone()
        if existing == (digest, embedding_model, CHUNKER_VERSION) and not force:
            return IngestionResult(source=source, status="unchanged")

        vectors = encoder.encode(chunks)
        if len(vectors) != len(chunks):
            raise ValueError("Encoder returned a different number of vectors than chunks")

        metadata = [
            Jsonb(
                {
                    "tenant_id": tenant_id,
                    "ingestion_path": source_key,
                    "content_hash": digest,
                    "chunk_index": index,
                    "chunk_count": len(chunks),
                    "chunker_version": CHUNKER_VERSION,
                }
            )
            for index in range(len(chunks))
        ]
        rows = [
            (
                hashlib.sha256(f"{source_key}:{index}:{digest}".encode()).hexdigest(),
                source,
                chunk,
                metadata[index],
                Vector(vector),
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        with conn.cursor() as cursor:
            cursor.execute(
                "DELETE FROM documents WHERE metadata @> %s::jsonb",
                (Jsonb({"tenant_id": tenant_id, "ingestion_path": source_key}),),
            )
            cursor.executemany(
                """
                INSERT INTO documents (id, source, content, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    source = EXCLUDED.source,
                    content = EXCLUDED.content,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding
                """,
                rows,
            )
            cursor.execute(
                """
                INSERT INTO ingestion_sources
                    (source_path, root_path, content_hash, embedding_model,
                     chunker_version, chunk_count, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (source_path) DO UPDATE SET
                    root_path = EXCLUDED.root_path,
                    content_hash = EXCLUDED.content_hash,
                    embedding_model = EXCLUDED.embedding_model,
                    chunker_version = EXCLUDED.chunker_version,
                    chunk_count = EXCLUDED.chunk_count,
                    updated_at = NOW()
                """,
                (source_key, root_key, digest, embedding_model, CHUNKER_VERSION, len(chunks)),
            )
            bump_tenant_index_generation(cursor, tenant_id)
    return IngestionResult(source=source, status="indexed", chunks=len(chunks))


def prune_deleted_sources(
    connection_factory,
    root: Path,
    active_sources: set[str],
    *,
    tenant_id: str,
) -> int:
    """Remove indexed sources deleted from this root; never touch other roots."""
    if not tenant_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", tenant_id):
        raise ValueError("tenant_id must contain 1-128 letters, numbers, underscores or hyphens")
    root_key = root.resolve().as_posix()
    with connection_factory() as conn:
        _ensure_schema(conn)
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT source_path
                FROM ingestion_sources
                WHERE root_path = %s AND left(source_path, length(%s)) = %s
                """,
                (root_key, f"{tenant_id}::", f"{tenant_id}::"),
            )
            stale = {row[0] for row in cursor.fetchall()} - active_sources
            for source_key in stale:
                cursor.execute(
                    "DELETE FROM documents WHERE metadata @> %s::jsonb",
                    (Jsonb({"tenant_id": tenant_id, "ingestion_path": source_key}),),
                )
                cursor.execute(
                    "DELETE FROM ingestion_sources WHERE source_path = %s AND root_path = %s",
                    (source_key, root_key),
                )
            if stale:
                bump_tenant_index_generation(cursor, tenant_id)
    return len(stale)
