"""Document extraction, chunking and incremental PostgreSQL/pgvector indexing."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from .db_security import set_tenant_context, validate_tenant_id
from .index_state import bump_tenant_index_generation
from .telemetry import get_tracer, record_ingestion_metrics

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".pdf", ".docx"}
CHUNKER_VERSION = "char-v1"
LOGGER = logging.getLogger(__name__)


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class IngestionResult:
    source: str
    status: str
    chunks: int = 0
    pages_processed: int = 0
    ocr_pages: int = 0
    bytes_processed: int = 0
    duration_ms: float = 0.0


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _extract_text_with_metadata(path: Path, content: bytes) -> tuple[str, int, int]:
    """Extract text and return (text, PDF pages, OCR pages)."""
    suffix = path.suffix.lower()
    pages_processed = 0
    ocr_pages = 0
    if suffix in {".md", ".markdown"}:
        text = content.decode("utf-8-sig")
    elif suffix == ".pdf":
        import pymupdf

        def positive_int(name: str, default: int) -> int:
            try:
                value = int(os.getenv(name, str(default)))
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer") from exc
            if value < 1:
                raise ValueError(f"{name} must be >= 1")
            return value

        ocr_enabled = os.getenv("OCR_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
        language = os.getenv("OCR_LANGUAGE", "eng").strip() or "eng"
        dpi = positive_int("OCR_DPI", 200)
        min_text_chars = positive_int("OCR_MIN_TEXT_CHARS", 40)
        max_ocr_pages = positive_int("OCR_MAX_PAGES", 40)
        max_pdf_pages = positive_int("PDF_MAX_PAGES", 200)
        parts = []
        with pymupdf.open(stream=content, filetype="pdf") as document:
            if getattr(document, "is_encrypted", False):
                raise ValueError("Encrypted PDFs are not supported")
            pages_processed = int(document.page_count)
            if pages_processed > max_pdf_pages:
                raise ValueError(f"PDF exceeds the {max_pdf_pages}-page limit")
            for page in document:
                page_text = page.get_text("text") or ""
                if len(page_text.strip()) < min_text_chars and ocr_enabled:
                    if ocr_pages >= max_ocr_pages:
                        raise ValueError(f"PDF exceeds the {max_ocr_pages}-page OCR limit")
                    try:
                        text_page = page.get_textpage_ocr(
                            language=language,
                            dpi=dpi,
                            full=True,
                        )
                        page_text = page.get_text("text", textpage=text_page) or page_text
                    except Exception as exc:
                        raise RuntimeError(
                            "PDF OCR failed; install Tesseract and the requested language data "
                            "or set OCR_ENABLED=false"
                        ) from exc
                    ocr_pages += 1
                parts.append(page_text)
        text = "\n\n".join(parts)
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
    normalized = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return normalized, pages_processed, ocr_pages


def extract_text(path: Path, content: bytes) -> str:
    """Backward-compatible text-only extraction entry point."""
    text, _, _ = _extract_text_with_metadata(path, content)
    return text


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


def _ingest_file(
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
    validate_tenant_id(tenant_id)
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
    with get_tracer().start_as_current_span("ingestion.extract") as span:
        text, pages_processed, ocr_pages = _extract_text_with_metadata(resolved_path, content)
        span.set_attribute("ingestion.pdf_pages", pages_processed)
        span.set_attribute("ingestion.ocr_pages", ocr_pages)
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError("No extractable text found in source")

    with connection_factory() as conn:
        with conn.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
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
            return IngestionResult(
                source=source, status="unchanged", pages_processed=pages_processed,
                ocr_pages=ocr_pages, bytes_processed=len(content)
            )

        with get_tracer().start_as_current_span("ingestion.embed") as span:
            vectors = encoder.encode(chunks)
            span.set_attribute("ingestion.chunk_count", len(chunks))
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
    return IngestionResult(
        source=source, status="indexed", chunks=len(chunks),
        pages_processed=pages_processed, ocr_pages=ocr_pages, bytes_processed=len(content)
    )


def _record_ingestion_run(
    connection_factory,
    *,
    tenant_id: str,
    source_name: str,
    status: str,
    pages_processed: int = 0,
    ocr_pages: int = 0,
    chunks: int = 0,
    bytes_processed: int = 0,
    duration_ms: float = 0.0,
    error_code: str | None = None,
) -> None:
    """Best-effort durable audit; do not hide the primary ingestion outcome."""
    try:
        with connection_factory() as conn:
            with conn.cursor() as cursor:
                set_tenant_context(cursor, tenant_id)
                cursor.execute(
                    """
                    INSERT INTO ingestion_runs
                        (run_id, tenant_id, source_name, status, pages_processed, ocr_pages,
                         chunks, bytes_processed, duration_ms, error_code)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        uuid.uuid4(), tenant_id, source_name[:512], status, pages_processed,
                        ocr_pages, chunks, bytes_processed, duration_ms, error_code,
                    ),
                )
    except Exception:
        LOGGER.exception(
            "Could not persist ingestion audit record for source %s", source_name[:128]
        )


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
    """Run one ingestion with spans, metrics, and a tenant-scoped audit record."""
    validate_tenant_id(tenant_id)
    started = time.perf_counter()
    source_name = path.name[:512]
    extension = path.suffix.lower() or "unknown"
    with get_tracer().start_as_current_span("ingestion.file") as span:
        try:
            result = _ingest_file(
                connection_factory, encoder, path, root,
                tenant_id=tenant_id, embedding_model=embedding_model,
                max_file_bytes=max_file_bytes, chunk_size=chunk_size,
                overlap=overlap, force=force,
            )
            duration_ms = (time.perf_counter() - started) * 1000
            result = replace(result, duration_ms=duration_ms)
            span.set_attribute("ingestion.status", result.status)
            span.set_attribute("ingestion.chunk_count", result.chunks)
            span.set_attribute("ingestion.ocr_pages", result.ocr_pages)
            _record_ingestion_run(
                connection_factory, tenant_id=tenant_id, source_name=result.source,
                status=result.status, pages_processed=result.pages_processed,
                ocr_pages=result.ocr_pages, chunks=result.chunks,
                bytes_processed=result.bytes_processed, duration_ms=duration_ms,
            )
            record_ingestion_metrics(
                status=result.status, extension=extension,
                bytes_processed=result.bytes_processed, chunks=result.chunks,
                ocr_pages=result.ocr_pages, duration_ms=duration_ms,
            )
            LOGGER.info(
                "Ingestion %s: source=%s pages=%d ocr_pages=%d chunks=%d duration_ms=%.1f",
                result.status, result.source, result.pages_processed, result.ocr_pages,
                result.chunks, duration_ms,
            )
            return result
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000
            span.record_exception(exc)
            span.set_attribute("ingestion.status", "failed")
            _record_ingestion_run(
                connection_factory, tenant_id=tenant_id, source_name=source_name,
                status="failed", bytes_processed=0, duration_ms=duration_ms,
                error_code=type(exc).__name__,
            )
            record_ingestion_metrics(
                status="failed", extension=extension, bytes_processed=0,
                chunks=0, ocr_pages=0, duration_ms=duration_ms,
            )
            raise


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
        with conn.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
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
