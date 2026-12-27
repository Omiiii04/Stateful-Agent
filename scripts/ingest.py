"""Index Markdown, PDF and DOCX files into the PostgreSQL hybrid-RAG store."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import psycopg

from stateful_agent.telemetry import configure_telemetry
from stateful_agent.ingestion import (
    SUPPORTED_EXTENSIONS,
    ingest_file,
    prune_deleted_sources,
)
from stateful_agent.retrieval_backends import BGEEncoder

LOGGER = logging.getLogger("stateful_agent.ingest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing source documents")
    parser.add_argument("--tenant-id", required=True, help="Tenant namespace for indexed documents")
    parser.add_argument(
        "--database-url",
        default=None,
        help="PostgreSQL URL (defaults to DATABASE_URL environment variable)",
    )
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=180)
    parser.add_argument("--max-file-mb", type=int, default=20)
    parser.add_argument("--force", action="store_true", help="Re-embed unchanged sources")
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Do not delete indexed sources missing from the input directory",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_telemetry()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )
    root = args.root.resolve(strict=True)
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")

    database_url = args.database_url or os.getenv("DATABASE_URL")
    if not database_url:
        raise SystemExit("Set DATABASE_URL or pass --database-url")

    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    encoder = BGEEncoder(args.embedding_model)

    def connection_factory():
        return psycopg.connect(database_url)

    active_sources: set[str] = set()
    indexed = unchanged = failed = 0

    for path in paths:
        try:
            result = ingest_file(
                connection_factory,
                encoder,
                path,
                root,
                tenant_id=args.tenant_id,
                embedding_model=args.embedding_model,
                max_file_bytes=args.max_file_mb * 1024 * 1024,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                force=args.force,
            )
            active_sources.add(f"{args.tenant_id}::{root.as_posix()}::{result.source}")
            if result.status == "indexed":
                indexed += 1
            else:
                unchanged += 1
            print(
                f"{result.status}: {result.source} ({result.chunks} chunks, "
                f"{result.ocr_pages}/{result.pages_processed} OCR/pages, "
                f"{result.duration_ms:.1f} ms)"
            )
        except Exception:
            failed += 1
            LOGGER.exception("Failed to ingest %s", path)

    pruned = 0
    if not args.no_prune and failed == 0:
        pruned = prune_deleted_sources(
            connection_factory, root, active_sources, tenant_id=args.tenant_id
        )

    print(
        f"Summary: discovered={len(paths)} indexed={indexed} "
        f"unchanged={unchanged} failed={failed} deleted_sources={pruned}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
