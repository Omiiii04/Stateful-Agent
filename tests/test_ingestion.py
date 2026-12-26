from pathlib import Path

import pytest

from stateful_agent.ingestion import chunk_text, extract_text, sha256_bytes


def test_markdown_extraction_normalizes_whitespace(tmp_path):
    path = tmp_path / "runbook.md"
    text = extract_text(path, b"\xef\xbb\xbf# Incident\r\n\r\nRedis   timeout\r\n")
    assert text == "# Incident\n\nRedis timeout"


def test_chunk_text_is_bounded_and_overlapping():
    text = " ".join(f"token-{index}" for index in range(500))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert all(chunks[index + 1] in text for index in range(len(chunks) - 1))


def test_chunk_text_empty_and_validation():
    assert chunk_text("  ") == []
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=50)
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, overlap=100)


def test_hash_is_stable():
    assert sha256_bytes(b"abc") == sha256_bytes(b"abc")
    assert sha256_bytes(b"abc") != sha256_bytes(b"abcd")


def test_unsupported_file_type_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        extract_text(tmp_path / "image.png", b"not an image")
