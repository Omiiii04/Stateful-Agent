import pytest

from stateful_agent.ingestion import (\n    _extract_text_with_metadata,\n    chunk_text,\n    extract_text,\n    sha256_bytes,\n)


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


def test_pdf_ocr_runs_only_for_sparse_pages(monkeypatch, tmp_path):
    import sys
    from types import ModuleType

    class FakePage:
        def __init__(self, text, ocr_text):
            self.text = text
            self.ocr_text = ocr_text
            self.ocr_calls = 0

        def get_text(self, _kind, textpage=None):
            return self.ocr_text if textpage is not None else self.text

        def get_textpage_ocr(self, *, language, dpi, full):
            self.ocr_calls += 1
            assert language == "eng"
            assert dpi == 200
            assert full is True
            return object()

    class FakeDocument:
        is_encrypted = False

        def __init__(self):
            self.pages = [
                FakePage("This page has enough searchable text to avoid OCR.", "unused"),
                FakePage("", "Scanned invoice total: 1250"),
            ]
            self.page_count = len(self.pages)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            return iter(self.pages)

    fake_document = FakeDocument()
    fake_module = ModuleType("pymupdf")
    fake_module.open = lambda **_kwargs: fake_document
    monkeypatch.setitem(sys.modules, "pymupdf", fake_module)
    monkeypatch.setenv("OCR_ENABLED", "true")
    text, pages, ocr_pages = _extract_text_with_metadata(tmp_path / "scan.pdf", b"%PDF-test")
    assert "Scanned invoice total: 1250" in text
    assert pages == 2
    assert ocr_pages == 1
    assert fake_document.pages[0].ocr_calls == 0
    assert fake_document.pages[1].ocr_calls == 1


def test_pdf_ocr_page_limit_is_enforced(monkeypatch, tmp_path):
    import sys
    from types import ModuleType

    class Page:
        def get_text(self, _kind, textpage=None):
            return "OCR output" if textpage is not None else ""

        def get_textpage_ocr(self, **_kwargs):
            return object()

    class Document:
        is_encrypted = False
        page_count = 2

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            return iter([Page(), Page()])

    fake_module = ModuleType("pymupdf")
    fake_module.open = lambda **_kwargs: Document()
    monkeypatch.setitem(sys.modules, "pymupdf", fake_module)
    monkeypatch.setenv("OCR_ENABLED", "true")
    monkeypatch.setenv("OCR_MAX_PAGES", "1")
    with pytest.raises(ValueError, match="OCR limit"):
        _extract_text_with_metadata(tmp_path / "scan.pdf", b"%PDF-test")
