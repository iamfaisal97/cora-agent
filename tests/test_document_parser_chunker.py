from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.config import settings
from app.documents.chunker import chunk_document_pages
from app.documents.models import ExtractedDocumentPage
from app.documents.parser import DocumentPdfError, parse_document_pdf


class _Page:
    def __init__(self, text: str, annotations=()) -> None:
        self._text = text
        self._annotations = annotations

    def extract_text(self) -> str:
        return self._text

    def get(self, key: str, default=None):
        return self._annotations if key == "/Annots" else default


class _Reference:
    def __init__(self, value) -> None:
        self._value = value

    def get_object(self):
        return self._value


def test_pdf_parser_rejects_non_pdf_before_opening_reader(monkeypatch):
    monkeypatch.setattr(
        "app.documents.parser.PdfReader",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()),
    )

    with pytest.raises(DocumentPdfError, match="not a PDF"):
        parse_document_pdf(b"not-a-pdf")


def test_pdf_parser_normalizes_text_and_preserves_page_numbers(monkeypatch):
    reader = SimpleNamespace(
        is_encrypted=False,
        pages=[_Page("  Master   Agreement\nTermination terms apply. " * 3), _Page("")],
    )
    monkeypatch.setattr("app.documents.parser.PdfReader", lambda *_a, **_k: reader)

    pages = parse_document_pdf(b"%PDF-1.7 synthetic")

    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert "Master Agreement" in pages[0].text
    assert "  " not in pages[0].text


def test_pdf_parser_rejects_encrypted_and_ocr_only_documents(monkeypatch):
    monkeypatch.setattr(
        "app.documents.parser.PdfReader",
        lambda *_a, **_k: SimpleNamespace(is_encrypted=True, pages=[_Page("text")]),
    )
    with pytest.raises(DocumentPdfError, match="Encrypted"):
        parse_document_pdf(b"%PDF-1.7 encrypted")

    monkeypatch.setattr(
        "app.documents.parser.PdfReader",
        lambda *_a, **_k: SimpleNamespace(is_encrypted=False, pages=[_Page("")]),
    )
    with pytest.raises(DocumentPdfError, match="OCR is required"):
        parse_document_pdf(b"%PDF-1.7 image-only")


def test_pdf_parser_includes_text_form_values_in_visual_order(monkeypatch):
    annotations = (
        _Reference(
            {
                "/Subtype": "/Widget",
                "/FT": "/Tx",
                "/T": "t14",
                "/V": "3 800 EUR/month",
                "/Rect": [300, 400, 500, 420],
            }
        ),
        _Reference(
            {
                "/Subtype": "/Widget",
                "/FT": "/Tx",
                "/T": "t13",
                "/V": "Monthly salary",
                "/Rect": [50, 425, 500, 445],
            }
        ),
        _Reference(
            {
                "/Subtype": "/Widget",
                "/FT": "/Btn",
                "/T": "print",
                "/V": "/Yes",
                "/Rect": [50, 20, 100, 40],
            }
        ),
    )
    reader = SimpleNamespace(
        is_encrypted=False,
        pages=[_Page("Employment agreement terms and conditions apply.", annotations)],
    )
    monkeypatch.setattr("app.documents.parser.PdfReader", lambda *_a, **_k: reader)

    pages = parse_document_pdf(b"%PDF-1.7 synthetic")

    assert "PDF form values in visual order:" in pages[0].text
    assert pages[0].text.index("Monthly salary") < pages[0].text.index(
        "3 800 EUR/month"
    )
    assert "print" not in pages[0].text
    assert "/Yes" not in pages[0].text


def test_page_chunking_is_deterministic_bounded_and_always_advances(monkeypatch):
    monkeypatch.setattr(settings, "APP_UPLOAD_CHUNK_MAX_CHARS", 40)
    monkeypatch.setattr(settings, "APP_UPLOAD_CHUNK_OVERLAP_CHARS", 15)
    document_id = uuid4()
    pages = (
        ExtractedDocumentPage(
            page_number=2,
            text="Short gap " + "x" * 120 + ". Final sentence.",
        ),
    )

    first = chunk_document_pages(document_id, pages)
    second = chunk_document_pages(document_id, pages)

    assert first == second
    assert all(chunk.page_number == 2 for chunk in first)
    assert all(len(chunk.text) <= 40 for chunk in first)
    assert [chunk.chunk_ordinal for chunk in first] == list(range(len(first)))
    assert len({chunk.chunk_id for chunk in first}) == len(first)
    assert all(len(chunk.plaintext_sha256) == 64 for chunk in first)
