from io import BytesIO
from uuid import uuid4

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.policies.chunker import chunk_policy_pages
from app.policies.models import ExtractedPolicyPage
from app.policies.parser import PolicyPdfError, parse_policy_pdf


def _text_pdf(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    stream = DecodedStreamObject()
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_text_native_pdf_is_extracted_without_ocr():
    content = _text_pdf(
        "Faculty may access their own department and internal records. "
        "Unknown roles receive public access in their own department."
    )

    pages = parse_policy_pdf(content)

    assert len(pages) == 1
    assert "Faculty may access" in pages[0].text


@pytest.mark.parametrize("content", [b"not a pdf", b"%PDF-invalid"])
def test_non_pdf_or_malformed_pdf_fails_closed(content):
    with pytest.raises(PolicyPdfError):
        parse_policy_pdf(content)


def test_page_aware_chunk_ids_are_deterministic(monkeypatch):
    monkeypatch.setattr("app.policies.chunker.settings.POLICY_CHUNK_MAX_CHARS", 200)
    monkeypatch.setattr("app.policies.chunker.settings.POLICY_CHUNK_OVERLAP_CHARS", 20)
    document_id = uuid4()
    pages = (
        ExtractedPolicyPage(
            page_number=1,
            text="ACCESS RULES:\n" + "Faculty access is limited. " * 30,
        ),
    )

    first = chunk_policy_pages(document_id, pages)
    second = chunk_policy_pages(document_id, pages)

    assert first == second
    assert len(first) > 1
    assert all(chunk.document_id == document_id for chunk in first)
    assert [chunk.ordinal for chunk in first] == list(range(1, len(first) + 1))

