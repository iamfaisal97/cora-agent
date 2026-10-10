"""Bounded parser for text-native, user-uploaded PDF documents."""

from __future__ import annotations

import re
from io import BytesIO
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.config import settings
from app.documents.models import ExtractedDocumentPage


class DocumentPdfError(ValueError):
    pass


def _normalize_text(value: str) -> str:
    lines = [" ".join(line.replace("\x00", "").split()) for line in value.splitlines()]
    return "\n".join(line for line in lines if line).strip()


_GENERIC_FIELD_NAME = re.compile(r"^[tv]\d+$", re.IGNORECASE)


def _resolve_pdf_object(value: Any) -> Any:
    get_object = getattr(value, "get_object", None)
    return get_object() if callable(get_object) else value


def _form_text_value(value: Any) -> str:
    value = _resolve_pdf_object(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(
            item for item in (_form_text_value(part) for part in value) if item
        )
    return _normalize_text(value) if isinstance(value, str) else ""


def _extract_page_form_values(page: Any) -> tuple[str, ...]:
    """Return non-empty text/choice values in deterministic visual order."""

    page_get = getattr(page, "get", None)
    if not callable(page_get):
        return ()
    annotations = _resolve_pdf_object(page_get("/Annots", ())) or ()
    values: list[tuple[float, float, int, str]] = []
    for ordinal, reference in enumerate(annotations):
        try:
            annotation = _resolve_pdf_object(reference)
            if not hasattr(annotation, "get") or str(annotation.get("/Subtype")) != "/Widget":
                continue
            parent = _resolve_pdf_object(annotation.get("/Parent"))
            field = parent if hasattr(parent, "get") else annotation
            field_type = annotation.get("/FT", field.get("/FT"))
            if str(field_type) not in {"/Tx", "/Ch"}:
                continue
            text = _form_text_value(annotation.get("/V", field.get("/V")))
            if not text:
                continue

            label = _form_text_value(
                annotation.get(
                    "/TU",
                    field.get("/TU", annotation.get("/TM", field.get("/TM"))),
                )
            )
            if not label:
                name = _form_text_value(annotation.get("/T", field.get("/T")))
                if name and not _GENERIC_FIELD_NAME.fullmatch(name):
                    label = name
            rendered = f"{label}: {text}" if label and label != text else text

            rectangle = _resolve_pdf_object(annotation.get("/Rect", ())) or ()
            if len(rectangle) == 4:
                left = float(rectangle[0])
                top = float(rectangle[3])
            else:
                left = float(ordinal)
                top = 0.0
            values.append((-top, left, ordinal, rendered))
        except (AttributeError, KeyError, TypeError, ValueError):
            # A malformed optional widget must not hide otherwise extractable
            # page text. The enclosing PDF and total extracted text remain
            # subject to the parser's strict bounds.
            continue
    values.sort(key=lambda item: (item[0], item[1], item[2]))
    return tuple(item[3] for item in values)


def parse_document_pdf(content: bytes) -> tuple[ExtractedDocumentPage, ...]:
    if not content.startswith(b"%PDF-"):
        raise DocumentPdfError("Uploaded document is not a PDF")
    if len(content) > settings.APP_UPLOAD_MAX_BYTES:
        raise DocumentPdfError("PDF exceeds the configured upload limit")
    try:
        reader = PdfReader(BytesIO(content), strict=True)
    except (PdfReadError, OSError, ValueError) as exc:
        raise DocumentPdfError("PDF is malformed") from exc
    if reader.is_encrypted:
        raise DocumentPdfError("Encrypted PDFs are not supported")
    if not reader.pages:
        raise DocumentPdfError("PDF contains no pages")
    if len(reader.pages) > settings.APP_UPLOAD_MAX_PAGES:
        raise DocumentPdfError("PDF exceeds the configured page limit")

    pages: list[ExtractedDocumentPage] = []
    extracted_chars = 0
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = _normalize_text(page.extract_text() or "")
            form_values = _extract_page_form_values(page)
        except (KeyError, TypeError, ValueError) as exc:
            raise DocumentPdfError(
                f"Text extraction failed on page {page_number}"
            ) from exc
        if form_values:
            form_text = "PDF form values in visual order:\n" + "\n".join(form_values)
            text = f"{text}\n{form_text}".strip()
        if not text:
            continue
        extracted_chars += len(text)
        if extracted_chars > settings.APP_UPLOAD_MAX_EXTRACTED_CHARS:
            raise DocumentPdfError("Extracted PDF text exceeds the configured limit")
        pages.append(ExtractedDocumentPage(page_number=page_number, text=text))
    if not pages or extracted_chars < 50:
        raise DocumentPdfError(
            "PDF has no meaningful extractable text; OCR is required"
        )
    return tuple(pages)
