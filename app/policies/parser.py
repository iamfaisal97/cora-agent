"""Strict text-native PDF parser for policy documents."""

from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.config import settings
from app.policies.models import ExtractedPolicyPage


class PolicyPdfError(ValueError):
    pass


def _normalize_text(value: str) -> str:
    lines = [" ".join(line.replace("\x00", "").split()) for line in value.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def parse_policy_pdf(content: bytes) -> tuple[ExtractedPolicyPage, ...]:
    if not content.startswith(b"%PDF-"):
        raise PolicyPdfError("Uploaded policy is not a PDF")
    if len(content) > settings.POLICY_MAX_UPLOAD_BYTES:
        raise PolicyPdfError("Policy PDF exceeds the configured upload limit")
    try:
        reader = PdfReader(BytesIO(content), strict=True)
    except (PdfReadError, OSError, ValueError) as exc:
        raise PolicyPdfError("Policy PDF is malformed") from exc
    if reader.is_encrypted:
        raise PolicyPdfError("Encrypted policy PDFs are not supported")
    if not reader.pages:
        raise PolicyPdfError("Policy PDF contains no pages")
    if len(reader.pages) > settings.POLICY_MAX_PAGES:
        raise PolicyPdfError("Policy PDF exceeds the configured page limit")

    pages: list[ExtractedPolicyPage] = []
    blank_pages = 0
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = _normalize_text(page.extract_text() or "")
        except (KeyError, TypeError, ValueError) as exc:
            raise PolicyPdfError(f"Text extraction failed on page {page_number}") from exc
        if not text:
            blank_pages += 1
            continue
        pages.append(
            ExtractedPolicyPage(
                page_number=page_number,
                text=text,
                warnings=((f"{blank_pages} preceding blank pages",) if blank_pages else ()),
            )
        )
        blank_pages = 0
    if not pages or sum(len(page.text) for page in pages) < 50:
        raise PolicyPdfError("Policy PDF has no meaningful extractable text; OCR is required")
    if blank_pages and pages:
        last = pages[-1]
        pages[-1] = last.model_copy(
            update={"warnings": last.warnings + (f"{blank_pages} trailing blank pages",)}
        )
    return tuple(pages)
