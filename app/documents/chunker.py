"""Deterministic page-aware chunking for user-uploaded documents."""

from __future__ import annotations

import hashlib
import re
from uuid import UUID, uuid5

from app.core.config import settings
from app.documents.models import DocumentTextChunk, ExtractedDocumentPage


_CHUNK_NAMESPACE = UUID("9eea4525-dbbb-4265-8e66-182288995820")


def _split(text: str) -> list[str]:
    maximum = settings.APP_UPLOAD_CHUNK_MAX_CHARS
    overlap = settings.APP_UPLOAD_CHUNK_OVERLAP_CHARS
    remaining = text.strip()
    chunks: list[str] = []
    while len(remaining) > maximum:
        boundary = remaining.rfind(". ", 0, maximum)
        if boundary < maximum // 2:
            boundary = remaining.rfind(" ", 0, maximum)
        if boundary <= 0:
            boundary = maximum
        piece = remaining[:boundary].strip()
        if piece:
            chunks.append(piece)
        # Preserve overlap when possible, but always consume input. Without
        # this guard, a very early whitespace boundary could leave
        # ``remaining`` unchanged and loop forever.
        advance = boundary - overlap if boundary > overlap else boundary
        remaining = remaining[max(1, advance):].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _heading(text: str) -> str | None:
    for line in re.split(r"\n+", text):
        candidate = line.strip().rstrip(":")
        if candidate and len(candidate) <= 120 and len(candidate.split()) <= 12:
            return candidate
    return None


def chunk_document_pages(
    document_id: UUID,
    pages: tuple[ExtractedDocumentPage, ...],
) -> tuple[DocumentTextChunk, ...]:
    chunks: list[DocumentTextChunk] = []
    for page in pages:
        heading = _heading(page.text)
        for ordinal, text in enumerate(_split(page.text)):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            chunks.append(
                DocumentTextChunk(
                    chunk_id=uuid5(
                        _CHUNK_NAMESPACE,
                        f"{document_id}:{page.page_number}:{ordinal}:{digest}",
                    ),
                    document_id=document_id,
                    page_number=page.page_number,
                    chunk_ordinal=ordinal,
                    section_heading=heading,
                    text=text,
                    plaintext_sha256=digest,
                )
            )
    if not chunks:
        raise ValueError("PDF produced no indexable chunks")
    return tuple(chunks)
