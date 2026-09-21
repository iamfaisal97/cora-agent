"""Deterministic, page-aware policy text chunking."""

from __future__ import annotations

import hashlib
import re
from uuid import UUID, uuid5

from app.core.config import settings
from app.policies.models import ExtractedPolicyPage, PolicyTextChunk


_CHUNK_NAMESPACE = UUID("7c19dcae-a150-4adf-a324-9334fe458b4a")


def _heading(line: str) -> bool:
    words = line.split()
    return bool(words) and len(line) <= 120 and (
        line.isupper() or (len(words) <= 12 and line.endswith(":"))
    )


def _split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n+", text) if part.strip()]
    pieces: list[str] = []
    for paragraph in paragraphs:
        while len(paragraph) > max_chars:
            boundary = paragraph.rfind(". ", 0, max_chars)
            if boundary < max_chars // 2:
                boundary = paragraph.rfind(" ", 0, max_chars)
            if boundary <= 0:
                boundary = max_chars
            pieces.append(paragraph[:boundary].strip())
            paragraph = paragraph[max(0, boundary - overlap):].strip()
        if paragraph:
            pieces.append(paragraph)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = piece if not current else f"{current}\n\n{piece}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def chunk_policy_pages(
    document_id: UUID,
    pages: tuple[ExtractedPolicyPage, ...],
) -> tuple[PolicyTextChunk, ...]:
    chunks: list[PolicyTextChunk] = []
    for page in pages:
        heading = next((line.rstrip(":") for line in page.text.splitlines() if _heading(line)), None)
        for ordinal, text in enumerate(
            _split_text(
                page.text,
                settings.POLICY_CHUNK_MAX_CHARS,
                settings.POLICY_CHUNK_OVERLAP_CHARS,
            ),
            start=1,
        ):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            chunk_id = uuid5(
                _CHUNK_NAMESPACE,
                f"{document_id}:{page.page_number}:{ordinal}:{digest}",
            )
            chunks.append(
                PolicyTextChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    page_number=page.page_number,
                    ordinal=ordinal,
                    section_heading=heading,
                    text=text,
                    plaintext_sha256=digest,
                )
            )
    return tuple(chunks)
