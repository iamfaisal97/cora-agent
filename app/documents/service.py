"""Transactional orchestration for ephemeral PDF ingestion."""

from __future__ import annotations

import asyncio
import hashlib
import re
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

from app.application.models import UploadedDocument, UploadedDocumentChunk, utc_now
from app.application.repository import DocumentRepository
from app.core.config import settings
from app.documents.chunker import chunk_document_pages
from app.documents.embeddings import embed_document_texts
from app.documents.parser import parse_document_pdf


def sanitize_pdf_filename(filename: str | None) -> str:
    value = Path(filename or "document.pdf").name.replace("\x00", "")
    value = re.sub(r"[^A-Za-z0-9._ -]+", "_", value).strip(" .")
    if not value.lower().endswith(".pdf"):
        value = f"{value or 'document'}.pdf"
    return value[:255]


class DocumentIngestionService:
    def __init__(self, repository: DocumentRepository | None = None) -> None:
        self.repository = repository or DocumentRepository()

    async def ingest(
        self,
        *,
        owner_user_id: UUID,
        thread_id: UUID,
        filename: str | None,
        media_type: str | None,
        content: bytes,
    ) -> UploadedDocument:
        if media_type not in {"application/pdf", "application/octet-stream", None}:
            raise ValueError("Only PDF uploads are supported")
        if not content or len(content) > settings.APP_UPLOAD_MAX_BYTES:
            raise ValueError("PDF size is outside the configured upload limit")
        now = utc_now()
        await self.repository.purge_expired(at=now)
        document = UploadedDocument(
            document_id=uuid4(),
            owner_user_id=owner_user_id,
            thread_id=thread_id,
            sanitized_filename=sanitize_pdf_filename(filename),
            size_bytes=len(content),
            content_sha256=hashlib.sha256(content).hexdigest(),
            created_at=now,
            expires_at=now + timedelta(minutes=settings.APP_UPLOAD_TTL_MINUTES),
        )
        await self.repository.create_document(document)
        try:
            await self.repository.mark_indexing(
                document_id=document.document_id,
                owner_user_id=owner_user_id,
            )
            pages = parse_document_pdf(content)
            chunks = chunk_document_pages(document.document_id, pages)
            vectors = await embed_document_texts(tuple(chunk.text for chunk in chunks))
            stored_chunks = tuple(
                UploadedDocumentChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    page_number=chunk.page_number,
                    chunk_ordinal=chunk.chunk_ordinal,
                    section_heading=chunk.section_heading,
                    chunk_text=chunk.text,
                    plaintext_sha256=chunk.plaintext_sha256,
                    embedding=vector,
                    created_at=now,
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            )
            return await self.repository.finalize_indexing(
                owner_user_id=owner_user_id,
                chunks=stored_chunks,
                page_count=len(pages),
            )
        except asyncio.CancelledError:
            try:
                await self.repository.mark_failed(
                    document_id=document.document_id,
                    owner_user_id=owner_user_id,
                    failure_code="CancelledError",
                )
            except Exception:
                pass
            raise
        except Exception as exc:
            try:
                await self.repository.mark_failed(
                    document_id=document.document_id,
                    owner_user_id=owner_user_id,
                    failure_code=type(exc).__name__[:128],
                )
            except Exception:
                pass
            raise
