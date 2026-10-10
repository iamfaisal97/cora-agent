import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from app.application.models import UploadedDocument
from app.documents.models import DocumentTextChunk, ExtractedDocumentPage
from app.documents.service import DocumentIngestionService, sanitize_pdf_filename


NOW = datetime(2026, 9, 21, tzinfo=UTC)


class _Repository:
    def __init__(self) -> None:
        self.created = None
        self.finalized = None
        self.failed = None

    async def purge_expired(self, *, at):
        return 0

    async def create_document(self, document):
        self.created = document
        return document

    async def mark_indexing(self, **_kwargs):
        return None

    async def finalize_indexing(self, *, owner_user_id, chunks, page_count):
        self.finalized = (owner_user_id, chunks, page_count)
        return self.created.model_copy(
            update={
                "status": "ready",
                "page_count": page_count,
                "chunk_count": len(chunks),
            }
        )

    async def mark_failed(self, **kwargs):
        self.failed = kwargs
        return None


def test_filename_sanitization_drops_paths_and_non_pdf_suffixes():
    assert sanitize_pdf_filename("../../Board:Terms.docx") == "Board_Terms.docx.pdf"
    assert sanitize_pdf_filename(None) == "document.pdf"


@pytest.mark.asyncio
async def test_ingestion_persists_only_digest_chunks_and_index_metadata(monkeypatch):
    repository = _Repository()
    document_id = uuid4()
    page = ExtractedDocumentPage(page_number=1, text="Contract terms " * 8)
    chunk = DocumentTextChunk(
        chunk_id=uuid4(),
        document_id=document_id,
        page_number=1,
        chunk_ordinal=0,
        text="Contract terms " * 8,
        plaintext_sha256="b" * 64,
    )
    monkeypatch.setattr("app.documents.service.uuid4", lambda: document_id)
    monkeypatch.setattr("app.documents.service.utc_now", lambda: NOW)
    monkeypatch.setattr("app.documents.service.parse_document_pdf", lambda _raw: (page,))
    monkeypatch.setattr(
        "app.documents.service.chunk_document_pages", lambda _document, _pages: (chunk,)
    )
    monkeypatch.setattr(
        "app.documents.service.embed_document_texts",
        lambda _texts: _async_vectors(((0.0,) * 1024,)),
    )
    raw_pdf = b"%PDF-1.7 raw bytes that must not be retained"

    result = await DocumentIngestionService(repository).ingest(
        owner_user_id=uuid4(),
        thread_id=uuid4(),
        filename="../Agreement.pdf",
        media_type="application/pdf",
        content=raw_pdf,
    )

    assert isinstance(result, UploadedDocument)
    assert result.status == "ready"
    assert repository.created.content_sha256 != raw_pdf.decode()
    assert raw_pdf not in repr(repository.created).encode()
    assert repository.finalized[2] == 1
    assert len(repository.finalized[1][0].embedding) == 1024


@pytest.mark.asyncio
async def test_ingestion_marks_document_failed_when_parsing_fails(monkeypatch):
    repository = _Repository()
    monkeypatch.setattr("app.documents.service.utc_now", lambda: NOW)
    monkeypatch.setattr(
        "app.documents.service.parse_document_pdf",
        lambda _raw: (_ for _ in ()).throw(ValueError("malformed")),
    )

    with pytest.raises(ValueError, match="malformed"):
        await DocumentIngestionService(repository).ingest(
            owner_user_id=uuid4(),
            thread_id=uuid4(),
            filename="Agreement.pdf",
            media_type="application/pdf",
            content=b"%PDF-1.7 malformed",
        )

    assert repository.failed["failure_code"] == "ValueError"
    assert repository.finalized is None


@pytest.mark.asyncio
async def test_ingestion_records_cancellation_and_does_not_swallow_it(monkeypatch):
    repository = _Repository()
    monkeypatch.setattr("app.documents.service.utc_now", lambda: NOW)
    monkeypatch.setattr(
        "app.documents.service.parse_document_pdf",
        lambda _raw: (_ for _ in ()).throw(asyncio.CancelledError()),
    )

    with pytest.raises(asyncio.CancelledError):
        await DocumentIngestionService(repository).ingest(
            owner_user_id=uuid4(),
            thread_id=uuid4(),
            filename="Agreement.pdf",
            media_type="application/pdf",
            content=b"%PDF-1.7 cancelled",
        )

    assert repository.failed["failure_code"] == "CancelledError"


async def _async_vectors(value):
    return value
