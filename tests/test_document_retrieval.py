from contextlib import asynccontextmanager
from uuid import uuid4

import pytest

from app.documents.models import UploadedDocumentChunkRecord, UploadedDocumentContext
from app.documents.retrieval import (
    fuse_document_results,
    lexical_document_search,
    semantic_document_search,
)


def _context() -> UploadedDocumentContext:
    return UploadedDocumentContext(
        document_id=uuid4(),
        owner_user_id=uuid4(),
        thread_id=uuid4(),
        trace_id=uuid4(),
        sanitized_filename="agreement.pdf",
        content_sha256="a" * 64,
    )


def _record(number: int) -> UploadedDocumentChunkRecord:
    return UploadedDocumentChunkRecord(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_name="agreement.pdf",
        page_number=number,
        chunk_ordinal=number - 1,
        chunk_text=f"Clause text {number}",
        plaintext_sha256=f"{number:x}".rjust(64, "0"),
    )


class _Connection:
    def __init__(self) -> None:
        self.calls = []

    async def fetch(self, sql, *parameters):
        self.calls.append((sql, parameters))
        return []


class _Pool:
    def __init__(self) -> None:
        self.connection_value = _Connection()

    @asynccontextmanager
    async def connection(self):
        yield self.connection_value


@pytest.mark.asyncio
async def test_upload_lexical_sql_binds_owner_thread_trace_and_claim(monkeypatch):
    pool = _Pool()
    monkeypatch.setattr("app.documents.retrieval.application_database_pool", pool)
    context = _context()

    assert await lexical_document_search(context, "termination notice") == []

    sql, parameters = pool.connection_value.calls[0]
    assert "d.owner_user_id=$2" in sql
    assert "d.thread_id=$3" in sql
    assert "d.status='claimed'" in sql
    assert "d.claimed_trace_id=$4" in sql
    assert "d.expires_at>now()" in sql
    assert "websearch_to_tsquery('english', $5)" in sql
    assert parameters[:5] == (
        context.document_id,
        context.owner_user_id,
        context.thread_id,
        context.trace_id,
        "termination notice",
    )


@pytest.mark.asyncio
async def test_upload_semantic_sql_uses_vector_distance_without_post_filtering(
    monkeypatch,
):
    pool = _Pool()
    monkeypatch.setattr("app.documents.retrieval.application_database_pool", pool)
    monkeypatch.setattr(
        "app.documents.retrieval.embed_query",
        lambda _query: _async_value([0.0] * 1024),
    )
    context = _context()

    await semantic_document_search(context, "renewal")

    sql, parameters = pool.connection_value.calls[0]
    # Owner/document filters run before ranking so the approximate HNSW
    # index can never discard this document's chunks.
    assert "WITH candidates AS MATERIALIZED" in sql
    assert "c.embedding <=> $5 AS distance" in sql
    assert "ORDER BY distance, page_number, chunk_ordinal" in sql
    assert "ORDER BY c.embedding" not in sql
    assert "d.owner_user_id=$2" in sql
    assert "d.claimed_trace_id=$4" in sql
    assert len(parameters[4].to_list()) == 1024


async def _async_value(value):
    return value


def test_upload_rrf_math_deduplicates_and_sorts_deterministically():
    first, second, third = _record(1), _record(2), _record(3)

    fused = fuse_document_results(
        [first, second],
        [second, third],
        limit=3,
    )

    assert [item.chunk_id for item in fused] == [
        second.chunk_id,
        first.chunk_id,
        third.chunk_id,
    ]
