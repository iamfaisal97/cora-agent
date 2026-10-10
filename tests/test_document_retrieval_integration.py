"""Opt-in live verification of upload embeddings and trace-bound hybrid search."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import asyncpg
import pytest
from pgvector import Vector
from pgvector.asyncpg import register_vector

from app.application.database import application_database_pool
from app.core.config import settings
from app.documents.models import UploadedDocumentContext
from app.documents.retrieval import hybrid_document_search, semantic_document_search
from app.retrieval.semantic import embed_query


pytestmark = [
    pytest.mark.gateway_integration,
    pytest.mark.skipif(
        os.getenv("RUN_DOCUMENT_RETRIEVAL_INTEGRATION") != "1",
        reason=(
            "set RUN_DOCUMENT_RETRIEVAL_INTEGRATION=1 to verify upload retrieval"
        ),
    ),
]


def _asyncpg_url(value: str) -> str:
    return value.replace("postgresql+asyncpg://", "postgresql://", 1)


@pytest.mark.asyncio
async def test_live_upload_semantic_and_hybrid_retrieval_is_owner_trace_bound():
    if not settings.APP_DATABASE_URL or not settings.APP_DATABASE_MIGRATION_URL:
        pytest.fail("Both application database URLs must be configured")
    query = "termination notice"
    embedding = await embed_query(query)
    assert len(embedding) == 1024

    user_id = uuid4()
    thread_id = uuid4()
    document_id = uuid4()
    chunk_id = uuid4()
    trace_id = uuid4()
    now = datetime.now(UTC)
    ssl = (
        None
        if settings.APP_DATABASE_SSL_MODE == "disable"
        else settings.APP_DATABASE_SSL_MODE
    )
    migrator = await asyncpg.connect(
        _asyncpg_url(settings.APP_DATABASE_MIGRATION_URL), ssl=ssl
    )
    await register_vector(migrator)
    try:
        async with migrator.transaction():
            await migrator.execute(
                """
                INSERT INTO cora_app.users (
                    user_id, username_normalized, display_name, password_hash,
                    governance_roles, application_roles, department, tenant_id,
                    is_active, created_at, updated_at
                ) VALUES ($1,$2,'Document Integration','$argon2id$xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx',
                          ARRAY['employee'],ARRAY['chat_user'],'Legal','integration',TRUE,$3,$3)
                """,
                user_id,
                f"document.{user_id.hex[:12]}",
                now,
            )
            await migrator.execute(
                """
                INSERT INTO cora_app.uploaded_documents (
                    document_id, owner_user_id, thread_id, sanitized_filename,
                    media_type, size_bytes, content_sha256, status,
                    page_count, chunk_count, claimed_trace_id, claimed_at,
                    created_at, expires_at
                ) VALUES ($1,$2,$3,'agreement.pdf','application/pdf',100,$4,
                          'claimed',1,1,$5,$6,$6,$7)
                """,
                document_id,
                user_id,
                thread_id,
                "a" * 64,
                trace_id,
                now,
                now + timedelta(minutes=10),
            )
            await migrator.execute(
                """
                INSERT INTO cora_app.uploaded_document_chunks (
                    chunk_id, document_id, page_number, chunk_ordinal,
                    section_heading, chunk_text, plaintext_sha256,
                    embedding, created_at
                ) VALUES ($1,$2,1,0,'Termination',
                          'Termination requires thirty days written notice.',
                          $3,$4,$5)
                """,
                chunk_id,
                document_id,
                "b" * 64,
                Vector(embedding),
                now,
            )

        context = UploadedDocumentContext(
            document_id=document_id,
            owner_user_id=user_id,
            thread_id=thread_id,
            trace_id=trace_id,
            sanitized_filename="agreement.pdf",
            content_sha256="a" * 64,
        )
        semantic = await semantic_document_search(context, query)
        hybrid = await hybrid_document_search(context, query)

        assert semantic and semantic[0].chunk_id == chunk_id
        assert hybrid and hybrid[0].chunk_id == chunk_id
        denied = context.model_copy(update={"owner_user_id": uuid4()})
        assert await semantic_document_search(denied, query) == []
    finally:
        await application_database_pool.close()
        await migrator.execute(
            "DELETE FROM cora_app.uploaded_documents WHERE document_id=$1",
            document_id,
        )
        await migrator.execute("DELETE FROM cora_app.users WHERE user_id=$1", user_id)
        await migrator.close()
