"""Opt-in verification of the live cora_app database boundary."""

from __future__ import annotations

import os
import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import asyncpg
import pytest
from pgvector import Vector

from app.application.database import application_database_pool
from app.application.models import UploadedDocument
from app.application.repository import ApplicationRepositoryError, DocumentRepository
from app.core.config import settings


pytestmark = [
    pytest.mark.application_integration,
    pytest.mark.skipif(
        os.getenv("RUN_APPLICATION_POSTGRES_INTEGRATION") != "1",
        reason="set RUN_APPLICATION_POSTGRES_INTEGRATION=1 to verify cora_app",
    ),
]


def _asyncpg_url(value: str) -> str:
    return value.replace("postgresql+asyncpg://", "postgresql://", 1)


@pytest.mark.asyncio
async def test_live_application_schema_indexes_privileges_and_runtime_crud():
    if not settings.APP_DATABASE_URL or not settings.APP_DATABASE_MIGRATION_URL:
        pytest.fail("Both application database URLs must be configured")

    ssl = (
        None
        if settings.APP_DATABASE_SSL_MODE == "disable"
        else settings.APP_DATABASE_SSL_MODE
    )
    migrator = await asyncpg.connect(
        _asyncpg_url(settings.APP_DATABASE_MIGRATION_URL), ssl=ssl
    )
    required_tables = {
        "schema_migrations",
        "users",
        "invites",
        "sessions",
        "uploaded_documents",
        "uploaded_document_chunks",
        "workflow_runs",
        "workflow_events",
    }
    try:
        tables = {
            row["table_name"]
            for row in await migrator.fetch(
                """
                SELECT table_name FROM information_schema.tables
                WHERE table_schema='cora_app'
                """
            )
        }
        assert required_tables <= tables
        assert await migrator.fetchval(
            """
            SELECT EXISTS (
                SELECT 1 FROM cora_app.schema_migrations
                WHERE version='001_create_application_store'
            )
            """
        ) is True
        assert await migrator.fetchval(
            """
            SELECT EXISTS (
                SELECT 1 FROM cora_app.schema_migrations
                WHERE version='002_single_message_document_claims'
            )
            """
        ) is True
        assert await migrator.fetchval(
            """
            SELECT EXISTS (
                SELECT 1 FROM cora_app.schema_migrations
                WHERE version='003_email_style_usernames'
            )
            """
        ) is True
        claim_columns = {
            row["column_name"]
            for row in await migrator.fetch(
                """
                SELECT column_name FROM information_schema.columns
                WHERE table_schema='cora_app'
                  AND table_name='uploaded_documents'
                  AND column_name IN ('claimed_trace_id', 'claimed_at')
                """
            )
        }
        assert claim_columns == {"claimed_trace_id", "claimed_at"}
        assert await migrator.fetchval(
            """
            SELECT format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            WHERE a.attrelid='cora_app.uploaded_document_chunks'::regclass
              AND a.attname='embedding' AND NOT a.attisdropped
            """
        ) == "vector(1024)"
        index_definitions = {
            row["indexname"]: row["indexdef"]
            for row in await migrator.fetch(
                """
                SELECT indexname, indexdef FROM pg_indexes
                WHERE schemaname='cora_app'
                  AND tablename='uploaded_document_chunks'
                """
            )
        }
        assert any("USING hnsw" in value for value in index_definitions.values())
        assert any("USING gin" in value for value in index_definitions.values())
        assert await migrator.fetchval(
            """
            SELECT EXISTS (
                SELECT 1 FROM pg_indexes
                WHERE schemaname='cora_app'
                  AND indexname='uploaded_documents_claimed_trace_idx'
            )
            """
        ) is True
    finally:
        await migrator.close()

    try:
        async with application_database_pool.connection() as connection:
            transaction = connection.transaction()
            await transaction.start()
            try:
                now = datetime.now(UTC)
                user_id = uuid4()
                thread_id = uuid4()
                document_id = uuid4()
                trace_id = uuid4()
                await connection.execute(
                    """
                    INSERT INTO cora_app.users (
                        user_id, username_normalized, display_name, password_hash,
                        governance_roles, application_roles, department, tenant_id,
                        is_active, created_at, updated_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,TRUE,$9,$9)
                    """,
                    user_id,
                    f"integration.{user_id.hex[:12]}",
                    "Integration User",
                    "$argon2id$" + "x" * 40,
                    ["employee"],
                    ["chat_user"],
                    "Legal",
                    "integration-tenant",
                    now,
                )
                await connection.execute(
                    """
                    INSERT INTO cora_app.sessions (
                        token_hash, user_id, issued_at, expires_at, last_seen_at
                    ) VALUES ($1,$2,$3,$4,$3)
                    """,
                    "a" * 64,
                    user_id,
                    now,
                    now + timedelta(hours=1),
                )
                await connection.execute(
                    """
                    INSERT INTO cora_app.uploaded_documents (
                        document_id, owner_user_id, thread_id, sanitized_filename,
                        media_type, size_bytes, content_sha256, status,
                        created_at, expires_at
                    ) VALUES ($1,$2,$3,'contract.pdf','application/pdf',100,$4,
                              'uploaded',$5,$6)
                    """,
                    document_id,
                    user_id,
                    thread_id,
                    "b" * 64,
                    now,
                    now + timedelta(days=1),
                )
                await connection.execute(
                    """
                    INSERT INTO cora_app.uploaded_document_chunks (
                        chunk_id, document_id, page_number, chunk_ordinal,
                        chunk_text, plaintext_sha256, embedding, created_at
                    ) VALUES ($1,$2,1,0,'Termination clause text',$3,$4,$5)
                    """,
                    uuid4(),
                    document_id,
                    "c" * 64,
                    Vector([0.0] * 1024),
                    now,
                )
                assert await connection.fetchval(
                    """
                    SELECT search_vector IS NOT NULL
                    FROM cora_app.uploaded_document_chunks WHERE document_id=$1
                    """,
                    document_id,
                ) is True
                await connection.execute(
                    """
                    UPDATE cora_app.uploaded_documents
                    SET status='ready', page_count=1, chunk_count=1
                    WHERE document_id=$1 AND owner_user_id=$2
                    """,
                    document_id,
                    user_id,
                )
                assert await connection.fetchval(
                    """
                    SELECT count(*) FROM cora_app.uploaded_document_chunks c
                    JOIN cora_app.uploaded_documents d
                      ON d.document_id=c.document_id
                    WHERE d.document_id=$1 AND d.owner_user_id=$2
                      AND d.thread_id=$3 AND d.status='ready'
                      AND c.search_vector @@ websearch_to_tsquery('english', $4)
                    """,
                    document_id,
                    user_id,
                    thread_id,
                    "termination",
                ) == 1
                await connection.execute(
                    """
                    INSERT INTO cora_app.workflow_runs (
                        trace_id, owner_user_id, thread_id, status, started_at
                    ) VALUES ($1,$2,$3,'running',$4)
                    """,
                    trace_id,
                    user_id,
                    thread_id,
                    now,
                )
                claimed = await connection.fetchrow(
                    """
                    UPDATE cora_app.uploaded_documents
                    SET status='claimed', claimed_trace_id=$4, claimed_at=$5
                    WHERE document_id=$1 AND owner_user_id=$2 AND thread_id=$3
                      AND status='ready' AND expires_at>$5
                    RETURNING claimed_trace_id
                    """,
                    document_id,
                    user_id,
                    thread_id,
                    trace_id,
                    now,
                )
                assert claimed["claimed_trace_id"] == trace_id
                assert await connection.fetchrow(
                    """
                    UPDATE cora_app.uploaded_documents
                    SET status='claimed', claimed_trace_id=$4, claimed_at=$5
                    WHERE document_id=$1 AND owner_user_id=$2 AND thread_id=$3
                      AND status='ready' AND expires_at>$5
                    RETURNING document_id
                    """,
                    document_id,
                    user_id,
                    thread_id,
                    uuid4(),
                    now,
                ) is None
                await connection.execute(
                    """
                    INSERT INTO cora_app.workflow_events (
                        event_id, trace_id, sequence_number, schema_version,
                        event_type, status, occurred_at, safe_details
                    ) VALUES ($1,$2,1,'cora.run-event.v1','run_started',
                              'started',$3,$4)
                    """,
                    uuid4(),
                    trace_id,
                    now,
                    {"integration": True},
                )
                assert await connection.fetchval(
                    "SELECT count(*) FROM cora_app.workflow_events WHERE trace_id=$1",
                    trace_id,
                ) == 1
                assert not await connection.fetchval(
                    "SELECT has_table_privilege(current_user, 'cora_app.workflow_events', 'DELETE')"
                )
                assert not await connection.fetchval(
                    "SELECT has_schema_privilege(current_user, 'cora_app', 'CREATE')"
                )
            finally:
                await transaction.rollback()
    finally:
        await application_database_pool.close()


@pytest.mark.asyncio
async def test_live_document_claim_allows_exactly_one_concurrent_winner():
    ssl = (
        None
        if settings.APP_DATABASE_SSL_MODE == "disable"
        else settings.APP_DATABASE_SSL_MODE
    )
    migrator = await asyncpg.connect(
        _asyncpg_url(settings.APP_DATABASE_MIGRATION_URL), ssl=ssl
    )
    user_id = uuid4()
    document_id = uuid4()
    thread_id = uuid4()
    now = datetime.now(UTC)
    try:
        await migrator.execute(
            """
            INSERT INTO cora_app.users (
                user_id, username_normalized, display_name, password_hash,
                governance_roles, application_roles, department, tenant_id,
                is_active, created_at, updated_at
            ) VALUES ($1,$2,'Claim Integration',$3,ARRAY['employee'],
                      ARRAY['chat_user'],'Legal','integration',TRUE,$4,$4)
            """,
            user_id,
            f"claim.{user_id.hex[:12]}",
            "$argon2id$" + "x" * 40,
            now,
        )
        await migrator.execute(
            """
            INSERT INTO cora_app.uploaded_documents (
                document_id, owner_user_id, thread_id, sanitized_filename,
                media_type, size_bytes, content_sha256, status,
                page_count, chunk_count, created_at, expires_at
            ) VALUES ($1,$2,$3,'claim.pdf','application/pdf',100,$4,
                      'ready',1,1,$5,$6)
            """,
            document_id,
            user_id,
            thread_id,
            "d" * 64,
            now,
            now + timedelta(minutes=10),
        )
        repository = DocumentRepository()

        results = await asyncio.gather(
            *(
                repository.claim_ready_document(
                    document_id=document_id,
                    owner_user_id=user_id,
                    thread_id=thread_id,
                    trace_id=uuid4(),
                    claimed_at=now,
                )
                for _ in range(2)
            ),
            return_exceptions=True,
        )

        assert sum(isinstance(item, UploadedDocument) for item in results) == 1
        assert sum(isinstance(item, ApplicationRepositoryError) for item in results) == 1
    finally:
        await application_database_pool.close()
        await migrator.execute(
            "DELETE FROM cora_app.uploaded_documents WHERE document_id=$1",
            document_id,
        )
        await migrator.execute("DELETE FROM cora_app.users WHERE user_id=$1", user_id)
        await migrator.close()
