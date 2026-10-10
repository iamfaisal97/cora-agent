"""Parameterized repositories for the isolated application database."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

import asyncpg
from pgvector import Vector

from app.application.database import (
    ApplicationDatabasePool,
    application_database_pool,
)
from app.application.models import (
    ApplicationUser,
    InviteRecord,
    SessionRecord,
    UploadedDocument,
    UploadedDocumentChunk,
    WorkflowEvent,
    WorkflowOutcome,
    WorkflowRun,
    WorkflowRunStatus,
)


class ApplicationRepositoryError(RuntimeError):
    """Raised when an application-store operation cannot satisfy its contract."""


class DocumentUnavailableError(ApplicationRepositoryError):
    """Raised when an upload cannot be claimed for the requested workflow."""


def _user(row) -> ApplicationUser:
    return ApplicationUser(
        user_id=row["user_id"],
        username_normalized=row["username_normalized"],
        display_name=row["display_name"],
        password_hash=row["password_hash"],
        governance_roles=tuple(row["governance_roles"]),
        application_roles=tuple(row["application_roles"]),
        department=row["department"],
        tenant_id=row["tenant_id"],
        is_active=row["is_active"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _invite(row) -> InviteRecord:
    return InviteRecord(
        invite_id=row["invite_id"],
        token_hash=row["token_hash"],
        display_name=row["display_name"],
        governance_roles=tuple(row["governance_roles"]),
        application_roles=tuple(row["application_roles"]),
        department=row["department"],
        tenant_id=row["tenant_id"],
        created_by_hmac=row["created_by_hmac"],
        created_at=row["created_at"],
        expires_at=row["expires_at"],
        redeemed_at=row["redeemed_at"],
        redeemed_user_id=row["redeemed_user_id"],
    )


def _session(row) -> SessionRecord:
    return SessionRecord(
        token_hash=row["token_hash"],
        user_id=row["user_id"],
        issued_at=row["issued_at"],
        expires_at=row["expires_at"],
        last_seen_at=row["last_seen_at"],
        revoked_at=row["revoked_at"],
    )


def _document(row) -> UploadedDocument:
    return UploadedDocument(**dict(row))


def _chunk(row) -> UploadedDocumentChunk:
    return UploadedDocumentChunk(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        page_number=row["page_number"],
        chunk_ordinal=row["chunk_ordinal"],
        section_heading=row["section_heading"],
        chunk_text=row["chunk_text"],
        plaintext_sha256=row["plaintext_sha256"],
        embedding=tuple(float(value) for value in row["embedding"]),
        created_at=row["created_at"],
    )


def _run(row) -> WorkflowRun:
    return WorkflowRun(**dict(row))


def _event(row) -> WorkflowEvent:
    return WorkflowEvent(**dict(row))


class IdentityRepository:
    def __init__(
        self, pool: ApplicationDatabasePool = application_database_pool
    ) -> None:
        self.pool = pool

    async def create_user(self, user: ApplicationUser) -> ApplicationUser:
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                INSERT INTO cora_app.users (
                    user_id, username_normalized, display_name, password_hash,
                    governance_roles, application_roles, department, tenant_id,
                    is_active, created_at, updated_at
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                RETURNING *
                """,
                user.user_id,
                user.username_normalized,
                user.display_name,
                user.password_hash,
                list(user.governance_roles),
                list(user.application_roles),
                user.department,
                user.tenant_id,
                user.is_active,
                user.created_at,
                user.updated_at,
            )
        if row is None:
            raise ApplicationRepositoryError("Application user was not persisted")
        return _user(row)

    async def get_user_by_username(
        self, username_normalized: str
    ) -> ApplicationUser | None:
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                SELECT * FROM cora_app.users
                WHERE username_normalized=$1
                """,
                username_normalized,
            )
        return None if row is None else _user(row)

    async def get_user_by_id(self, user_id: UUID) -> ApplicationUser | None:
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                SELECT * FROM cora_app.users
                WHERE user_id=$1
                """,
                user_id,
            )
        return None if row is None else _user(row)

    async def create_invite(self, invite: InviteRecord) -> InviteRecord:
        if invite.redeemed_at is not None:
            raise ValueError("New invites cannot already be redeemed")
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                INSERT INTO cora_app.invites (
                    invite_id, token_hash, display_name, governance_roles,
                    application_roles, department, tenant_id, created_by_hmac,
                    created_at, expires_at, redeemed_at, redeemed_user_id
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                RETURNING *
                """,
                invite.invite_id,
                invite.token_hash,
                invite.display_name,
                list(invite.governance_roles),
                list(invite.application_roles),
                invite.department,
                invite.tenant_id,
                invite.created_by_hmac,
                invite.created_at,
                invite.expires_at,
                invite.redeemed_at,
                invite.redeemed_user_id,
            )
        if row is None:
            raise ApplicationRepositoryError("Invite was not persisted")
        return _invite(row)

    async def get_active_invite(
        self, token_hash: str, *, at: datetime
    ) -> InviteRecord | None:
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                SELECT * FROM cora_app.invites
                WHERE token_hash=$1 AND redeemed_at IS NULL AND expires_at>$2
                """,
                token_hash,
                at,
            )
        return None if row is None else _invite(row)

    async def register_from_invite(
        self,
        *,
        user: ApplicationUser,
        invite_token_hash: str,
        redeemed_at: datetime,
    ) -> tuple[ApplicationUser, InviteRecord]:
        async with self.pool.connection() as connection:
            async with connection.transaction():
                claimed = await connection.fetchrow(
                    """
                    SELECT * FROM cora_app.invites
                    WHERE token_hash=$1 AND redeemed_at IS NULL AND expires_at>$2
                    FOR UPDATE
                    """,
                    invite_token_hash,
                    redeemed_at,
                )
                if claimed is None:
                    raise ApplicationRepositoryError(
                        "Invite is invalid, expired, or already redeemed"
                    )
                invite = _invite(claimed)
                if (
                    user.governance_roles != invite.governance_roles
                    or user.application_roles != invite.application_roles
                    or user.department != invite.department
                    or user.tenant_id != invite.tenant_id
                ):
                    raise ApplicationRepositoryError(
                        "User authorization attributes do not match the invite"
                    )
                user_row = await connection.fetchrow(
                    """
                    INSERT INTO cora_app.users (
                        user_id, username_normalized, display_name, password_hash,
                        governance_roles, application_roles, department, tenant_id,
                        is_active, created_at, updated_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                    RETURNING *
                    """,
                    user.user_id,
                    user.username_normalized,
                    user.display_name,
                    user.password_hash,
                    list(user.governance_roles),
                    list(user.application_roles),
                    user.department,
                    user.tenant_id,
                    user.is_active,
                    user.created_at,
                    user.updated_at,
                )
                invite_row = await connection.fetchrow(
                    """
                    UPDATE cora_app.invites
                    SET redeemed_at=$2, redeemed_user_id=$3
                    WHERE token_hash=$1 AND redeemed_at IS NULL
                    RETURNING *
                    """,
                    invite_token_hash,
                    redeemed_at,
                    user.user_id,
                )
        if user_row is None or invite_row is None:
            raise ApplicationRepositoryError("Invite registration was not persisted")
        return _user(user_row), _invite(invite_row)

    async def create_session(self, session: SessionRecord) -> SessionRecord:
        if session.revoked_at is not None:
            raise ValueError("New sessions cannot already be revoked")
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                INSERT INTO cora_app.sessions (
                    token_hash, user_id, issued_at, expires_at,
                    last_seen_at, revoked_at
                ) VALUES ($1,$2,$3,$4,$5,$6)
                RETURNING *
                """,
                session.token_hash,
                session.user_id,
                session.issued_at,
                session.expires_at,
                session.last_seen_at,
                session.revoked_at,
            )
        if row is None:
            raise ApplicationRepositoryError("Session was not persisted")
        return _session(row)

    async def get_active_session(
        self, token_hash: str, *, at: datetime
    ) -> tuple[SessionRecord, ApplicationUser] | None:
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                SELECT
                    s.token_hash, s.user_id, s.issued_at, s.expires_at,
                    s.last_seen_at, s.revoked_at,
                    u.username_normalized, u.display_name, u.password_hash,
                    u.governance_roles, u.application_roles, u.department,
                    u.tenant_id, u.is_active, u.created_at, u.updated_at
                FROM cora_app.sessions s
                JOIN cora_app.users u ON u.user_id=s.user_id
                WHERE s.token_hash=$1 AND s.revoked_at IS NULL
                  AND s.expires_at>$2 AND u.is_active
                """,
                token_hash,
                at,
            )
        if row is None:
            return None
        session = _session(row)
        return session, _user(row)

    async def touch_session(
        self, token_hash: str, *, last_seen_at: datetime
    ) -> bool:
        async with self.pool.connection() as connection:
            status = await connection.execute(
                """
                UPDATE cora_app.sessions SET last_seen_at=$2
                WHERE token_hash=$1 AND revoked_at IS NULL
                  AND expires_at>$2 AND last_seen_at<=$2
                """,
                token_hash,
                last_seen_at,
            )
        return status == "UPDATE 1"

    async def revoke_session(
        self, token_hash: str, *, revoked_at: datetime
    ) -> bool:
        async with self.pool.connection() as connection:
            status = await connection.execute(
                """
                UPDATE cora_app.sessions SET revoked_at=$2
                WHERE token_hash=$1 AND revoked_at IS NULL
                """,
                token_hash,
                revoked_at,
            )
        return status == "UPDATE 1"


class DocumentRepository:
    def __init__(
        self, pool: ApplicationDatabasePool = application_database_pool
    ) -> None:
        self.pool = pool

    async def create_document(self, document: UploadedDocument) -> UploadedDocument:
        if document.status != "uploaded":
            raise ValueError("New documents must have uploaded status")
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                INSERT INTO cora_app.uploaded_documents (
                    document_id, owner_user_id, thread_id, sanitized_filename,
                    media_type, size_bytes, content_sha256, status, page_count,
                    chunk_count, failure_code, claimed_trace_id, claimed_at,
                    created_at, expires_at
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
                RETURNING *
                """,
                document.document_id,
                document.owner_user_id,
                document.thread_id,
                document.sanitized_filename,
                document.media_type,
                document.size_bytes,
                document.content_sha256,
                document.status,
                document.page_count,
                document.chunk_count,
                document.failure_code,
                document.claimed_trace_id,
                document.claimed_at,
                document.created_at,
                document.expires_at,
            )
        if row is None:
            raise ApplicationRepositoryError("Uploaded document was not persisted")
        return _document(row)

    async def get_owned_document(
        self, document_id: UUID, owner_user_id: UUID
    ) -> UploadedDocument | None:
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                SELECT * FROM cora_app.uploaded_documents
                WHERE document_id=$1 AND owner_user_id=$2
                """,
                document_id,
                owner_user_id,
            )
        return None if row is None else _document(row)

    async def mark_indexing(
        self, *, document_id: UUID, owner_user_id: UUID
    ) -> UploadedDocument:
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                UPDATE cora_app.uploaded_documents
                SET status='indexing'
                WHERE document_id=$1 AND owner_user_id=$2 AND status='uploaded'
                RETURNING *
                """,
                document_id,
                owner_user_id,
            )
        if row is None:
            raise ApplicationRepositoryError("Document could not transition to indexing")
        return _document(row)

    async def store_chunks(
        self, *, owner_user_id: UUID, chunks: Sequence[UploadedDocumentChunk]
    ) -> None:
        if not chunks:
            raise ValueError("At least one document chunk is required")
        document_ids = {chunk.document_id for chunk in chunks}
        if len(document_ids) != 1:
            raise ValueError("Chunks must belong to exactly one document")
        document_id = next(iter(document_ids))
        async with self.pool.connection() as connection:
            async with connection.transaction():
                owned = await connection.fetchval(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM cora_app.uploaded_documents
                        WHERE document_id=$1 AND owner_user_id=$2
                          AND status IN ('uploaded', 'indexing')
                    )
                    """,
                    document_id,
                    owner_user_id,
                )
                if not owned:
                    raise ApplicationRepositoryError(
                        "Document is missing, not owned, or not indexable"
                    )
                await connection.executemany(
                    """
                    INSERT INTO cora_app.uploaded_document_chunks (
                        chunk_id, document_id, page_number, chunk_ordinal,
                        section_heading, chunk_text, plaintext_sha256,
                        embedding, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.document_id,
                            chunk.page_number,
                            chunk.chunk_ordinal,
                            chunk.section_heading,
                            chunk.chunk_text,
                            chunk.plaintext_sha256,
                            Vector(list(chunk.embedding)),
                            chunk.created_at,
                        )
                        for chunk in chunks
                    ],
                )

    async def mark_ready(
        self,
        *,
        document_id: UUID,
        owner_user_id: UUID,
        page_count: int,
        chunk_count: int,
    ) -> UploadedDocument:
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                UPDATE cora_app.uploaded_documents
                SET status='ready', page_count=$3, chunk_count=$4, failure_code=NULL
                WHERE document_id=$1 AND owner_user_id=$2
                  AND status IN ('uploaded', 'indexing')
                RETURNING *
                """,
                document_id,
                owner_user_id,
                page_count,
                chunk_count,
            )
        if row is None:
            raise ApplicationRepositoryError("Document could not transition to ready")
        return _document(row)

    async def finalize_indexing(
        self,
        *,
        owner_user_id: UUID,
        chunks: Sequence[UploadedDocumentChunk],
        page_count: int,
    ) -> UploadedDocument:
        """Atomically store all chunks and make their document retrievable."""
        if not chunks:
            raise ValueError("At least one document chunk is required")
        document_ids = {chunk.document_id for chunk in chunks}
        if len(document_ids) != 1:
            raise ValueError("Chunks must belong to exactly one document")
        document_id = next(iter(document_ids))
        async with self.pool.connection() as connection:
            async with connection.transaction():
                owned = await connection.fetchval(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM cora_app.uploaded_documents
                        WHERE document_id=$1 AND owner_user_id=$2
                          AND status='indexing'
                    )
                    """,
                    document_id,
                    owner_user_id,
                )
                if not owned:
                    raise ApplicationRepositoryError(
                        "Document is missing, not owned, or not indexing"
                    )
                await connection.executemany(
                    """
                    INSERT INTO cora_app.uploaded_document_chunks (
                        chunk_id, document_id, page_number, chunk_ordinal,
                        section_heading, chunk_text, plaintext_sha256,
                        embedding, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.document_id,
                            chunk.page_number,
                            chunk.chunk_ordinal,
                            chunk.section_heading,
                            chunk.chunk_text,
                            chunk.plaintext_sha256,
                            Vector(list(chunk.embedding)),
                            chunk.created_at,
                        )
                        for chunk in chunks
                    ],
                )
                row = await connection.fetchrow(
                    """
                    UPDATE cora_app.uploaded_documents
                    SET status='ready', page_count=$3, chunk_count=$4,
                        failure_code=NULL
                    WHERE document_id=$1 AND owner_user_id=$2
                      AND status='indexing'
                    RETURNING *
                    """,
                    document_id,
                    owner_user_id,
                    page_count,
                    len(chunks),
                )
                if row is None:
                    raise ApplicationRepositoryError(
                        "Document could not transition to ready"
                    )
        return _document(row)

    async def mark_failed(
        self, *, document_id: UUID, owner_user_id: UUID, failure_code: str
    ) -> UploadedDocument:
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                UPDATE cora_app.uploaded_documents
                SET status='failed', failure_code=$3
                WHERE document_id=$1 AND owner_user_id=$2
                  AND status IN ('uploaded', 'indexing')
                RETURNING *
                """,
                document_id,
                owner_user_id,
                failure_code,
            )
        if row is None:
            raise ApplicationRepositoryError("Document could not transition to failed")
        return _document(row)

    async def claim_ready_document(
        self,
        *,
        document_id: UUID,
        owner_user_id: UUID,
        thread_id: UUID,
        trace_id: UUID,
        claimed_at: datetime,
    ) -> UploadedDocument:
        """Atomically bind one ready upload to one workflow invocation."""
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                UPDATE cora_app.uploaded_documents
                SET status='claimed', claimed_trace_id=$4, claimed_at=$5
                WHERE document_id=$1 AND owner_user_id=$2 AND thread_id=$3
                  AND status='ready' AND expires_at>$5
                RETURNING *
                """,
                document_id,
                owner_user_id,
                thread_id,
                trace_id,
                claimed_at,
            )
        if row is None:
            raise DocumentUnavailableError(
                "Document is unavailable, expired, already used, or not owned"
            )
        return _document(row)

    async def release_document_claim(
        self,
        *,
        document_id: UUID,
        owner_user_id: UUID,
        thread_id: UUID,
        trace_id: UUID,
    ) -> bool:
        """Release exactly one trace-bound claim for later thread follow-ups."""

        async with self.pool.connection() as connection:
            status = await connection.execute(
                """
                UPDATE cora_app.uploaded_documents
                SET status='ready', claimed_trace_id=NULL, claimed_at=NULL
                WHERE document_id=$1 AND owner_user_id=$2 AND thread_id=$3
                  AND status='claimed' AND claimed_trace_id=$4
                """,
                document_id,
                owner_user_id,
                thread_id,
                trace_id,
            )
        return status == "UPDATE 1"

    async def list_owned_chunks(
        self, document_id: UUID, owner_user_id: UUID
    ) -> tuple[UploadedDocumentChunk, ...]:
        async with self.pool.connection() as connection:
            rows = await connection.fetch(
                """
                SELECT c.* FROM cora_app.uploaded_document_chunks c
                JOIN cora_app.uploaded_documents d ON d.document_id=c.document_id
                WHERE c.document_id=$1 AND d.owner_user_id=$2 AND d.status='ready'
                ORDER BY c.page_number, c.chunk_ordinal
                """,
                document_id,
                owner_user_id,
            )
        return tuple(_chunk(row) for row in rows)

    async def delete_owned_document(
        self, document_id: UUID, owner_user_id: UUID
    ) -> bool:
        async with self.pool.connection() as connection:
            status = await connection.execute(
                """
                DELETE FROM cora_app.uploaded_documents
                WHERE document_id=$1 AND owner_user_id=$2
                """,
                document_id,
                owner_user_id,
            )
        return status == "DELETE 1"

    async def purge_expired(self, *, at: datetime) -> int:
        async with self.pool.connection() as connection:
            status = await connection.execute(
                "DELETE FROM cora_app.uploaded_documents WHERE expires_at<=$1",
                at,
            )
        return int(status.rsplit(" ", 1)[-1])


class WorkflowRunRepository:
    def __init__(
        self, pool: ApplicationDatabasePool = application_database_pool
    ) -> None:
        self.pool = pool

    async def create_run(self, run: WorkflowRun) -> WorkflowRun:
        if run.status != "running":
            raise ValueError("New workflow runs must have running status")
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                INSERT INTO cora_app.workflow_runs (
                    trace_id, owner_user_id, thread_id, status, outcome,
                    started_at, completed_at
                ) VALUES ($1,$2,$3,$4,$5,$6,$7)
                RETURNING *
                """,
                run.trace_id,
                run.owner_user_id,
                run.thread_id,
                run.status,
                run.outcome,
                run.started_at,
                run.completed_at,
            )
        if row is None:
            raise ApplicationRepositoryError("Workflow run was not persisted")
        return _run(row)

    async def append_event(self, event: WorkflowEvent) -> WorkflowEvent:
        async with self.pool.connection() as connection:
            try:
                row = await connection.fetchrow(
                    """
                    INSERT INTO cora_app.workflow_events (
                        event_id, trace_id, sequence_number, schema_version,
                        event_type, node_name, status, occurred_at, safe_details
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                    ON CONFLICT (event_id) DO NOTHING
                    RETURNING *
                    """,
                    event.event_id,
                    event.trace_id,
                    event.sequence_number,
                    event.schema_version,
                    event.event_type,
                    event.node_name,
                    event.status,
                    event.occurred_at,
                    dict(event.safe_details),
                )
            except asyncpg.UniqueViolationError as exc:
                raise ApplicationRepositoryError(
                    "Workflow event sequence is already occupied"
                ) from exc
            if row is None:
                existing = await connection.fetchrow(
                    "SELECT * FROM cora_app.workflow_events WHERE event_id=$1",
                    event.event_id,
                )
                if existing is None or _event(existing) != event:
                    raise ApplicationRepositoryError(
                        "Workflow event idempotency conflict"
                    )
                return _event(existing)
        return _event(row)

    async def append_next_event(
        self,
        *,
        trace_id: UUID,
        event_id: UUID,
        event_type: str,
        node_name: str | None,
        status: str,
        occurred_at: datetime,
        safe_details: dict[str, object],
    ) -> WorkflowEvent:
        """Allocate and append the next event while locking the owning run."""
        async with self.pool.connection() as connection:
            async with connection.transaction():
                existing_trace = await connection.fetchval(
                    "SELECT trace_id FROM cora_app.workflow_runs WHERE trace_id=$1 FOR UPDATE",
                    trace_id,
                )
                if existing_trace is None:
                    raise ApplicationRepositoryError("Workflow run does not exist")
                sequence_number = await connection.fetchval(
                    """
                    SELECT COALESCE(MAX(sequence_number), 0) + 1
                    FROM cora_app.workflow_events WHERE trace_id=$1
                    """,
                    trace_id,
                )
                event = WorkflowEvent(
                    event_id=event_id,
                    trace_id=trace_id,
                    sequence_number=sequence_number,
                    event_type=event_type,
                    node_name=node_name,
                    status=status,
                    occurred_at=occurred_at,
                    safe_details=safe_details,
                )
                row = await connection.fetchrow(
                    """
                    INSERT INTO cora_app.workflow_events (
                        event_id, trace_id, sequence_number, schema_version,
                        event_type, node_name, status, occurred_at, safe_details
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                    RETURNING *
                    """,
                    event.event_id,
                    event.trace_id,
                    event.sequence_number,
                    event.schema_version,
                    event.event_type,
                    event.node_name,
                    event.status,
                    event.occurred_at,
                    dict(event.safe_details),
                )
        if row is None:
            raise ApplicationRepositoryError("Workflow event was not persisted")
        return _event(row)

    async def complete_run(
        self,
        *,
        trace_id: UUID,
        owner_user_id: UUID,
        status: WorkflowRunStatus,
        outcome: WorkflowOutcome,
        completed_at: datetime,
    ) -> WorkflowRun:
        if status == "running":
            raise ValueError("Completion requires a terminal workflow status")
        async with self.pool.connection() as connection:
            row = await connection.fetchrow(
                """
                UPDATE cora_app.workflow_runs
                SET status=$3, outcome=$4, completed_at=$5
                WHERE trace_id=$1 AND owner_user_id=$2 AND status='running'
                RETURNING *
                """,
                trace_id,
                owner_user_id,
                status,
                outcome,
                completed_at,
            )
        if row is None:
            raise ApplicationRepositoryError("Workflow run could not be completed")
        return _run(row)

    async def get_owned_run(
        self, trace_id: UUID, owner_user_id: UUID
    ) -> tuple[WorkflowRun, tuple[WorkflowEvent, ...]] | None:
        async with self.pool.connection() as connection:
            run_row = await connection.fetchrow(
                """
                SELECT * FROM cora_app.workflow_runs
                WHERE trace_id=$1 AND owner_user_id=$2
                """,
                trace_id,
                owner_user_id,
            )
            if run_row is None:
                return None
            event_rows = await connection.fetch(
                """
                SELECT * FROM cora_app.workflow_events
                WHERE trace_id=$1 ORDER BY sequence_number
                """,
                trace_id,
            )
        return _run(run_row), tuple(_event(row) for row in event_rows)
