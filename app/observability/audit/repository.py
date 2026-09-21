"""Append-only PostgreSQL repository isolated from institutional retrieval data."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import asyncpg
from pydantic import SecretStr, ValidationError

from app.core.config import _postgres_target, _postgres_username, settings
from app.core.types import Sha256Digest
from app.observability.audit.integrity import seal_audit_event, verify_audit_chain
from app.observability.audit.models import (
    AuditAppendReceipt,
    AuditArtifactReceipt,
    AuditChainAnchor,
    AuditChainVerification,
    AuditEventDraft,
    AuditEventEnvelope,
    EncryptedAuditArtifact,
    utc_now,
)


class AuditRepositoryError(RuntimeError):
    """Base class for authoritative audit-store failures."""


class AuditPersistenceError(AuditRepositoryError):
    """Raised when the durable append/read operation cannot complete."""


class AuditIntegrityError(AuditRepositoryError):
    """Raised when persisted audit data is malformed or fails chain verification."""


class AuditIdempotencyConflict(AuditRepositoryError):
    """Raised when one idempotency key is reused for different event content."""


def _asyncpg_url(database_url: str) -> str:
    return database_url.replace("postgresql+asyncpg://", "postgresql://", 1)


async def _initialize_audit_connection(connection: asyncpg.Connection) -> None:
    """Verify the dedicated role can append but cannot mutate historical events."""
    tables_exist = await connection.fetchval(
        """
        SELECT bool_and(to_regclass(name) IS NOT NULL)
        FROM unnest(ARRAY[
            'cora_audit.audit_events',
            'cora_audit.audit_artifacts',
            'cora_audit.audit_chain_anchors',
            'cora_audit.human_review_queue',
            'cora_audit.workflow_checkpoints',
            'cora_audit.audit_exports'
        ]) AS required(name)
        """
    )
    if not tables_exist:
        raise RuntimeError("One or more required Layer 9 audit tables are missing")

    privileges = await connection.fetchrow(
        """
        SELECT
            has_table_privilege(current_user, 'cora_audit.audit_events', 'SELECT')
                AS can_select,
            has_table_privilege(current_user, 'cora_audit.audit_events', 'INSERT')
                AS can_insert,
            has_table_privilege(current_user, 'cora_audit.audit_events', 'UPDATE')
                AS can_update,
            has_table_privilege(current_user, 'cora_audit.audit_events', 'DELETE')
                AS can_delete,
            has_table_privilege(current_user, 'cora_audit.audit_events', 'TRUNCATE')
                AS can_truncate,
            has_table_privilege(current_user, 'cora_audit.audit_artifacts', 'SELECT')
                AS can_select_artifacts,
            has_table_privilege(current_user, 'cora_audit.audit_artifacts', 'INSERT')
                AS can_insert_artifacts,
            has_table_privilege(current_user, 'cora_audit.audit_artifacts', 'UPDATE')
                AS can_update_artifacts,
            has_table_privilege(current_user, 'cora_audit.audit_artifacts', 'DELETE')
                AS can_delete_artifacts,
            has_table_privilege(current_user, 'cora_audit.audit_chain_anchors', 'INSERT')
                AS can_insert_anchors,
            has_table_privilege(current_user, 'cora_audit.audit_chain_anchors', 'UPDATE')
                AS can_update_anchors,
            has_table_privilege(current_user, 'cora_audit.audit_chain_anchors', 'DELETE')
                AS can_delete_anchors,
            has_table_privilege(current_user, 'cora_audit.human_review_queue', 'SELECT')
                AS can_select_reviews,
            has_table_privilege(current_user, 'cora_audit.human_review_queue', 'INSERT')
                AS can_insert_reviews,
            has_table_privilege(current_user, 'cora_audit.human_review_queue', 'UPDATE')
                AS can_update_reviews,
            has_table_privilege(current_user, 'cora_audit.human_review_queue', 'DELETE')
                AS can_delete_reviews,
            has_table_privilege(current_user, 'cora_audit.workflow_checkpoints', 'SELECT')
                AS can_select_checkpoints,
            has_table_privilege(current_user, 'cora_audit.workflow_checkpoints', 'INSERT')
                AS can_insert_checkpoints,
            has_table_privilege(current_user, 'cora_audit.workflow_checkpoints', 'UPDATE')
                AS can_update_checkpoints,
            has_table_privilege(current_user, 'cora_audit.workflow_checkpoints', 'DELETE')
                AS can_delete_checkpoints,
            has_table_privilege(current_user, 'cora_audit.audit_exports', 'INSERT')
                AS can_insert_exports,
            has_table_privilege(current_user, 'cora_audit.audit_exports', 'UPDATE')
                AS can_update_exports,
            has_table_privilege(current_user, 'cora_audit.audit_exports', 'DELETE')
                AS can_delete_exports,
            has_database_privilege(current_user, current_database(), 'CREATE')
                AS can_create_database_objects,
            has_schema_privilege(current_user, 'cora_audit', 'CREATE')
                AS can_create_schema_objects,
            role.rolsuper AS is_superuser,
            role.rolcreatedb AS can_create_databases,
            role.rolcreaterole AS can_create_roles,
            table_class.relowner = role.oid AS is_table_owner
        FROM pg_roles AS role
        CROSS JOIN pg_class AS table_class
        JOIN pg_namespace AS namespace
          ON namespace.oid = table_class.relnamespace
        WHERE role.rolname = current_user
          AND namespace.nspname = 'cora_audit'
          AND table_class.relname = 'audit_events'
        """
    )
    if privileges is None:
        raise RuntimeError("Unable to verify the audit runtime role")
    required = (
        "can_select",
        "can_insert",
        "can_select_artifacts",
        "can_insert_artifacts",
        "can_insert_anchors",
        "can_select_reviews",
        "can_insert_reviews",
        "can_update_reviews",
        "can_select_checkpoints",
        "can_insert_checkpoints",
        "can_update_checkpoints",
        "can_insert_exports",
    )
    if any(not privileges[name] for name in required):
        raise RuntimeError("Audit role is missing required Layer 9 privileges")
    forbidden = [
        name
        for name in (
            "can_update",
            "can_delete",
            "can_truncate",
            "can_update_artifacts",
            "can_delete_artifacts",
            "can_update_anchors",
            "can_delete_anchors",
            "can_delete_reviews",
            "can_delete_checkpoints",
            "can_update_exports",
            "can_delete_exports",
            "can_create_database_objects",
            "can_create_schema_objects",
            "is_superuser",
            "can_create_databases",
            "can_create_roles",
            "is_table_owner",
        )
        if privileges[name]
    ]
    if forbidden:
        raise RuntimeError(
            "Audit role has forbidden historical-mutation privileges: "
            + ", ".join(forbidden)
        )

    await connection.set_type_codec(
        "jsonb",
        schema="pg_catalog",
        encoder=json.dumps,
        decoder=json.loads,
        format="text",
    )


class AuditDatabasePool:
    """Lazy pool using only the separately configured authoritative audit store."""

    def __init__(self) -> None:
        self._pool: asyncpg.Pool | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._pool is not None:
            return
        async with self._lock:
            if self._pool is not None:
                return
            database_url = settings.AUDIT_DATABASE_URL.strip()
            if not database_url:
                raise AuditPersistenceError("AUDIT_DATABASE_URL is not configured")
            if _postgres_target(database_url) == _postgres_target(
                settings.DATABASE_URL
            ):
                raise AuditPersistenceError(
                    "The audit ledger must not reuse the institutional database target"
                )
            if _postgres_username(database_url) == _postgres_username(
                settings.DATABASE_URL
            ):
                raise AuditPersistenceError(
                    "The audit ledger must use dedicated database credentials"
                )
            try:
                self._pool = await asyncpg.create_pool(
                    dsn=_asyncpg_url(database_url),
                    min_size=settings.AUDIT_DATABASE_MIN_POOL_SIZE,
                    max_size=settings.AUDIT_DATABASE_MAX_POOL_SIZE,
                    timeout=settings.AUDIT_DATABASE_CONNECT_TIMEOUT_SECONDS,
                    command_timeout=settings.AUDIT_DATABASE_COMMAND_TIMEOUT_SECONDS,
                    ssl=(
                        None
                        if settings.AUDIT_DATABASE_SSL_MODE == "disable"
                        else settings.AUDIT_DATABASE_SSL_MODE
                    ),
                    server_settings={"application_name": "cora-agent-audit"},
                    init=_initialize_audit_connection,
                )
            except Exception as exc:
                raise AuditPersistenceError(
                    f"Audit database connection failed: {type(exc).__name__}"
                ) from exc

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[asyncpg.Connection]:
        await self.connect()
        if self._pool is None:
            raise AuditPersistenceError("Audit database pool was not initialized")
        async with self._pool.acquire() as connection:
            yield connection

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


class AuditRepository:
    """Allocate per-trace sequence numbers and append authenticated events."""

    def __init__(
        self,
        pool: AuditDatabasePool,
        *,
        clock: Callable[[], datetime] = utc_now,
        key: str | bytes | SecretStr | None = None,
        key_id: str | None = None,
    ) -> None:
        self._pool = pool
        self._clock = clock
        self._key = settings.AUDIT_HMAC_KEY if key is None else key
        self._key_id = key_id or settings.AUDIT_HMAC_KEY_ID

    @property
    def connection_pool(self) -> AuditDatabasePool:
        return self._pool

    @staticmethod
    def _event_from_payload(payload: object) -> AuditEventEnvelope:
        try:
            return AuditEventEnvelope.model_validate(payload)
        except ValidationError as exc:
            raise AuditIntegrityError("Persisted audit event is malformed") from exc

    @staticmethod
    def _draft_matches_event(
        draft: AuditEventDraft,
        event: AuditEventEnvelope,
    ) -> bool:
        event_data = event.model_dump(mode="json")
        semantic_draft = draft.model_dump(
            mode="json",
            exclude={"event_id", "occurred_at"},
        )
        return all(
            event_data[field] == value
            for field, value in semantic_draft.items()
        )

    @staticmethod
    def _receipt(event: AuditEventEnvelope, *, duplicate: bool) -> AuditAppendReceipt:
        return AuditAppendReceipt(
            trace_id=event.trace_id,
            event_id=event.event_id,
            sequence_number=event.sequence_number,
            event_mac=event.event_mac,
            persisted_at=event.persisted_at,
            duplicate=duplicate,
        )

    async def append(self, draft: AuditEventDraft) -> AuditAppendReceipt:
        """Atomically append one event; exact redelivery is idempotent."""
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    return await self.append_with_connection(connection, draft)
        except AuditRepositoryError:
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Audit append failed: {type(exc).__name__}"
            ) from exc

    async def append_with_connection(
        self,
        connection: asyncpg.Connection,
        draft: AuditEventDraft,
    ) -> AuditAppendReceipt:
        """Append inside a caller-owned transaction for atomic queue transitions."""
        await connection.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            draft.trace_id,
        )
        existing_payload = await connection.fetchval(
            """
            SELECT event_payload
            FROM cora_audit.audit_events
            WHERE trace_id = $1 AND idempotency_key = $2
            """,
            draft.trace_id,
            draft.idempotency_key,
        )
        if existing_payload is not None:
            existing = self._event_from_payload(existing_payload)
            if not self._draft_matches_event(draft, existing):
                raise AuditIdempotencyConflict(
                    "Idempotency key was reused for different audit content"
                )
            return self._receipt(existing, duplicate=True)

        previous = await connection.fetchrow(
            """
            SELECT sequence_number, event_mac
            FROM cora_audit.audit_events
            WHERE trace_id = $1
            ORDER BY sequence_number DESC
            LIMIT 1
            """,
            draft.trace_id,
        )
        sequence_number = 1 if previous is None else previous["sequence_number"] + 1
        previous_event_mac = None if previous is None else previous["event_mac"]
        event = seal_audit_event(
            draft,
            sequence_number=sequence_number,
            previous_event_mac=previous_event_mac,
            persisted_at=self._clock(),
            key=self._key,
            key_id=self._key_id,
        )
        await connection.execute(
            """
            INSERT INTO cora_audit.audit_events (
                event_id,
                trace_id,
                sequence_number,
                idempotency_key,
                event_type,
                occurred_at,
                persisted_at,
                key_id,
                previous_event_mac,
                event_mac,
                event_payload
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            """,
            event.event_id,
            event.trace_id,
            event.sequence_number,
            event.idempotency_key,
            event.event_type,
            event.occurred_at,
            event.persisted_at,
            event.key_id,
            event.previous_event_mac,
            event.event_mac,
            event.model_dump(mode="json"),
        )
        return self._receipt(event, duplicate=False)

    async def store_artifact(
        self,
        artifact: EncryptedAuditArtifact,
    ) -> AuditArtifactReceipt:
        """Persist immutable ciphertext; exact content-addressed replay is safe."""
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    existing = await connection.fetchrow(
                        """
                        SELECT trace_id, artifact_type, plaintext_sha256,
                               encryption_key_id, created_at
                        FROM cora_audit.audit_artifacts
                        WHERE artifact_id = $1
                        """,
                        artifact.artifact_id,
                    )
                    if existing is not None:
                        identity = (
                            existing["trace_id"],
                            existing["artifact_type"],
                            existing["plaintext_sha256"],
                            existing["encryption_key_id"],
                        )
                        expected = (
                            artifact.trace_id,
                            artifact.artifact_type,
                            artifact.plaintext_sha256,
                            artifact.encryption_key_id,
                        )
                        if identity != expected:
                            raise AuditIdempotencyConflict(
                                "Artifact identity conflicts with persisted metadata"
                            )
                        return AuditArtifactReceipt(
                            artifact=artifact.reference,
                            created_at=existing["created_at"],
                            duplicate=True,
                        )
                    await connection.execute(
                        """
                        INSERT INTO cora_audit.audit_artifacts (
                            artifact_id, trace_id, artifact_type, plaintext_sha256,
                            encryption_key_id, nonce, ciphertext, created_at
                        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                        """,
                        artifact.artifact_id,
                        artifact.trace_id,
                        artifact.artifact_type,
                        artifact.plaintext_sha256,
                        artifact.encryption_key_id,
                        artifact.nonce,
                        artifact.ciphertext,
                        artifact.created_at,
                    )
                    return AuditArtifactReceipt(
                        artifact=artifact.reference,
                        created_at=artifact.created_at,
                    )
        except AuditRepositoryError:
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Audit artifact append failed: {type(exc).__name__}"
            ) from exc

    async def read_artifact(self, artifact_id: object) -> EncryptedAuditArtifact:
        """Read ciphertext only; authorization and decryption belong to services."""
        try:
            async with self._pool.connection() as connection:
                row = await connection.fetchrow(
                    """
                    SELECT artifact_id, trace_id, artifact_type, plaintext_sha256,
                           encryption_key_id, nonce, ciphertext, created_at
                    FROM cora_audit.audit_artifacts
                    WHERE artifact_id = $1
                    """,
                    artifact_id,
                )
            if row is None:
                raise AuditIntegrityError("Audit artifact does not exist")
            return EncryptedAuditArtifact.model_validate(dict(row))
        except AuditRepositoryError:
            raise
        except (ValidationError, TypeError) as exc:
            raise AuditIntegrityError("Persisted audit artifact is malformed") from exc
        except Exception as exc:
            raise AuditPersistenceError(
                f"Audit artifact read failed: {type(exc).__name__}"
            ) from exc

    async def store_anchor(self, anchor: AuditChainAnchor) -> None:
        """Persist a database copy after the external manifest is durable."""
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    existing = await connection.fetchval(
                        """
                        SELECT anchor_payload
                        FROM cora_audit.audit_chain_anchors
                        WHERE anchor_id = $1
                        """,
                        anchor.anchor_id,
                    )
                    if existing is not None:
                        try:
                            persisted = AuditChainAnchor.model_validate(existing)
                        except ValidationError as exc:
                            raise AuditIntegrityError(
                                "Persisted audit anchor is malformed"
                            ) from exc
                        if persisted != anchor:
                            raise AuditIdempotencyConflict(
                                "Anchor ID conflicts with persisted commitment"
                            )
                        return
                    await connection.execute(
                        """
                        INSERT INTO cora_audit.audit_chain_anchors (
                            anchor_id, trace_id, event_count, head_event_mac,
                            anchored_at, key_id, anchor_mac, anchor_payload
                        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                        """,
                        anchor.anchor_id,
                        anchor.trace_id,
                        anchor.event_count,
                        anchor.head_event_mac,
                        anchor.anchored_at,
                        anchor.key_id,
                        anchor.anchor_mac,
                        anchor.model_dump(mode="json"),
                    )
        except AuditRepositoryError:
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Audit anchor append failed: {type(exc).__name__}"
            ) from exc

    async def read_anchor(self, anchor_id: object) -> AuditChainAnchor | None:
        """Read the database copy of one externally identified anchor."""
        try:
            async with self._pool.connection() as connection:
                payload = await connection.fetchval(
                    """
                    SELECT anchor_payload
                    FROM cora_audit.audit_chain_anchors
                    WHERE anchor_id = $1
                    """,
                    anchor_id,
                )
            if payload is None:
                return None
            return AuditChainAnchor.model_validate(payload)
        except ValidationError as exc:
            raise AuditIntegrityError("Persisted audit anchor is malformed") from exc
        except Exception as exc:
            raise AuditPersistenceError(
                f"Audit anchor read failed: {type(exc).__name__}"
            ) from exc

    async def record_export(
        self,
        *,
        export_id: object,
        trace_id: str,
        bundle_artifact_id: object,
        bundle_digest: Sha256Digest,
        exporter_actor_hmac: Sha256Digest,
        reason_digest: Sha256Digest,
        exported_at: datetime,
        event: AuditEventDraft,
    ) -> AuditAppendReceipt:
        """Atomically record export metadata and append its ledger event."""
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    existing = await connection.fetchrow(
                        """
                        SELECT trace_id, bundle_artifact_id, bundle_digest,
                               exporter_actor_hmac, reason_digest
                        FROM cora_audit.audit_exports
                        WHERE export_id = $1
                        """,
                        export_id,
                    )
                    if existing is not None:
                        persisted = (
                            existing["trace_id"],
                            existing["bundle_artifact_id"],
                            existing["bundle_digest"],
                            existing["exporter_actor_hmac"],
                            existing["reason_digest"],
                        )
                        expected = (
                            trace_id,
                            bundle_artifact_id,
                            bundle_digest,
                            exporter_actor_hmac,
                            reason_digest,
                        )
                        if persisted != expected:
                            raise AuditIdempotencyConflict(
                                "Export ID conflicts with persisted metadata"
                            )
                    else:
                        await connection.execute(
                            """
                            INSERT INTO cora_audit.audit_exports (
                                export_id, trace_id, bundle_artifact_id,
                                bundle_digest, exporter_actor_hmac,
                                reason_digest, exported_at
                            ) VALUES ($1, $2, $3, $4, $5, $6, $7)
                            """,
                            export_id,
                            trace_id,
                            bundle_artifact_id,
                            bundle_digest,
                            exporter_actor_hmac,
                            reason_digest,
                            exported_at,
                        )
                    return await self.append_with_connection(connection, event)
        except AuditRepositoryError:
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Audit export recording failed: {type(exc).__name__}"
            ) from exc

    async def read_trace(self, trace_id: str) -> tuple[AuditEventEnvelope, ...]:
        """Read one trace in authenticated sequence order."""
        if not trace_id.strip():
            raise ValueError("trace_id must not be empty")
        try:
            async with self._pool.connection() as connection:
                payloads = await connection.fetch(
                    """
                    SELECT event_payload
                    FROM cora_audit.audit_events
                    WHERE trace_id = $1
                    ORDER BY sequence_number ASC
                    """,
                    trace_id,
                )
            return tuple(
                self._event_from_payload(row["event_payload"])
                for row in payloads
            )
        except AuditRepositoryError:
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Audit read failed: {type(exc).__name__}"
            ) from exc

    async def verify_trace(
        self,
        trace_id: str,
        *,
        keys: Mapping[str, str | bytes | SecretStr],
        expected_event_count: int | None = None,
        expected_head_event_mac: Sha256Digest | None = None,
    ) -> AuditChainVerification:
        """Read and verify a trace, raising when persisted integrity is invalid."""
        events = await self.read_trace(trace_id)
        if not events:
            raise AuditIntegrityError("No persisted audit events exist for the trace")
        result = verify_audit_chain(
            events,
            keys=keys,
            expected_event_count=expected_event_count,
            expected_head_event_mac=expected_head_event_mac,
        )
        if not result.valid:
            raise AuditIntegrityError("Persisted audit chain verification failed")
        return result


audit_database_pool = AuditDatabasePool()
audit_repository = AuditRepository(audit_database_pool)
