"""Encrypted workflow checkpoints and authorization-revalidated resumption."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timedelta
from uuid import NAMESPACE_URL, uuid5

from pydantic import SecretStr, ValidationError

from app.core.config import settings
from app.core.integrity import artifact_digest, canonical_json
from app.graph.state import UserContext
from app.observability.audit.access import require_audit_access
from app.observability.audit.chain import AuditChainService
from app.observability.audit.crypto import decrypt_audit_artifact
from app.observability.audit.models import (
    AuditArtifactReference,
    AuditCheckpoint,
    AuditEventDraft,
    AuditPrincipal,
    HumanReviewQueueItem,
    utc_now,
)
from app.observability.audit.repository import (
    AuditIdempotencyConflict,
    AuditIntegrityError,
    AuditPersistenceError,
    AuditRepository,
)


class CheckpointRepository:
    """Persist checkpoint state transitions atomically with their audit events."""

    def __init__(self, audit_repository: AuditRepository, *, clock=utc_now) -> None:
        self._audit = audit_repository
        self._pool = audit_repository.connection_pool
        self._clock = clock

    @staticmethod
    def _checkpoint(row: object) -> AuditCheckpoint:
        if row is None:
            raise AuditIntegrityError("Workflow checkpoint does not exist")
        try:
            values = dict(row)
            artifact_id = values.pop("state_artifact_id")
            values["state_artifact"] = AuditArtifactReference(
                artifact_id=artifact_id,
                artifact_type=values.pop("state_artifact_type"),
                sha256=values.pop("state_artifact_sha256"),
                storage_reference=f"audit-artifact://{artifact_id}",
                encryption_key_id=values.pop("state_artifact_key_id"),
            )
            return AuditCheckpoint.model_validate(values)
        except (KeyError, TypeError, ValidationError) as exc:
            raise AuditIntegrityError(
                "Persisted workflow checkpoint is malformed"
            ) from exc

    @staticmethod
    def _transition(
        current: AuditCheckpoint,
        **updates: object,
    ) -> AuditCheckpoint:
        values = current.model_dump()
        values.update(updates)
        return AuditCheckpoint.model_validate(values)

    @staticmethod
    def _require_single_update(status: str, operation: str) -> None:
        if status != "UPDATE 1":
            raise AuditIdempotencyConflict(
                f"Concurrent checkpoint {operation} was rejected"
            )

    @staticmethod
    def _validate_event(
        event: AuditEventDraft,
        checkpoint: AuditCheckpoint,
        expected_type: str,
    ) -> None:
        if (
            event.trace_id != checkpoint.source_trace_id
            or event.event_type != expected_type
        ):
            raise ValueError("Checkpoint event does not match its transition")

    @staticmethod
    def _select_sql(*, for_update: bool = False) -> str:
        lock = " FOR UPDATE OF checkpoint" if for_update else ""
        return (
            """
            SELECT checkpoint.checkpoint_id, checkpoint.source_trace_id,
                   checkpoint.state_artifact_id,
                   artifact.artifact_type AS state_artifact_type,
                   artifact.plaintext_sha256 AS state_artifact_sha256,
                   artifact.encryption_key_id AS state_artifact_key_id,
                   checkpoint.state_digest, checkpoint.status,
                   checkpoint.review_id, checkpoint.created_at,
                   checkpoint.authorized_at, checkpoint.resumption_trace_id,
                   checkpoint.claimed_at, checkpoint.lease_expires_at,
                   checkpoint.consumed_at, checkpoint.version
            FROM cora_audit.workflow_checkpoints AS checkpoint
            JOIN cora_audit.audit_artifacts AS artifact
              ON artifact.artifact_id = checkpoint.state_artifact_id
            WHERE checkpoint.checkpoint_id = $1
            """
            + lock
        )

    async def create(
        self,
        checkpoint: AuditCheckpoint,
        event: AuditEventDraft,
    ) -> AuditCheckpoint:
        if checkpoint.status != "interrupted":
            raise ValueError("New checkpoints must be interrupted")
        self._validate_event(event, checkpoint, "checkpoint_created")
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    existing_row = await connection.fetchrow(
                        self._select_sql(for_update=True),
                        checkpoint.checkpoint_id,
                    )
                    if existing_row is not None:
                        existing = self._checkpoint(existing_row)
                        identity_fields = {
                            "checkpoint_id",
                            "source_trace_id",
                            "state_artifact",
                            "state_digest",
                            "status",
                            "review_id",
                            "version",
                        }
                        if existing.model_dump(include=identity_fields) != (
                            checkpoint.model_dump(include=identity_fields)
                        ):
                            raise AuditIdempotencyConflict(
                                "Checkpoint ID conflicts with persisted state"
                            )
                        await self._audit.append_with_connection(connection, event)
                        return existing
                    await connection.execute(
                        """
                        INSERT INTO cora_audit.workflow_checkpoints (
                            checkpoint_id, source_trace_id, state_artifact_id,
                            state_digest, status, review_id, created_at, version
                        ) VALUES ($1, $2, $3, $4, 'interrupted', $5, $6, 1)
                        """,
                        checkpoint.checkpoint_id,
                        checkpoint.source_trace_id,
                        checkpoint.state_artifact.artifact_id,
                        checkpoint.state_digest,
                        checkpoint.review_id,
                        checkpoint.created_at,
                    )
                    await self._audit.append_with_connection(connection, event)
                    return checkpoint
        except (AuditIntegrityError, AuditIdempotencyConflict):
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Checkpoint creation failed: {type(exc).__name__}"
            ) from exc

    async def get(self, checkpoint_id: object) -> AuditCheckpoint:
        try:
            async with self._pool.connection() as connection:
                row = await connection.fetchrow(self._select_sql(), checkpoint_id)
            return self._checkpoint(row)
        except AuditIntegrityError:
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Checkpoint read failed: {type(exc).__name__}"
            ) from exc

    async def get_by_review_id(self, review_id: str) -> AuditCheckpoint:
        try:
            async with self._pool.connection() as connection:
                row = await connection.fetchrow(
                    self._select_sql().replace(
                        "WHERE checkpoint.checkpoint_id = $1",
                        "WHERE checkpoint.review_id = $1",
                    ),
                    review_id,
                )
            return self._checkpoint(row)
        except AuditIntegrityError:
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Checkpoint review lookup failed: {type(exc).__name__}"
            ) from exc

    async def authorize(
        self,
        checkpoint_id: object,
        review: HumanReviewQueueItem,
        event: AuditEventDraft,
        *,
        authorized_at: datetime | None = None,
    ) -> AuditCheckpoint:
        if review.status != "approved_for_rerun":
            raise AuditIdempotencyConflict(
                "Checkpoint requires an approved-for-rerun review decision"
            )
        timestamp = authorized_at or self._clock()
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    current = self._checkpoint(
                        await connection.fetchrow(
                            self._select_sql(for_update=True), checkpoint_id
                        )
                    )
                    self._validate_event(event, current, "checkpoint_authorized")
                    if current.source_trace_id != review.trace_id:
                        raise AuditIdempotencyConflict(
                            "Review and checkpoint trace identifiers do not match"
                        )
                    if current.status in {"authorized", "resuming", "consumed"}:
                        if current.review_id != review.review_id:
                            raise AuditIdempotencyConflict(
                                "Checkpoint was authorized by another review"
                            )
                        await self._audit.append_with_connection(connection, event)
                        return current
                    status = await connection.execute(
                        """
                        UPDATE cora_audit.workflow_checkpoints
                        SET status = 'authorized', review_id = $2,
                            authorized_at = $3, version = version + 1
                        WHERE checkpoint_id = $1 AND version = $4
                        """,
                        current.checkpoint_id,
                        review.review_id,
                        timestamp,
                        current.version,
                    )
                    self._require_single_update(status, "authorization")
                    await self._audit.append_with_connection(connection, event)
                    return self._transition(
                        current,
                        status="authorized",
                        review_id=review.review_id,
                        authorized_at=timestamp,
                        version=current.version + 1,
                    )
        except (AuditIntegrityError, AuditIdempotencyConflict):
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Checkpoint authorization failed: {type(exc).__name__}"
            ) from exc

    async def claim(
        self,
        checkpoint_id: object,
        *,
        resumption_trace_id: str,
        claimed_at: datetime,
        lease_expires_at: datetime,
        event: AuditEventDraft,
    ) -> AuditCheckpoint:
        if not resumption_trace_id.strip():
            raise ValueError("Resumption trace ID must not be empty")
        if lease_expires_at <= claimed_at:
            raise ValueError("Checkpoint lease must expire after it is claimed")
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    current = self._checkpoint(
                        await connection.fetchrow(
                            self._select_sql(for_update=True), checkpoint_id
                        )
                    )
                    self._validate_event(event, current, "checkpoint_claimed")
                    if current.source_trace_id == resumption_trace_id:
                        raise AuditIdempotencyConflict(
                            "Resumption must use a fresh trace identifier"
                        )
                    if current.status == "resuming":
                        if current.lease_expires_at is None or (
                            current.lease_expires_at > claimed_at
                        ):
                            raise AuditIdempotencyConflict(
                                "Checkpoint already has an active resumption lease"
                            )
                    elif current.status != "authorized":
                        raise AuditIdempotencyConflict(
                            "Only authorized checkpoints may be claimed"
                        )
                    status = await connection.execute(
                        """
                        UPDATE cora_audit.workflow_checkpoints
                        SET status = 'resuming', resumption_trace_id = $2,
                            claimed_at = $3, lease_expires_at = $4,
                            consumed_at = NULL, version = version + 1
                        WHERE checkpoint_id = $1 AND version = $5
                        """,
                        current.checkpoint_id,
                        resumption_trace_id,
                        claimed_at,
                        lease_expires_at,
                        current.version,
                    )
                    self._require_single_update(status, "claim")
                    await self._audit.append_with_connection(connection, event)
                    return self._transition(
                        current,
                        status="resuming",
                        resumption_trace_id=resumption_trace_id,
                        claimed_at=claimed_at,
                        lease_expires_at=lease_expires_at,
                        consumed_at=None,
                        version=current.version + 1,
                    )
        except (AuditIntegrityError, AuditIdempotencyConflict):
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Checkpoint claim failed: {type(exc).__name__}"
            ) from exc

    async def release(
        self,
        checkpoint_id: object,
        *,
        resumption_trace_id: str,
        event: AuditEventDraft,
    ) -> AuditCheckpoint:
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    current = self._checkpoint(
                        await connection.fetchrow(
                            self._select_sql(for_update=True), checkpoint_id
                        )
                    )
                    self._validate_event(event, current, "checkpoint_released")
                    if current.status == "authorized":
                        await self._audit.append_with_connection(connection, event)
                        return current
                    if (
                        current.status != "resuming"
                        or current.resumption_trace_id != resumption_trace_id
                    ):
                        raise AuditIdempotencyConflict(
                            "Only the active resumption lease may be released"
                        )
                    status = await connection.execute(
                        """
                        UPDATE cora_audit.workflow_checkpoints
                        SET status = 'authorized', resumption_trace_id = NULL,
                            claimed_at = NULL, lease_expires_at = NULL,
                            version = version + 1
                        WHERE checkpoint_id = $1 AND version = $2
                        """,
                        current.checkpoint_id,
                        current.version,
                    )
                    self._require_single_update(status, "release")
                    await self._audit.append_with_connection(connection, event)
                    return self._transition(
                        current,
                        status="authorized",
                        resumption_trace_id=None,
                        claimed_at=None,
                        lease_expires_at=None,
                        version=current.version + 1,
                    )
        except (AuditIntegrityError, AuditIdempotencyConflict):
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Checkpoint release failed: {type(exc).__name__}"
            ) from exc

    async def consume(
        self,
        checkpoint_id: object,
        *,
        resumption_trace_id: str,
        event: AuditEventDraft,
        consumed_at: datetime | None = None,
    ) -> AuditCheckpoint:
        timestamp = consumed_at or self._clock()
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    current = self._checkpoint(
                        await connection.fetchrow(
                            self._select_sql(for_update=True), checkpoint_id
                        )
                    )
                    self._validate_event(event, current, "checkpoint_consumed")
                    if current.status == "consumed":
                        if current.resumption_trace_id != resumption_trace_id:
                            raise AuditIdempotencyConflict(
                                "Checkpoint was consumed by another resumption"
                            )
                        await self._audit.append_with_connection(connection, event)
                        return current
                    if (
                        current.status != "resuming"
                        or current.resumption_trace_id != resumption_trace_id
                    ):
                        raise AuditIdempotencyConflict(
                            "Only the active resumption lease may be consumed"
                        )
                    status = await connection.execute(
                        """
                        UPDATE cora_audit.workflow_checkpoints
                        SET status = 'consumed', consumed_at = $2,
                            version = version + 1
                        WHERE checkpoint_id = $1 AND version = $3
                        """,
                        current.checkpoint_id,
                        timestamp,
                        current.version,
                    )
                    self._require_single_update(status, "consumption")
                    await self._audit.append_with_connection(connection, event)
                    return self._transition(
                        current,
                        status="consumed",
                        consumed_at=timestamp,
                        version=current.version + 1,
                    )
        except (AuditIntegrityError, AuditIdempotencyConflict):
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Checkpoint consumption failed: {type(exc).__name__}"
            ) from exc


class CheckpointResumptionService:
    """Claim one approved checkpoint and invoke a fresh governed workflow."""

    def __init__(
        self,
        repository: CheckpointRepository,
        audit_repository: AuditRepository,
        chain_service: AuditChainService,
        *,
        artifact_keys: dict[str, str | SecretStr],
        lease_seconds: int | None = None,
        clock=utc_now,
    ) -> None:
        resolved_lease_seconds = (
            settings.AUDIT_RESUMPTION_LEASE_SECONDS
            if lease_seconds is None
            else lease_seconds
        )
        if resolved_lease_seconds < 1:
            raise ValueError("Checkpoint lease must be at least one second")
        self._repository = repository
        self._audit = audit_repository
        self._chain = chain_service
        self._artifact_keys = artifact_keys
        self._lease_seconds = resolved_lease_seconds
        self._clock = clock

    async def prepare_fresh_rerun(
        self,
        checkpoint_id: object,
        principal: AuditPrincipal,
        verified_user_context: UserContext,
        *,
        new_trace_id: str,
    ) -> dict[str, object]:
        """Validate authorization and return a minimized, untrusted rerun seed."""
        require_audit_access(principal, "resume_workflow")
        if not verified_user_context.is_authorized:
            raise PermissionError("Fresh verified user authorization is required")
        checkpoint = await self._repository.get(checkpoint_id)
        resumable = checkpoint.status == "authorized" or (
            checkpoint.status == "resuming"
            and checkpoint.lease_expires_at is not None
            and checkpoint.lease_expires_at <= self._clock()
        )
        if not resumable:
            raise AuditIdempotencyConflict("Checkpoint is not available for resumption")
        if not new_trace_id.strip() or new_trace_id == checkpoint.source_trace_id:
            raise ValueError("Resumption requires a fresh non-empty trace identifier")
        artifact = await self._audit.read_artifact(
            checkpoint.state_artifact.artifact_id
        )
        plaintext = decrypt_audit_artifact(artifact, keys=self._artifact_keys)
        try:
            state = json.loads(plaintext)
        except (TypeError, json.JSONDecodeError) as exc:
            raise AuditIntegrityError("Checkpoint state is not valid JSON") from exc
        if artifact_digest(state) != checkpoint.state_digest:
            raise AuditIntegrityError("Checkpoint state digest mismatch")
        original_user = UserContext.model_validate(state.get("user_context"))
        if original_user.user_id != verified_user_context.user_id:
            raise PermissionError("Checkpoint user does not match current authorization")
        user_query = state.get("user_query")
        if not isinstance(user_query, str) or not user_query.strip():
            raise AuditIntegrityError("Checkpoint does not contain a valid user query")

        return {
            "trace_id": new_trace_id,
            "user_query": user_query,
            "user_context": verified_user_context.model_copy(
                update={"access_scope": None}
            ),
            "revision_count": 0,
            "evidence_packages": [],
            "audit_trace": [],
        }

    def _event(
        self,
        checkpoint: AuditCheckpoint,
        principal: AuditPrincipal,
        event_type: str,
        action: str,
        new_trace_id: str,
    ) -> AuditEventDraft:
        return AuditEventDraft(
            trace_id=checkpoint.source_trace_id,
            occurred_at=self._clock(),
            actor=principal.actor,
            event_type=event_type,
            action=action,
            policy_decisions=(f"resumption_trace_id={new_trace_id}",),
            idempotency_key=(
                f"{checkpoint.source_trace_id}:checkpoint:"
                f"{checkpoint.checkpoint_id}:{event_type}:{new_trace_id}"
            ),
        )

    async def resume(
        self,
        checkpoint_id: object,
        principal: AuditPrincipal,
        verified_user_context: UserContext,
        *,
        new_trace_id: str,
        invoke: Callable[[Mapping[str, object]], Awaitable[dict[str, object]]],
    ) -> dict[str, object]:
        """Run a fresh Planner-to-Governance workflow under an exclusive lease."""
        seed = await self.prepare_fresh_rerun(
            checkpoint_id,
            principal,
            verified_user_context,
            new_trace_id=new_trace_id,
        )
        checkpoint = await self._repository.get(checkpoint_id)
        claimed_at = self._clock()
        claim_event = self._event(
            checkpoint,
            principal,
            "checkpoint_claimed",
            "Authorized checkpoint claimed for a fresh governed rerun",
            new_trace_id,
        )
        await self._repository.claim(
            checkpoint_id,
            resumption_trace_id=new_trace_id,
            claimed_at=claimed_at,
            lease_expires_at=claimed_at + timedelta(seconds=self._lease_seconds),
            event=claim_event,
        )
        await self._chain.anchor_current_head(checkpoint.source_trace_id)
        try:
            result = await invoke(seed)
        except asyncio.CancelledError as exc:
            await self._release_after_failure(
                checkpoint,
                checkpoint_id,
                principal,
                new_trace_id,
                exc,
            )
            raise
        except Exception as exc:
            await self._release_after_failure(
                checkpoint,
                checkpoint_id,
                principal,
                new_trace_id,
                exc,
            )
            raise
        consumed_at = self._clock()
        consume_event = self._event(
            checkpoint,
            principal,
            "checkpoint_consumed",
            "Fresh governed rerun completed; checkpoint consumed",
            new_trace_id,
        ).model_copy(update={"occurred_at": consumed_at})
        await self._repository.consume(
            checkpoint_id,
            resumption_trace_id=new_trace_id,
            consumed_at=consumed_at,
            event=consume_event,
        )
        await self._chain.anchor_current_head(checkpoint.source_trace_id)
        return result

    async def _release_after_failure(
        self,
        checkpoint: AuditCheckpoint,
        checkpoint_id: object,
        principal: AuditPrincipal,
        new_trace_id: str,
        error: BaseException,
    ) -> None:
        """Best-effort release; an unreleased lease expires for crash recovery."""
        release_event = self._event(
            checkpoint,
            principal,
            "checkpoint_released",
            "Fresh governed rerun failed; checkpoint lease released",
            new_trace_id,
        ).model_copy(
            update={"policy_decisions": (f"error_type={type(error).__name__}",)}
        )
        try:
            await asyncio.shield(
                self._repository.release(
                    checkpoint_id,
                    resumption_trace_id=new_trace_id,
                    event=release_event,
                )
            )
            await asyncio.shield(
                self._chain.anchor_current_head(checkpoint.source_trace_id)
            )
        except Exception:
            # The durable lease remains bounded and can be reclaimed after expiry.
            return


def checkpoint_identity(trace_id: str, state_digest: str) -> object:
    return uuid5(
        NAMESPACE_URL,
        canonical_json(
            {
                "schema_version": "cora.audit-checkpoint-id.v1",
                "trace_id": trace_id,
                "state_digest": state_digest,
            }
        ),
    )
