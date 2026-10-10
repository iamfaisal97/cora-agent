"""Durable, access-controlled human-review queue and decisions."""

from __future__ import annotations

from datetime import datetime

from pydantic import ValidationError

from app.observability.audit.access import require_audit_access
from app.observability.audit.models import (
    AuditAppendReceipt,
    AuditArtifactReference,
    AuditEventDraft,
    AuditPrincipal,
    HumanReviewDecision,
    HumanReviewQueueItem,
    utc_now,
)
from app.observability.audit.repository import (
    AuditIdempotencyConflict,
    AuditIntegrityError,
    AuditPersistenceError,
    AuditRepository,
)


class HumanReviewRepository:
    """Persist queue transitions and their audit events in one transaction."""

    def __init__(
        self,
        audit_repository: AuditRepository,
        *,
        clock=utc_now,
    ) -> None:
        self._audit = audit_repository
        self._pool = audit_repository.connection_pool
        self._clock = clock

    @staticmethod
    def _require_single_update(status: str, operation: str) -> None:
        if status != "UPDATE 1":
            raise AuditIdempotencyConflict(
                f"Concurrent human-review {operation} was rejected"
            )

    @staticmethod
    def _transition(
        current: HumanReviewQueueItem,
        **updates: object,
    ) -> HumanReviewQueueItem:
        values = current.model_dump()
        values.update(updates)
        return HumanReviewQueueItem.model_validate(values)

    @staticmethod
    def _item(row: object) -> HumanReviewQueueItem:
        if row is None:
            raise AuditIntegrityError("Human-review request does not exist")
        try:
            values = dict(row)
            artifact_id = values.pop("request_artifact_id")
            values["request_artifact"] = AuditArtifactReference(
                artifact_id=artifact_id,
                artifact_type=values.pop("request_artifact_type"),
                sha256=values.pop("request_artifact_sha256"),
                storage_reference=(
                    f"audit-artifact://{artifact_id}"
                ),
                encryption_key_id=values.pop("request_artifact_key_id"),
            )
            decision_artifact_id = values.pop("decision_artifact_id")
            decision_artifact_type = values.pop("decision_artifact_type")
            decision_artifact_sha256 = values.pop("decision_artifact_sha256")
            decision_artifact_key_id = values.pop("decision_artifact_key_id")
            values["decision_artifact"] = (
                AuditArtifactReference(
                    artifact_id=decision_artifact_id,
                    artifact_type=decision_artifact_type,
                    sha256=decision_artifact_sha256,
                    storage_reference=f"audit-artifact://{decision_artifact_id}",
                    encryption_key_id=decision_artifact_key_id,
                )
                if decision_artifact_id is not None
                else None
            )
            return HumanReviewQueueItem.model_validate(values)
        except (KeyError, TypeError, ValidationError) as exc:
            raise AuditIntegrityError("Persisted human-review item is malformed") from exc

    @staticmethod
    def _select_sql(*, for_update: bool = False) -> str:
        lock = " FOR UPDATE OF review" if for_update else ""
        return (
            """
            SELECT review.review_id, review.trace_id, review.request_artifact_id,
                   artifact.artifact_type AS request_artifact_type,
                   artifact.plaintext_sha256 AS request_artifact_sha256,
                   artifact.encryption_key_id AS request_artifact_key_id,
                   review.request_digest, review.status,
                   review.assigned_reviewer, review.decision,
                   review.decision_artifact_id,
                   decision_artifact.artifact_type AS decision_artifact_type,
                   decision_artifact.plaintext_sha256 AS decision_artifact_sha256,
                   decision_artifact.encryption_key_id AS decision_artifact_key_id,
                   review.decision_digest, review.requested_at,
                   review.assigned_at, review.decided_at, review.version
            FROM cora_audit.human_review_queue AS review
            JOIN cora_audit.audit_artifacts AS artifact
              ON artifact.artifact_id = review.request_artifact_id
            LEFT JOIN cora_audit.audit_artifacts AS decision_artifact
              ON decision_artifact.artifact_id = review.decision_artifact_id
            WHERE review.review_id = $1
            """
            + lock
        )

    async def enqueue(
        self,
        item: HumanReviewQueueItem,
        event: AuditEventDraft,
    ) -> HumanReviewQueueItem:
        if item.status != "pending":
            raise ValueError("New human-review queue items must be pending")
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    existing = await connection.fetchrow(
                        self._select_sql(for_update=True), item.review_id
                    )
                    if existing is not None:
                        persisted = self._item(existing)
                        if persisted != item:
                            raise AuditIdempotencyConflict(
                                "Review ID conflicts with persisted request"
                            )
                        await self._audit.append_with_connection(connection, event)
                        return persisted
                    await connection.execute(
                        """
                        INSERT INTO cora_audit.human_review_queue (
                            review_id, trace_id, request_artifact_id, request_digest,
                            status, requested_at, version
                        ) VALUES ($1, $2, $3, $4, 'pending', $5, 1)
                        """,
                        item.review_id,
                        item.trace_id,
                        item.request_artifact.artifact_id,
                        item.request_digest,
                        item.requested_at,
                    )
                    await self._audit.append_with_connection(connection, event)
                    return item
        except (AuditIntegrityError, AuditIdempotencyConflict):
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Human-review enqueue failed: {type(exc).__name__}"
            ) from exc

    async def get(self, review_id: str) -> HumanReviewQueueItem:
        try:
            async with self._pool.connection() as connection:
                row = await connection.fetchrow(self._select_sql(), review_id)
            return self._item(row)
        except AuditIntegrityError:
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Human-review read failed: {type(exc).__name__}"
            ) from exc

    async def assign(
        self,
        review_id: str,
        principal: AuditPrincipal,
        event: AuditEventDraft,
        *,
        assigned_at: datetime | None = None,
    ) -> tuple[HumanReviewQueueItem, AuditAppendReceipt]:
        require_audit_access(principal, "assign_review")
        timestamp = assigned_at or self._clock()
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    current = self._item(
                        await connection.fetchrow(
                            self._select_sql(for_update=True), review_id
                        )
                    )
                    if current.status == "assigned":
                        if current.assigned_reviewer != principal.actor:
                            raise AuditIdempotencyConflict(
                                "Review is already assigned to another reviewer"
                            )
                        receipt = await self._audit.append_with_connection(
                            connection, event
                        )
                        return current, receipt
                    if current.status != "pending":
                        raise AuditIdempotencyConflict(
                            "Only pending reviews may be assigned"
                        )
                    status = await connection.execute(
                        """
                        UPDATE cora_audit.human_review_queue
                        SET status = 'assigned', assigned_reviewer = $2,
                            assigned_at = $3, version = version + 1
                        WHERE review_id = $1 AND version = $4
                        """,
                        review_id,
                        principal.actor.model_dump(mode="json"),
                        timestamp,
                        current.version,
                    )
                    self._require_single_update(status, "assignment")
                    receipt = await self._audit.append_with_connection(connection, event)
                    return self._transition(
                        current,
                        status="assigned",
                        assigned_reviewer=principal.actor,
                        assigned_at=timestamp,
                        version=current.version + 1,
                    ), receipt
        except (AuditIntegrityError, AuditIdempotencyConflict):
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Human-review assignment failed: {type(exc).__name__}"
            ) from exc

    async def decide(
        self,
        decision: HumanReviewDecision,
        decision_artifact: AuditArtifactReference,
        principal: AuditPrincipal,
        event: AuditEventDraft,
    ) -> tuple[HumanReviewQueueItem, AuditAppendReceipt]:
        require_audit_access(principal, "decide_review")
        if decision.reviewer != principal.actor:
            raise AuditIdempotencyConflict(
                "Decision reviewer does not match the authorized principal"
            )
        try:
            async with self._pool.connection() as connection:
                async with connection.transaction():
                    current = self._item(
                        await connection.fetchrow(
                            self._select_sql(for_update=True), decision.review_id
                        )
                    )
                    if current.status in {"approved_for_rerun", "rejected"}:
                        if (
                            current.decision != decision.decision
                            or current.decision_digest != decision_artifact.sha256
                            or current.assigned_reviewer != decision.reviewer
                        ):
                            raise AuditIdempotencyConflict(
                                "Review already has a different decision"
                            )
                        receipt = await self._audit.append_with_connection(
                            connection, event
                        )
                        return current, receipt
                    if (
                        current.status != "assigned"
                        or current.assigned_reviewer != decision.reviewer
                    ):
                        raise AuditIdempotencyConflict(
                            "Only the assigned reviewer may decide the review"
                        )
                    status = await connection.execute(
                        """
                        UPDATE cora_audit.human_review_queue
                        SET status = $2, decision = $2, decision_artifact_id = $3,
                            decision_digest = $4, decided_at = $5,
                            version = version + 1
                        WHERE review_id = $1 AND version = $6
                        """,
                        decision.review_id,
                        decision.decision,
                        decision_artifact.artifact_id,
                        decision_artifact.sha256,
                        decision.decided_at,
                        current.version,
                    )
                    self._require_single_update(status, "decision")
                    receipt = await self._audit.append_with_connection(connection, event)
                    return self._transition(
                        current,
                        status=decision.decision,
                        decision=decision.decision,
                        decision_artifact=decision_artifact,
                        decision_digest=decision_artifact.sha256,
                        decided_at=decision.decided_at,
                        version=current.version + 1,
                    ), receipt
        except (AuditIntegrityError, AuditIdempotencyConflict):
            raise
        except Exception as exc:
            raise AuditPersistenceError(
                f"Human-review decision failed: {type(exc).__name__}"
            ) from exc
