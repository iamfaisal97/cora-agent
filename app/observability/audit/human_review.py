"""Authorized review assignment and decisions; approval permits only a fresh rerun."""

from __future__ import annotations

from app.observability.audit.access import require_audit_access
from app.observability.audit.chain import AuditChainService
from app.observability.audit.checkpoints import CheckpointRepository
from app.observability.audit.crypto import encrypt_audit_artifact
from app.observability.audit.models import (
    AuditEventDraft,
    AuditPrincipal,
    HumanReviewDecision,
    HumanReviewQueueItem,
    utc_now,
)
from app.observability.audit.repository import AuditRepository
from app.observability.audit.reviews import HumanReviewRepository


class HumanReviewService:
    def __init__(
        self,
        repository: AuditRepository,
        chain_service: AuditChainService,
        *,
        review_repository: HumanReviewRepository | None = None,
        checkpoint_repository: CheckpointRepository | None = None,
        clock=utc_now,
    ) -> None:
        self._repository = repository
        self._reviews = review_repository or HumanReviewRepository(
            repository, clock=clock
        )
        self._checkpoints = checkpoint_repository or CheckpointRepository(
            repository, clock=clock
        )
        self._chain = chain_service
        self._clock = clock

    async def assign(
        self,
        review_id: str,
        principal: AuditPrincipal,
    ) -> HumanReviewQueueItem:
        require_audit_access(principal, "assign_review")
        current = await self._reviews.get(review_id)
        timestamp = self._clock()
        event = AuditEventDraft(
            trace_id=current.trace_id,
            occurred_at=timestamp,
            actor=principal.actor,
            event_type="human_review_assigned",
            action="Human review assigned",
            policy_decisions=("review_assignment_authorized",),
            idempotency_key=(
                f"{current.trace_id}:review:{review_id}:assigned:"
                f"{principal.actor.actor_id_hmac[:16]}"
            ),
        )
        item, _ = await self._reviews.assign(
            review_id,
            principal,
            event,
            assigned_at=timestamp,
        )
        await self._chain.anchor_current_head(current.trace_id)
        return item

    async def decide(
        self,
        decision: HumanReviewDecision,
        principal: AuditPrincipal,
    ) -> HumanReviewQueueItem:
        require_audit_access(principal, "decide_review")
        current = await self._reviews.get(decision.review_id)
        encrypted = encrypt_audit_artifact(
            decision,
            trace_id=current.trace_id,
            artifact_type="human_review_decision",
            created_at=decision.decided_at,
        )
        reference = (await self._repository.store_artifact(encrypted)).artifact
        event = AuditEventDraft(
            trace_id=current.trace_id,
            occurred_at=decision.decided_at,
            actor=principal.actor,
            event_type="human_review_decided",
            action="Human review decision recorded",
            policy_decisions=(f"decision={decision.decision}",),
            artifact_references=(reference,),
            idempotency_key=(
                f"{current.trace_id}:review:{decision.review_id}:"
                f"decision:{decision.decision}"
            ),
        )
        item, _ = await self._reviews.decide(
            decision,
            reference,
            principal,
            event,
        )
        if decision.decision == "approved_for_rerun":
            checkpoint = await self._checkpoints.get_by_review_id(decision.review_id)
            await self._checkpoints.authorize(
                checkpoint.checkpoint_id,
                item,
                AuditEventDraft(
                    trace_id=current.trace_id,
                    occurred_at=decision.decided_at,
                    actor=principal.actor,
                    event_type="checkpoint_authorized",
                    action="Human review authorized a fresh governed rerun",
                    policy_decisions=("fresh_governance_required",),
                    idempotency_key=(
                        f"{current.trace_id}:checkpoint:"
                        f"{checkpoint.checkpoint_id}:authorized"
                    ),
                ),
                authorized_at=decision.decided_at,
            )
        await self._chain.anchor_current_head(current.trace_id)
        return item
