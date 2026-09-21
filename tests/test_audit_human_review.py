from datetime import UTC, datetime
from uuid import UUID

import pytest

from app.core.integrity import artifact_digest
from app.observability.audit.access import AuditAccessDenied
from app.observability.audit.human_review import HumanReviewService
from app.observability.audit.models import (
    AuditActorReference,
    AuditAppendReceipt,
    AuditArtifactReceipt,
    AuditArtifactReference,
    AuditCheckpoint,
    AuditPrincipal,
    HumanReviewDecision,
    HumanReviewQueueItem,
)
from app.observability.audit.repository import AuditIdempotencyConflict
from app.observability.audit.reviews import HumanReviewRepository


NOW = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)
REVIEW_ID = "review_0123456789abcdef"


def _actor(value="a"):
    return AuditActorReference(actor_type="reviewer", actor_id_hmac=value * 64)


def _principal(*, authorized=True):
    return AuditPrincipal(
        actor=_actor(),
        roles=("audit_reviewer",),
        is_authorized=authorized,
    )


def _artifact(artifact_type="human_review_request", digest=None):
    return AuditArtifactReference(
        artifact_id=UUID("00000000-0000-0000-0000-000000000001"),
        artifact_type=artifact_type,
        sha256=digest or "b" * 64,
        storage_reference=(
            "audit-artifact://00000000-0000-0000-0000-000000000001"
        ),
        encryption_key_id="artifact-v1",
    )


def _pending():
    return HumanReviewQueueItem(
        review_id=REVIEW_ID,
        trace_id="trace-1",
        request_artifact=_artifact(),
        request_digest="b" * 64,
        status="pending",
        requested_at=NOW,
        version=1,
    )


class _Repository:
    def __init__(self):
        self.artifacts = []

    async def store_artifact(self, encrypted):
        self.artifacts.append(encrypted)
        return AuditArtifactReceipt(
            artifact=encrypted.reference,
            created_at=encrypted.created_at,
        )


class _Reviews:
    def __init__(self, current):
        self.current = current
        self.events = []

    async def get(self, review_id):
        return self.current

    async def assign(self, review_id, principal, event, assigned_at=None):
        self.events.append(event)
        self.current = self.current.model_copy(
            update={
                "status": "assigned",
                "assigned_reviewer": principal.actor,
                "assigned_at": assigned_at,
                "version": 2,
            }
        )
        return self.current, _receipt(event)

    async def decide(self, decision, reference, principal, event):
        self.events.append(event)
        self.current = self.current.model_copy(
            update={
                "status": decision.decision,
                "decision": decision.decision,
                "decision_artifact": reference,
                "decision_digest": reference.sha256,
                "decided_at": decision.decided_at,
                "version": self.current.version + 1,
            }
        )
        return self.current, _receipt(event)


def _receipt(event):
    return AuditAppendReceipt(
        trace_id=event.trace_id,
        event_id=event.event_id,
        sequence_number=3,
        event_mac="c" * 64,
        persisted_at=event.occurred_at,
    )


class _Checkpoints:
    def __init__(self):
        self.authorized = []

    async def get_by_review_id(self, review_id):
        return AuditCheckpoint(
            checkpoint_id=UUID("00000000-0000-0000-0000-000000000002"),
            source_trace_id="trace-1",
            state_artifact=_artifact("checkpoint"),
            state_digest="b" * 64,
            status="interrupted",
            review_id=review_id,
            created_at=NOW,
            version=1,
        )

    async def authorize(self, checkpoint_id, review, event, authorized_at=None):
        self.authorized.append((checkpoint_id, review, event, authorized_at))


class _Chain:
    def __init__(self):
        self.trace_ids = []

    async def anchor_current_head(self, trace_id):
        self.trace_ids.append(trace_id)


@pytest.mark.asyncio
async def test_review_assignment_and_approval_are_durable_and_rerun_only():
    repository = _Repository()
    reviews = _Reviews(_pending())
    checkpoints = _Checkpoints()
    chain = _Chain()
    service = HumanReviewService(
        repository,
        chain,
        review_repository=reviews,
        checkpoint_repository=checkpoints,
        clock=lambda: NOW,
    )

    assigned = await service.assign(REVIEW_ID, _principal())
    decision = HumanReviewDecision(
        review_id=REVIEW_ID,
        decision="approved_for_rerun",
        reason="The request may be rerun under current authorization.",
        reviewer=_actor(),
        decided_at=NOW,
    )
    decided = await service.decide(decision, _principal())

    assert assigned.status == "assigned"
    assert decided.status == "approved_for_rerun"
    assert decided.decision_artifact is not None
    assert repository.artifacts[0].artifact_type == "human_review_decision"
    assert checkpoints.authorized
    assert chain.trace_ids == ["trace-1", "trace-1"]
    assert "may be rerun" not in str(reviews.events)
    assert not hasattr(decided, "final_response")


@pytest.mark.asyncio
async def test_unauthorized_reviewer_is_rejected_before_queue_access():
    reviews = _Reviews(_pending())
    service = HumanReviewService(
        _Repository(),
        _Chain(),
        review_repository=reviews,
        checkpoint_repository=_Checkpoints(),
    )

    with pytest.raises(AuditAccessDenied):
        await service.assign(REVIEW_ID, _principal(authorized=False))
    assert reviews.events == []


def test_concurrent_review_transition_is_rejected_deterministically():
    with pytest.raises(AuditIdempotencyConflict, match="Concurrent"):
        HumanReviewRepository._require_single_update("UPDATE 0", "assignment")
