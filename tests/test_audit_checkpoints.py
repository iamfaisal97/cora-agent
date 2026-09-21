import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest

from app.core.integrity import artifact_digest
from app.graph.state import AccessScope, UserContext
from app.observability.audit.checkpoints import (
    CheckpointRepository,
    CheckpointResumptionService,
)
from app.observability.audit.crypto import encrypt_audit_artifact
from app.observability.audit.models import (
    AuditActorReference,
    AuditCheckpoint,
    AuditPrincipal,
)
from app.observability.audit.repository import AuditIdempotencyConflict


KEY = "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
NOW = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)


def _principal():
    return AuditPrincipal(
        actor=AuditActorReference(actor_type="reviewer", actor_id_hmac="a" * 64),
        roles=("audit_reviewer",),
        is_authorized=True,
    )


class _AuditRepository:
    def __init__(self, artifact):
        self.artifact = artifact

    async def read_artifact(self, artifact_id):
        return self.artifact


class _CheckpointRepository:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.claimed = []
        self.released = []
        self.consumed = []

    async def get(self, checkpoint_id):
        return self.checkpoint

    async def claim(
        self,
        checkpoint_id,
        *,
        resumption_trace_id,
        claimed_at,
        lease_expires_at,
        event,
    ):
        self.claimed.append((checkpoint_id, event))
        self.checkpoint = AuditCheckpoint.model_validate(
            {
                **self.checkpoint.model_dump(),
                "status": "resuming",
                "resumption_trace_id": resumption_trace_id,
                "claimed_at": claimed_at,
                "lease_expires_at": lease_expires_at,
                "version": self.checkpoint.version + 1,
            }
        )
        return self.checkpoint

    async def release(self, checkpoint_id, *, resumption_trace_id, event):
        self.released.append((checkpoint_id, event))
        self.checkpoint = AuditCheckpoint.model_validate(
            {
                **self.checkpoint.model_dump(),
                "status": "authorized",
                "resumption_trace_id": None,
                "claimed_at": None,
                "lease_expires_at": None,
                "version": self.checkpoint.version + 1,
            }
        )
        return self.checkpoint

    async def consume(
        self,
        checkpoint_id,
        *,
        resumption_trace_id,
        consumed_at,
        event,
    ):
        self.consumed.append((checkpoint_id, event))
        self.checkpoint = AuditCheckpoint.model_validate(
            {
                **self.checkpoint.model_dump(),
                "status": "consumed",
                "consumed_at": consumed_at,
                "version": self.checkpoint.version + 1,
            }
        )
        return self.checkpoint


class _Chain:
    def __init__(self):
        self.trace_ids = []

    async def anchor_current_head(self, trace_id):
        self.trace_ids.append(trace_id)


def _fixture():
    state = {
        "trace_id": "old-trace",
        "user_query": "summarize the agreement",
        "user_context": UserContext(
            user_id="user-1",
            roles=["faculty"],
            department="Physics",
            is_authorized=True,
            access_scope=AccessScope(
                accessible_departments=["*"],
                max_sensitivity="restricted",
            ),
        ),
        "draft_response": "stale draft",
        "final_response": "stale response",
        "evidence_packages": ["stale evidence"],
    }
    encrypted = encrypt_audit_artifact(
        state,
        trace_id="old-trace",
        artifact_type="checkpoint",
        key=KEY,
        key_id="artifact-v1",
        nonce_source=lambda size: b"a" * size,
        created_at=NOW,
    )
    checkpoint = AuditCheckpoint(
        checkpoint_id=UUID("00000000-0000-0000-0000-000000000002"),
        source_trace_id="old-trace",
        state_artifact=encrypted.reference,
        state_digest=artifact_digest(state),
        status="authorized",
        review_id="review_0123456789abcdef",
        created_at=NOW,
        authorized_at=NOW,
        version=2,
    )
    repository = _CheckpointRepository(checkpoint)
    chain = _Chain()
    service = CheckpointResumptionService(
        repository,
        _AuditRepository(encrypted),
        chain,
        artifact_keys={"artifact-v1": KEY},
        clock=lambda: NOW,
    )
    return service, repository, chain


@pytest.mark.asyncio
async def test_resumption_returns_only_a_fresh_governed_rerun_seed():
    service, repository, chain = _fixture()
    verified_user = UserContext(
        user_id="user-1",
        roles=["faculty"],
        department="Physics",
        is_authorized=True,
        access_scope=AccessScope(
            accessible_departments=["Physics"],
            max_sensitivity="internal",
        ),
    )

    captured = []

    async def invoke(state):
        captured.append(state)
        return {"final_response": "fresh result"}

    result = await service.resume(
        UUID("00000000-0000-0000-0000-000000000002"),
        _principal(),
        verified_user,
        new_trace_id="new-trace",
        invoke=invoke,
    )

    assert captured[0] == {
        "trace_id": "new-trace",
        "user_query": "summarize the agreement",
        "user_context": verified_user.model_copy(update={"access_scope": None}),
        "revision_count": 0,
        "evidence_packages": [],
        "audit_trace": [],
    }
    assert result == {"final_response": "fresh result"}
    assert repository.claimed
    assert repository.consumed
    assert repository.checkpoint.status == "consumed"
    assert chain.trace_ids == ["old-trace", "old-trace"]


@pytest.mark.asyncio
async def test_resumption_rejects_different_or_unauthorized_user():
    service, _, _ = _fixture()
    wrong_user = UserContext(
        user_id="another-user",
        roles=["faculty"],
        department="Physics",
        is_authorized=True,
    )

    with pytest.raises(PermissionError, match="does not match"):
        await service.prepare_fresh_rerun(
            UUID("00000000-0000-0000-0000-000000000002"),
            _principal(),
            wrong_user,
            new_trace_id="new-trace",
        )


@pytest.mark.asyncio
async def test_failed_rerun_releases_lease_and_preserves_checkpoint_for_retry():
    service, repository, chain = _fixture()
    verified_user = UserContext(
        user_id="user-1",
        roles=["faculty"],
        department="Physics",
        is_authorized=True,
    )

    async def fail(_state):
        raise RuntimeError("synthetic failure")

    with pytest.raises(RuntimeError, match="synthetic"):
        await service.resume(
            repository.checkpoint.checkpoint_id,
            _principal(),
            verified_user,
            new_trace_id="retry-trace",
            invoke=fail,
        )

    assert repository.checkpoint.status == "authorized"
    assert repository.released
    assert repository.consumed == []
    assert chain.trace_ids == ["old-trace", "old-trace"]


@pytest.mark.asyncio
async def test_resumption_does_not_swallow_cancellation():
    service, repository, _ = _fixture()
    verified_user = UserContext(
        user_id="user-1",
        roles=["faculty"],
        department="Physics",
        is_authorized=True,
    )

    async def cancel(_state):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await service.resume(
            repository.checkpoint.checkpoint_id,
            _principal(),
            verified_user,
            new_trace_id="cancelled-trace",
            invoke=cancel,
        )
    assert repository.consumed == []


@pytest.mark.asyncio
async def test_active_lease_blocks_concurrent_resumption_but_expiry_is_recoverable():
    service, repository, _ = _fixture()
    repository.checkpoint = AuditCheckpoint.model_validate(
        {
            **repository.checkpoint.model_dump(),
            "status": "resuming",
            "resumption_trace_id": "crashed-trace",
            "claimed_at": NOW - timedelta(minutes=1),
            "lease_expires_at": NOW + timedelta(minutes=4),
            "version": 3,
        }
    )
    verified_user = UserContext(
        user_id="user-1",
        roles=["faculty"],
        department="Physics",
        is_authorized=True,
    )

    with pytest.raises(AuditIdempotencyConflict, match="not available"):
        await service.prepare_fresh_rerun(
            repository.checkpoint.checkpoint_id,
            _principal(),
            verified_user,
            new_trace_id="concurrent-trace",
        )

    repository.checkpoint = AuditCheckpoint.model_validate(
        {
            **repository.checkpoint.model_dump(),
            "claimed_at": NOW - timedelta(minutes=10),
            "lease_expires_at": NOW - timedelta(minutes=5),
        }
    )

    result = await service.resume(
        repository.checkpoint.checkpoint_id,
        _principal(),
        verified_user,
        new_trace_id="recovery-trace",
        invoke=lambda state: _successful_result(state),
    )

    assert result == {"final_response": "recovered"}
    assert repository.checkpoint.status == "consumed"


async def _successful_result(_state):
    return {"final_response": "recovered"}


def test_concurrent_checkpoint_transition_is_rejected_deterministically():
    with pytest.raises(AuditIdempotencyConflict, match="Concurrent"):
        CheckpointRepository._require_single_update("UPDATE 0", "claim")
