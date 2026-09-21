from datetime import UTC, datetime, timedelta

import pytest

from app.observability.audit.anchors import create_chain_anchor
from app.observability.audit.crypto import encrypt_audit_artifact
from app.observability.audit.integrity import seal_audit_event, verify_audit_chain
from app.observability.audit.models import (
    AuditActorReference,
    AuditEventDraft,
    AuditPrincipal,
)
from app.observability.audit.query import AuditQueryService
from app.observability.audit.recovery import AuditRecoveryService
from app.observability.audit.repository import AuditIntegrityError


EVENT_KEY = "event-test-key-with-at-least-thirty-two-bytes"
ANCHOR_KEY = "anchor-test-key-with-at-least-thirty-two-bytes"
ARTIFACT_KEY = "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
NOW = datetime(2026, 9, 10, 12, 0, tzinfo=UTC)


def _principal(role="audit_admin"):
    return AuditPrincipal(
        actor=AuditActorReference(actor_type="reviewer", actor_id_hmac="a" * 64),
        roles=(role,),
        is_authorized=True,
    )


class _Repository:
    def __init__(self):
        self.artifact = encrypt_audit_artifact(
            {"draft": "protected"},
            trace_id="trace-1",
            artifact_type="writer_draft",
            key=ARTIFACT_KEY,
            key_id="artifact-v1",
            nonce_source=lambda size: b"a" * size,
            created_at=NOW,
        )
        first = seal_audit_event(
            AuditEventDraft(
                trace_id="trace-1",
                occurred_at=NOW,
                actor=_principal().actor,
                event_type="workflow_started",
                action="Workflow started",
                idempotency_key="trace-1:start",
            ),
            sequence_number=1,
            previous_event_mac=None,
            persisted_at=NOW,
            key=EVENT_KEY,
            key_id="event-v1",
        )
        second = seal_audit_event(
            AuditEventDraft(
                trace_id="trace-1",
                occurred_at=NOW + timedelta(seconds=1),
                actor=_principal().actor,
                event_type="artifact_created",
                action="Protected artifact persisted",
                artifact_references=(self.artifact.reference,),
                idempotency_key="trace-1:artifact",
            ),
            sequence_number=2,
            previous_event_mac=first.event_mac,
            persisted_at=NOW + timedelta(seconds=1),
            key=EVENT_KEY,
            key_id="event-v1",
        )
        self.events = (first, second)
        self.anchor = create_chain_anchor(
            trace_id="trace-1",
            event_count=2,
            head_event_mac=second.event_mac,
            key=ANCHOR_KEY,
            key_id="anchor-v1",
            anchored_at=NOW + timedelta(seconds=2),
        )

    async def read_latest_anchor(self, trace_id):
        return self.anchor

    async def read_anchor(self, anchor_id):
        return self.anchor if self.anchor.anchor_id == anchor_id else None

    async def read_trace(self, trace_id):
        return self.events

    async def verify_trace(self, trace_id, **expectations):
        result = verify_audit_chain(
            self.events,
            keys={"event-v1": EVENT_KEY},
            expected_event_count=expectations["expected_event_count"],
            expected_head_event_mac=expectations["expected_head_event_mac"],
        )
        if not result.valid:
            raise AuditIntegrityError("Persisted audit chain verification failed")
        return result

    async def read_artifact(self, artifact_id):
        return self.artifact


class _AnchorSource:
    def __init__(self, repository):
        self.repository = repository

    async def read_latest(self, trace_id):
        return self.repository.anchor


def _query(repository):
    return AuditQueryService(
        repository,
        _AnchorSource(repository),
        event_keys={"event-v1": EVENT_KEY},
        anchor_keys={"anchor-v1": ANCHOR_KEY},
        artifact_keys={"artifact-v1": ARTIFACT_KEY},
    )


@pytest.mark.asyncio
async def test_authorized_query_and_recovery_verify_chain_anchor_and_artifacts():
    repository = _Repository()
    query = _query(repository)

    events, verification, anchor = await query.verified_trace(
        "trace-1", _principal("audit_reader")
    )
    plaintext = await query.decrypted_artifact(
        repository.artifact.artifact_id,
        _principal("audit_admin"),
    )
    recovery = await AuditRecoveryService(
        repository,
        query,
        artifact_keys={"artifact-v1": ARTIFACT_KEY},
        clock=lambda: NOW + timedelta(seconds=3),
    ).verify_restored_trace("trace-1", _principal("audit_admin"))

    assert len(events) == 2
    assert verification.valid is True
    assert anchor == repository.anchor
    assert plaintext == {"draft": "protected"}
    assert recovery.event_count == 2
    assert recovery.artifact_count == 1


@pytest.mark.asyncio
async def test_external_anchor_detects_missing_or_reordered_tail_events():
    repository = _Repository()
    repository.events = repository.events[:1]

    with pytest.raises(AuditIntegrityError, match="verification failed"):
        await _query(repository).verified_trace(
            "trace-1",
            _principal("audit_reader"),
        )


@pytest.mark.asyncio
async def test_recovery_rejects_artifact_that_does_not_match_event_reference():
    repository = _Repository()
    repository.artifact = repository.artifact.model_copy(
        update={"trace_id": "another-trace"}
    )

    with pytest.raises(AuditIntegrityError, match="does not match"):
        await AuditRecoveryService(
            repository,
            _query(repository),
            artifact_keys={"artifact-v1": ARTIFACT_KEY},
        ).verify_restored_trace("trace-1", _principal("audit_admin"))
