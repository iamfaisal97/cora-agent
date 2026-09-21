from datetime import UTC, datetime, timedelta

import pytest

from app.observability.audit.access import AuditAccessDenied
from app.observability.audit.anchors import create_chain_anchor
from app.observability.audit.export import (
    AuditExportService,
    DirectoryArchiveSink,
    verify_audit_bundle,
)
from app.observability.audit.integrity import seal_audit_event, verify_audit_chain
from app.observability.audit.models import (
    AuditActorReference,
    AuditArtifactReceipt,
    AuditEventDraft,
    AuditPrincipal,
)


EVENT_KEY = "event-test-key-with-at-least-thirty-two-bytes"
ANCHOR_KEY = "anchor-test-key-with-at-least-thirty-two-bytes"
BUNDLE_KEY = "bundle-test-key-with-at-least-thirty-two-bytes"
NOW = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)


def _actor():
    return AuditActorReference(actor_type="user", actor_id_hmac="a" * 64)


def _events():
    first = seal_audit_event(
        AuditEventDraft(
            trace_id="trace-1",
            occurred_at=NOW,
            actor=_actor(),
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
            actor=_actor(),
            event_type="workflow_completed",
            action="Workflow completed",
            idempotency_key="trace-1:complete",
        ),
        sequence_number=2,
        previous_event_mac=first.event_mac,
        persisted_at=NOW + timedelta(seconds=1),
        key=EVENT_KEY,
        key_id="event-v1",
    )
    return first, second


class _Repository:
    def __init__(self):
        self.events = _events()
        self.anchor = create_chain_anchor(
            trace_id="trace-1",
            event_count=2,
            head_event_mac=self.events[-1].event_mac,
            key=ANCHOR_KEY,
            key_id="anchor-v1",
            anchored_at=NOW + timedelta(seconds=2),
        )
        self.artifacts = []
        self.exports = []

    async def read_trace(self, trace_id):
        return self.events

    async def read_latest_anchor(self, trace_id):
        return self.anchor

    async def read_anchor(self, anchor_id):
        return self.anchor if self.anchor.anchor_id == anchor_id else None

    async def verify_trace(self, trace_id, **kwargs):
        return verify_audit_chain(
            self.events,
            keys={"event-v1": EVENT_KEY},
            expected_event_count=kwargs["expected_event_count"],
            expected_head_event_mac=kwargs["expected_head_event_mac"],
        )

    async def store_artifact(self, artifact):
        self.artifacts.append(artifact)
        return AuditArtifactReceipt(
            artifact=artifact.reference,
            created_at=artifact.created_at,
        )

    async def record_export(self, **values):
        self.exports.append(values)


class _Chain:
    def __init__(self, repository):
        self.repository = repository
        self.trace_ids = []

    async def anchor_current_head(self, trace_id):
        self.trace_ids.append(trace_id)

    async def latest_external_anchor(self, trace_id):
        return self.repository.anchor


def _principal(role="audit_exporter", authorized=True):
    return AuditPrincipal(
        actor=AuditActorReference(
            actor_type="reviewer",
            actor_id_hmac="b" * 64,
        ),
        roles=(role,),
        is_authorized=authorized,
    )


@pytest.mark.asyncio
async def test_authorized_export_requires_verified_chain_and_anchor():
    repository = _Repository()
    chain = _Chain(repository)
    service = AuditExportService(
        repository,
        chain,
        event_keys={"event-v1": EVENT_KEY},
        anchor_keys={"anchor-v1": ANCHOR_KEY},
        bundle_key=BUNDLE_KEY,
        bundle_key_id="bundle-v1",
        clock=lambda: NOW + timedelta(seconds=3),
    )

    bundle, receipt, encrypted = await service.export_trace(
        "trace-1",
        _principal(),
        reason="Compliance investigation",
    )

    assert verify_audit_bundle(bundle, key=BUNDLE_KEY) is True
    assert receipt.bundle_artifact == encrypted.reference
    assert repository.artifacts == [encrypted]
    assert repository.exports[0]["event"].event_type == "audit_exported"
    assert chain.trace_ids == ["trace-1"]
    assert "Compliance investigation" not in str(repository.exports)


@pytest.mark.asyncio
async def test_export_authorization_is_checked_before_repository_access():
    repository = _Repository()
    service = AuditExportService(
        repository,
        _Chain(repository),
        event_keys={"event-v1": EVENT_KEY},
        anchor_keys={"anchor-v1": ANCHOR_KEY},
        bundle_key=BUNDLE_KEY,
    )

    with pytest.raises(AuditAccessDenied):
        await service.export_trace(
            "trace-1",
            _principal(role="audit_reader"),
            reason="Not permitted",
        )
    assert repository.artifacts == []


def test_modified_bundle_fails_authentication():
    repository = _Repository()
    verification = verify_audit_chain(
        repository.events,
        keys={"event-v1": EVENT_KEY},
    )
    from app.observability.audit.models import AuditBundle

    bundle = AuditBundle(
        export_id="00000000-0000-0000-0000-000000000001",
        trace_id="trace-1",
        events=repository.events,
        verification=verification,
        anchor=repository.anchor,
        exporter_actor_hmac="b" * 64,
        reason_digest="c" * 64,
        exported_at=NOW,
        key_id="bundle-v1",
        bundle_digest="d" * 64,
        bundle_mac="e" * 64,
    )
    assert verify_audit_bundle(bundle, key=BUNDLE_KEY) is False


@pytest.mark.asyncio
async def test_archive_sink_writes_only_encrypted_bundle(tmp_path):
    repository = _Repository()
    service = AuditExportService(
        repository,
        _Chain(repository),
        event_keys={"event-v1": EVENT_KEY},
        anchor_keys={"anchor-v1": ANCHOR_KEY},
        bundle_key=BUNDLE_KEY,
        bundle_key_id="bundle-v1",
        clock=lambda: NOW + timedelta(seconds=3),
    )
    _, _, encrypted = await service.export_trace(
        "trace-1",
        _principal(),
        reason="Archive",
    )

    target = await DirectoryArchiveSink(tmp_path).archive(encrypted, _principal())

    payload = target.read_text(encoding="utf-8")
    assert "Workflow started" not in payload
    assert "ciphertext" in payload
