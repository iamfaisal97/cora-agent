from datetime import UTC, datetime
from uuid import UUID

import pytest

from app.observability.audit.models import (
    AuditActorReference,
    AuditArtifactReference,
    AuditExportReceipt,
    AuditPrincipal,
)
from app.observability.audit.storage import (
    AuditArchiveService,
    AuditDeletionProhibited,
    current_retention_policy,
    delete_audit_history,
)


NOW = datetime(2026, 9, 10, 12, 0, tzinfo=UTC)


def test_retention_is_indefinite_and_deletion_is_not_exposed():
    policy = current_retention_policy()

    assert policy.mode == "indefinite"
    assert policy.automatic_deletion_enabled is False
    with pytest.raises(AuditDeletionProhibited):
        delete_audit_history("trace-1")


class _Export:
    async def export_trace(self, trace_id, principal, *, reason):
        reference = AuditArtifactReference(
            artifact_id=UUID("00000000-0000-0000-0000-000000000001"),
            artifact_type="audit_bundle",
            sha256="a" * 64,
            storage_reference=(
                "audit-artifact://00000000-0000-0000-0000-000000000001"
            ),
            encryption_key_id="artifact-v1",
        )
        return (
            object(),
            AuditExportReceipt(
                export_id=UUID("00000000-0000-0000-0000-000000000002"),
                trace_id=trace_id,
                bundle_artifact=reference,
                bundle_digest="b" * 64,
                exported_at=NOW,
            ),
            object(),
        )


class _Archive:
    def __init__(self):
        self.values = []

    async def archive(self, encrypted, principal):
        self.values.append((encrypted, principal))


class _Repository:
    def __init__(self):
        self.events = []

    async def append(self, event):
        self.events.append(event)


class _Chain:
    def __init__(self):
        self.trace_ids = []

    async def anchor_current_head(self, trace_id):
        self.trace_ids.append(trace_id)


@pytest.mark.asyncio
async def test_archive_is_authorized_audited_and_reanchored():
    archive = _Archive()
    repository = _Repository()
    chain = _Chain()
    principal = AuditPrincipal(
        actor=AuditActorReference(actor_type="reviewer", actor_id_hmac="a" * 64),
        roles=("audit_admin",),
        is_authorized=True,
    )
    service = AuditArchiveService(
        _Export(),
        archive,
        repository,
        chain,
        clock=lambda: NOW,
    )

    receipt = await service.archive_trace(
        "trace-1",
        principal,
        reason="scheduled protected archive",
    )

    assert receipt.trace_id == "trace-1"
    assert archive.values
    assert repository.events[0].event_type == "audit_archived"
    assert "scheduled protected archive" not in str(repository.events)
    assert chain.trace_ids == ["trace-1"]
