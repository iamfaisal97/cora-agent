"""Retention and archival policy for authoritative audit records."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.core.config import settings
from app.core.integrity import artifact_digest
from app.observability.audit.chain import AuditChainService
from app.observability.audit.export import AuditExportService, DirectoryArchiveSink
from app.observability.audit.models import (
    AuditEventDraft,
    AuditExportReceipt,
    AuditPrincipal,
    utc_now,
)
from app.observability.audit.repository import AuditRepository


class AuditRetentionPolicy(BaseModel):
    """Current institutional default: retain indefinitely and never auto-delete."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["indefinite"] = "indefinite"
    automatic_deletion_enabled: Literal[False] = False
    legal_hold_supported: Literal[True] = True


class AuditDeletionProhibited(PermissionError):
    """Raised for every attempt to delete authoritative audit history."""


def current_retention_policy() -> AuditRetentionPolicy:
    return AuditRetentionPolicy(mode=settings.AUDIT_RETENTION_MODE)


def delete_audit_history(*args, **kwargs) -> None:
    """Make the no-deletion boundary executable rather than advisory."""
    raise AuditDeletionProhibited(
        "Authoritative audit deletion is disabled until an approved retention "
        "policy and legal-hold process exist"
    )


class AuditArchiveService:
    """Create a verified export and copy only its ciphertext to archive storage."""

    def __init__(
        self,
        export_service: AuditExportService,
        archive_sink: DirectoryArchiveSink,
        repository: AuditRepository,
        chain_service: AuditChainService,
        *,
        clock=utc_now,
    ) -> None:
        self._export_service = export_service
        self._archive_sink = archive_sink
        self._repository = repository
        self._chain = chain_service
        self._clock = clock

    async def archive_trace(
        self,
        trace_id: str,
        principal: AuditPrincipal,
        *,
        reason: str,
    ) -> AuditExportReceipt:
        _, receipt, encrypted = await self._export_service.export_trace(
            trace_id,
            principal,
            reason=reason,
        )
        await self._archive_sink.archive(encrypted, principal)
        archived_at = self._clock()
        await self._repository.append(
            AuditEventDraft(
                trace_id=trace_id,
                occurred_at=archived_at,
                actor=principal.actor,
                event_type="audit_archived",
                action="Encrypted audit bundle archived",
                policy_decisions=("indefinite_retention",),
                artifact_references=(receipt.bundle_artifact,),
                idempotency_key=(
                    f"{trace_id}:audit_archive:{receipt.export_id}:"
                    f"{artifact_digest(reason)}"
                ),
            )
        )
        await self._chain.anchor_current_head(trace_id)
        return receipt
