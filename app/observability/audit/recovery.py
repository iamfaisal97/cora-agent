"""Integrity verification for restored authoritative audit data."""

from __future__ import annotations

from pydantic import SecretStr

from app.observability.audit.access import require_audit_access
from app.observability.audit.crypto import decrypt_audit_artifact
from app.observability.audit.models import (
    AuditPrincipal,
    AuditRecoveryVerification,
    utc_now,
)
from app.observability.audit.query import AuditQueryService
from app.observability.audit.repository import AuditIntegrityError, AuditRepository


class AuditRecoveryService:
    """Verify a restored trace, its external anchor, and all linked ciphertext."""

    def __init__(
        self,
        repository: AuditRepository,
        query_service: AuditQueryService,
        *,
        artifact_keys: dict[str, str | SecretStr],
        clock=utc_now,
    ) -> None:
        self._repository = repository
        self._query = query_service
        self._artifact_keys = artifact_keys
        self._clock = clock

    async def verify_restored_trace(
        self,
        trace_id: str,
        principal: AuditPrincipal,
    ) -> AuditRecoveryVerification:
        require_audit_access(principal, "verify_recovery")
        events, verification, anchor = await self._query.verified_trace(
            trace_id,
            principal,
        )
        references = {
            reference.artifact_id: reference
            for event in events
            for reference in event.artifact_references
        }
        for artifact_id, reference in references.items():
            artifact = await self._repository.read_artifact(artifact_id)
            if artifact.trace_id != trace_id or artifact.reference != reference:
                raise AuditIntegrityError(
                    "Restored audit artifact does not match its event reference"
                )
            decrypt_audit_artifact(artifact, keys=self._artifact_keys)
        if verification.head_event_mac is None:
            raise AuditIntegrityError("Restored audit chain has no verified head")
        return AuditRecoveryVerification(
            trace_id=trace_id,
            event_count=verification.event_count,
            artifact_count=len(references),
            head_event_mac=verification.head_event_mac,
            anchor_id=anchor.anchor_id,
            verified_at=self._clock(),
        )
