"""Authorized read boundary for ledger events and encrypted artifacts."""

from __future__ import annotations

import json

from pydantic import SecretStr

from app.observability.audit.access import require_audit_access
from app.observability.audit.anchors import DirectoryAnchorSink, verify_chain_anchor
from app.observability.audit.crypto import decrypt_audit_artifact
from app.observability.audit.models import (
    AuditChainAnchor,
    AuditChainVerification,
    AuditEventEnvelope,
    AuditPrincipal,
)
from app.observability.audit.repository import AuditIntegrityError, AuditRepository


class AuditQueryService:
    def __init__(
        self,
        repository: AuditRepository,
        anchor_source: DirectoryAnchorSink,
        *,
        event_keys: dict[str, object],
        anchor_keys: dict[str, object],
        artifact_keys: dict[str, str | SecretStr],
    ) -> None:
        self._repository = repository
        self._anchor_source = anchor_source
        self._event_keys = event_keys
        self._anchor_keys = anchor_keys
        self._artifact_keys = artifact_keys

    async def verified_trace(
        self,
        trace_id: str,
        principal: AuditPrincipal,
    ) -> tuple[
        tuple[AuditEventEnvelope, ...],
        AuditChainVerification,
        AuditChainAnchor,
    ]:
        require_audit_access(principal, "read_events")
        anchor = await self._anchor_source.read_latest(trace_id)
        if anchor is None:
            raise AuditIntegrityError("Audit trace has no external chain anchor")
        database_anchor = await self._repository.read_anchor(anchor.anchor_id)
        if database_anchor != anchor:
            raise AuditIntegrityError(
                "External audit anchor does not match its database copy"
            )
        key = self._anchor_keys.get(anchor.key_id)
        if key is None or not verify_chain_anchor(anchor, key=key):
            raise AuditIntegrityError("Audit trace anchor is invalid or untrusted")
        events = await self._repository.read_trace(trace_id)
        verification = await self._repository.verify_trace(
            trace_id,
            keys=self._event_keys,
            expected_event_count=anchor.event_count,
            expected_head_event_mac=anchor.head_event_mac,
        )
        return events, verification, anchor

    async def decrypted_artifact(
        self,
        artifact_id: object,
        principal: AuditPrincipal,
    ) -> object:
        require_audit_access(principal, "read_artifacts")
        artifact = await self._repository.read_artifact(artifact_id)
        plaintext = decrypt_audit_artifact(
            artifact,
            keys=self._artifact_keys,
        )
        try:
            return json.loads(plaintext)
        except (TypeError, json.JSONDecodeError) as exc:
            raise AuditIntegrityError("Decrypted audit artifact is not valid JSON") from exc
