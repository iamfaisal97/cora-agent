"""Authorized, integrity-verified audit bundle export and archival."""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from pydantic import SecretStr

from app.core.config import settings
from app.core.integrity import artifact_digest, canonical_json
from app.observability.audit.access import require_audit_access
from app.observability.audit.anchors import verify_chain_anchor
from app.observability.audit.chain import AuditChainService
from app.observability.audit.crypto import encrypt_audit_artifact
from app.observability.audit.models import (
    AuditBundle,
    AuditEventDraft,
    AuditExportReceipt,
    AuditPrincipal,
    EncryptedAuditArtifact,
    utc_now,
)
from app.observability.audit.repository import (
    AuditIntegrityError,
    AuditPersistenceError,
    AuditRepository,
)


_BUNDLE_MAC_DOMAIN = "cora.audit-bundle-mac.v1"


def _key_bytes(value: str | bytes | SecretStr) -> bytes:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    resolved = value.encode("utf-8") if isinstance(value, str) else value
    if len(resolved) < 32:
        raise ValueError("audit bundle HMAC keys must contain at least 32 bytes")
    return resolved


def _bundle_mac(unsigned: dict[str, object], key: object) -> str:
    return hmac.new(
        _key_bytes(key),
        canonical_json(
            {"domain": _BUNDLE_MAC_DOMAIN, "bundle": unsigned}
        ).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_audit_bundle(bundle: AuditBundle, *, key: object) -> bool:
    unsigned = bundle.model_dump(
        mode="json", exclude={"bundle_digest", "bundle_mac"}
    )
    expected_digest = artifact_digest(unsigned)
    if not hmac.compare_digest(bundle.bundle_digest, expected_digest):
        return False
    authenticated = bundle.model_dump(mode="json", exclude={"bundle_mac"})
    return hmac.compare_digest(
        bundle.bundle_mac,
        _bundle_mac(authenticated, key),
    )


class AuditExportService:
    def __init__(
        self,
        repository: AuditRepository,
        chain_service: AuditChainService,
        *,
        event_keys: dict[str, object],
        anchor_keys: dict[str, object],
        bundle_key: object | None = None,
        bundle_key_id: str | None = None,
        clock=utc_now,
    ) -> None:
        self._repository = repository
        self._chain = chain_service
        self._event_keys = event_keys
        self._anchor_keys = anchor_keys
        self._bundle_key = settings.AUDIT_HMAC_KEY if bundle_key is None else bundle_key
        self._bundle_key_id = bundle_key_id or settings.AUDIT_HMAC_KEY_ID
        self._clock = clock

    async def export_trace(
        self,
        trace_id: str,
        principal: AuditPrincipal,
        *,
        reason: str,
    ) -> tuple[AuditBundle, AuditExportReceipt, EncryptedAuditArtifact]:
        require_audit_access(principal, "export_bundle")
        if not reason.strip():
            raise ValueError("Audit export requires a reason")
        events = await self._repository.read_trace(trace_id)
        if not events:
            raise AuditIntegrityError("Cannot export an empty audit trace")
        if len(events) > settings.AUDIT_EXPORT_MAX_EVENTS:
            raise AuditIntegrityError("Audit trace exceeds configured export limit")
        anchor = await self._chain.latest_external_anchor(trace_id)
        if anchor is None:
            raise AuditIntegrityError("Audit export requires an external chain anchor")
        database_anchor = await self._repository.read_anchor(anchor.anchor_id)
        if database_anchor != anchor:
            raise AuditIntegrityError(
                "External audit anchor does not match its database copy"
            )
        anchor_key = self._anchor_keys.get(anchor.key_id)
        if anchor_key is None or not verify_chain_anchor(anchor, key=anchor_key):
            raise AuditIntegrityError("Audit chain anchor is invalid or untrusted")
        verification = await self._repository.verify_trace(
            trace_id,
            keys=self._event_keys,
            expected_event_count=anchor.event_count,
            expected_head_event_mac=anchor.head_event_mac,
        )
        exported_at = self._clock()
        reason_digest = artifact_digest(reason)
        export_id = uuid5(
            NAMESPACE_URL,
            canonical_json(
                {
                    "schema_version": "cora.audit-export-id.v1",
                    "trace_id": trace_id,
                    "head_event_mac": verification.head_event_mac,
                    "exporter": principal.actor.actor_id_hmac,
                    "reason_digest": reason_digest,
                }
            ),
        )
        unsealed = AuditBundle(
            export_id=export_id,
            trace_id=trace_id,
            events=events,
            verification=verification,
            anchor=anchor,
            exporter_actor_hmac=principal.actor.actor_id_hmac,
            reason_digest=reason_digest,
            exported_at=exported_at,
            key_id=self._bundle_key_id,
            bundle_digest="0" * 64,
            bundle_mac="0" * 64,
        )
        unsigned = unsealed.model_dump(
            mode="json", exclude={"bundle_digest", "bundle_mac"}
        )
        bundle_digest = artifact_digest(unsigned)
        with_digest = unsealed.model_copy(
            update={"bundle_digest": bundle_digest}
        )
        authenticated = with_digest.model_dump(mode="json", exclude={"bundle_mac"})
        bundle = with_digest.model_copy(
            update={"bundle_mac": _bundle_mac(authenticated, self._bundle_key)}
        )
        encrypted = encrypt_audit_artifact(
            bundle,
            trace_id=trace_id,
            artifact_type="audit_bundle",
            created_at=exported_at,
        )
        artifact_receipt = await self._repository.store_artifact(encrypted)
        event = AuditEventDraft(
            trace_id=trace_id,
            occurred_at=exported_at,
            actor=principal.actor,
            event_type="audit_exported",
            action="Authorized audit bundle exported",
            policy_decisions=("audit_export_authorized",),
            artifact_references=(artifact_receipt.artifact,),
            idempotency_key=f"{trace_id}:audit_export:{export_id}",
        )
        await self._repository.record_export(
            export_id=export_id,
            trace_id=trace_id,
            bundle_artifact_id=artifact_receipt.artifact.artifact_id,
            bundle_digest=bundle.bundle_digest,
            exporter_actor_hmac=principal.actor.actor_id_hmac,
            reason_digest=reason_digest,
            exported_at=exported_at,
            event=event,
        )
        await self._chain.anchor_current_head(trace_id)
        return (
            bundle,
            AuditExportReceipt(
                export_id=export_id,
                trace_id=trace_id,
                bundle_artifact=artifact_receipt.artifact,
                bundle_digest=bundle.bundle_digest,
                exported_at=exported_at,
            ),
            encrypted,
        )


class DirectoryArchiveSink:
    """Persist encrypted bundles without deleting authoritative database data."""

    def __init__(self, directory: str | Path) -> None:
        self._directory = Path(directory)

    def _archive_sync(self, artifact: EncryptedAuditArtifact) -> Path:
        if not self._directory.is_absolute():
            raise AuditPersistenceError("Audit archive directory must be absolute")
        self._directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = self._directory / f"{artifact.artifact_id}.encrypted.json"
        payload = canonical_json(artifact).encode("utf-8") + b"\n"
        try:
            with target.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError:
            if target.read_bytes() != payload:
                raise AuditPersistenceError("Archived audit bundle conflicts") from None
            return target
        directory_fd = os.open(self._directory, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return target

    async def archive(
        self,
        artifact: EncryptedAuditArtifact,
        principal: AuditPrincipal,
    ) -> Path:
        require_audit_access(principal, "archive_bundle")
        # Archival is itself the required durability boundary for this call.
        return self._archive_sync(artifact)
