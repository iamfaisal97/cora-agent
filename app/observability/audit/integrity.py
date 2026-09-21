"""Domain-separated HMAC sealing and verification for durable audit events."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable, Mapping
from datetime import datetime

from pydantic import SecretStr

from app.core.config import settings
from app.core.integrity import canonical_json
from app.core.types import Sha256Digest
from app.observability.audit.models import (
    AuditChainVerification,
    AuditEventDraft,
    AuditEventEnvelope,
)


_EVENT_MAC_DOMAIN = "cora.audit-event-mac.v1"
_REFERENCE_MAC_DOMAIN = "cora.audit-reference.v1"


def _key_bytes(value: str | bytes | SecretStr) -> bytes:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    resolved = value.encode("utf-8") if isinstance(value, str) else value
    if len(resolved) < 32:
        raise ValueError("audit HMAC keys must contain at least 32 bytes")
    return resolved


def audit_reference_hmac(
    reference_type: str,
    value: str,
    *,
    key: str | bytes | SecretStr | None = None,
) -> Sha256Digest:
    """Return a domain-separated pseudonymous reference for protected identifiers."""
    if not reference_type.strip() or not value:
        raise ValueError("reference_type and value must not be empty")
    resolved_key = settings.AUDIT_HMAC_KEY if key is None else key
    payload = {
        "domain": _REFERENCE_MAC_DOMAIN,
        "reference_type": reference_type,
        "value": value,
    }
    return hmac.new(
        _key_bytes(resolved_key),
        canonical_json(payload).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _event_mac(
    event_without_mac: Mapping[str, object],
    *,
    key: str | bytes | SecretStr,
) -> Sha256Digest:
    payload = {"domain": _EVENT_MAC_DOMAIN, "event": dict(event_without_mac)}
    return hmac.new(
        _key_bytes(key),
        canonical_json(payload).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def seal_audit_event(
    draft: AuditEventDraft,
    *,
    sequence_number: int,
    previous_event_mac: Sha256Digest | None,
    persisted_at: datetime,
    key: str | bytes | SecretStr | None = None,
    key_id: str | None = None,
) -> AuditEventEnvelope:
    """Allocate chain metadata and authenticate one immutable audit event."""
    resolved_key = settings.AUDIT_HMAC_KEY if key is None else key
    resolved_key_id = key_id or settings.AUDIT_HMAC_KEY_ID
    unsealed = AuditEventEnvelope(
        **draft.model_dump(mode="python"),
        mac_schema_version=_EVENT_MAC_DOMAIN,
        sequence_number=sequence_number,
        persisted_at=persisted_at,
        previous_event_mac=previous_event_mac,
        key_id=resolved_key_id,
        event_mac="0" * 64,
    )
    unsigned = unsealed.model_dump(mode="json", exclude={"event_mac"})
    return unsealed.model_copy(
        update={"event_mac": _event_mac(unsigned, key=resolved_key)}
    )


def verify_audit_chain(
    events: Iterable[AuditEventEnvelope],
    *,
    keys: Mapping[str, str | bytes | SecretStr],
    expected_event_count: int | None = None,
    expected_head_event_mac: Sha256Digest | None = None,
) -> AuditChainVerification:
    """Detect modified, missing, reordered, duplicated, or wrongly-keyed events."""
    ordered = tuple(events)
    errors: list[str] = []
    trace_id = ordered[0].trace_id if ordered else None
    previous_mac: Sha256Digest | None = None
    previous_persisted_at: datetime | None = None
    seen_event_ids: set[object] = set()

    for expected_sequence, event in enumerate(ordered, start=1):
        if event.trace_id != trace_id:
            errors.append(f"sequence {expected_sequence}: trace ID changed")
        if event.sequence_number != expected_sequence:
            errors.append(
                f"sequence {expected_sequence}: stored sequence is "
                f"{event.sequence_number}"
            )
        if event.event_id in seen_event_ids:
            errors.append(f"sequence {expected_sequence}: duplicate event ID")
        seen_event_ids.add(event.event_id)
        if event.previous_event_mac != previous_mac:
            errors.append(f"sequence {expected_sequence}: previous MAC mismatch")
        if (
            previous_persisted_at is not None
            and event.persisted_at < previous_persisted_at
        ):
            errors.append(
                f"sequence {expected_sequence}: persistence time moved backwards"
            )

        key = keys.get(event.key_id)
        if key is None:
            errors.append(f"sequence {expected_sequence}: unknown audit key ID")
        else:
            unsigned = event.model_dump(mode="json", exclude={"event_mac"})
            expected_mac = _event_mac(unsigned, key=key)
            if not hmac.compare_digest(event.event_mac, expected_mac):
                errors.append(f"sequence {expected_sequence}: event MAC mismatch")

        previous_mac = event.event_mac
        previous_persisted_at = event.persisted_at

    if expected_event_count is not None and len(ordered) != expected_event_count:
        errors.append(
            f"event count mismatch: expected {expected_event_count}, got {len(ordered)}"
        )
    if expected_head_event_mac is not None and previous_mac != expected_head_event_mac:
        errors.append("head event MAC mismatch")

    return AuditChainVerification(
        valid=not errors,
        trace_id=trace_id,
        event_count=len(ordered),
        head_event_mac=previous_mac,
        errors=tuple(errors),
    )
