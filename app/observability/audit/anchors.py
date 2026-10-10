"""Signed chain-head manifests stored outside the authoritative database."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from pydantic import SecretStr, ValidationError

from app.core.config import settings
from app.core.integrity import canonical_json
from app.observability.audit.models import AuditChainAnchor, utc_now


_ANCHOR_MAC_DOMAIN = "cora.audit-anchor-mac.v1"


class AuditAnchorError(RuntimeError):
    """Raised when an external chain commitment cannot be safely persisted."""


def _key_bytes(value: str | bytes | SecretStr) -> bytes:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    resolved = value.encode("utf-8") if isinstance(value, str) else value
    if len(resolved) < 32:
        raise ValueError("audit anchor HMAC keys must contain at least 32 bytes")
    return resolved


def create_chain_anchor(
    *,
    trace_id: str,
    event_count: int,
    head_event_mac: str,
    key: str | bytes | SecretStr | None = None,
    key_id: str | None = None,
    anchored_at: datetime | None = None,
) -> AuditChainAnchor:
    """Create a deterministic, independently authenticated chain commitment."""
    resolved_key = settings.AUDIT_ANCHOR_HMAC_KEY if key is None else key
    resolved_key_id = key_id or settings.AUDIT_ANCHOR_KEY_ID
    timestamp = anchored_at or utc_now()
    anchor_id = uuid5(
        NAMESPACE_URL,
        canonical_json(
            {
                "schema_version": "cora.audit-anchor-id.v1",
                "trace_id": trace_id,
                "event_count": event_count,
                "head_event_mac": head_event_mac,
                "anchored_at": timestamp.isoformat(),
            }
        ),
    )
    unsealed = AuditChainAnchor(
        anchor_id=anchor_id,
        trace_id=trace_id,
        event_count=event_count,
        head_event_mac=head_event_mac,
        anchored_at=timestamp,
        key_id=resolved_key_id,
        anchor_mac="0" * 64,
    )
    unsigned = unsealed.model_dump(mode="json", exclude={"anchor_mac"})
    mac = hmac.new(
        _key_bytes(resolved_key),
        canonical_json(
            {"domain": _ANCHOR_MAC_DOMAIN, "anchor": unsigned}
        ).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return unsealed.model_copy(update={"anchor_mac": mac})


def verify_chain_anchor(
    anchor: AuditChainAnchor,
    *,
    key: str | bytes | SecretStr,
) -> bool:
    unsigned = anchor.model_dump(mode="json", exclude={"anchor_mac"})
    expected = hmac.new(
        _key_bytes(key),
        canonical_json(
            {"domain": _ANCHOR_MAC_DOMAIN, "anchor": unsigned}
        ).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(anchor.anchor_mac, expected)


class DirectoryAnchorSink:
    """Write immutable per-anchor manifests to an independently managed mount."""

    def __init__(
        self,
        directory: str | Path,
        *,
        file_opener: Callable[..., object] = open,
    ) -> None:
        self._directory = Path(directory)
        self._file_opener = file_opener

    def _publish_sync(self, anchor: AuditChainAnchor) -> None:
        if not self._directory.is_absolute():
            raise AuditAnchorError("Audit anchor directory must be an absolute path")
        self._directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = self._directory / f"{anchor.anchor_id}.json"
        payload = canonical_json(anchor).encode("utf-8") + b"\n"
        try:
            with self._file_opener(target, "xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError:
            if target.read_bytes() != payload:
                raise AuditAnchorError(
                    "Existing audit anchor conflicts with the requested commitment"
                ) from None
            return
        except OSError as exc:
            raise AuditAnchorError(
                f"Audit anchor persistence failed: {type(exc).__name__}"
            ) from exc
        directory_fd = os.open(self._directory, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    async def publish(self, anchor: AuditChainAnchor) -> None:
        # The manifest is tiny and publication is an intentional durability
        # barrier before workflow continuation.
        self._publish_sync(anchor)

    def _read_latest_sync(self, trace_id: str) -> AuditChainAnchor | None:
        if not self._directory.is_absolute():
            raise AuditAnchorError("Audit anchor directory must be an absolute path")
        if not self._directory.exists():
            return None
        anchors: list[AuditChainAnchor] = []
        try:
            for target in self._directory.glob("*.json"):
                if target.is_symlink() or not target.is_file():
                    raise AuditAnchorError("Audit anchor path is not a regular file")
                payload = json.loads(target.read_text(encoding="utf-8"))
                anchor = AuditChainAnchor.model_validate(payload)
                if anchor.trace_id == trace_id:
                    anchors.append(anchor)
        except AuditAnchorError:
            raise
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise AuditAnchorError(
                f"Audit anchor read failed: {type(exc).__name__}"
            ) from exc
        if not anchors:
            return None
        return max(
            anchors,
            key=lambda item: (
                item.event_count,
                item.anchored_at,
                str(item.anchor_id),
            ),
        )

    async def read_latest(self, trace_id: str) -> AuditChainAnchor | None:
        """Read the latest commitment from the independent anchor mount."""
        if not trace_id.strip():
            raise ValueError("trace_id must not be empty")
        return self._read_latest_sync(trace_id)
