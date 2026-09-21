"""Authenticated encryption for sensitive authoritative-audit artifacts."""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
from collections.abc import Callable, Mapping
from datetime import datetime
from uuid import NAMESPACE_URL, uuid5

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import SecretStr

from app.core.config import settings
from app.core.integrity import canonical_json
from app.observability.audit.models import (
    AuditArtifactType,
    EncryptedAuditArtifact,
    utc_now,
)


_ARTIFACT_AAD_SCHEMA = "cora.audit-artifact-aad.v1"


class AuditArtifactEncryptionError(RuntimeError):
    """Raised when protected audit content cannot be safely encrypted or verified."""


def decode_artifact_key(value: str | SecretStr) -> bytes:
    """Decode one strict URL-safe base64 AES-256 key."""
    encoded = value.get_secret_value() if isinstance(value, SecretStr) else value
    try:
        decoded = base64.b64decode(encoded, altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            "AUDIT_ARTIFACT_ENCRYPTION_KEY must be valid URL-safe base64"
        ) from exc
    if len(decoded) != 32:
        raise ValueError(
            "AUDIT_ARTIFACT_ENCRYPTION_KEY must decode to exactly 32 bytes"
        )
    return decoded


def _artifact_identity(
    trace_id: str,
    artifact_type: AuditArtifactType,
    plaintext_sha256: str,
    key_id: str,
) -> object:
    return uuid5(
        NAMESPACE_URL,
        canonical_json(
            {
                "schema_version": "cora.audit-artifact-id.v1",
                "trace_id": trace_id,
                "artifact_type": artifact_type,
                "plaintext_sha256": plaintext_sha256,
                "encryption_key_id": key_id,
            }
        ),
    )


def _associated_data(
    *,
    artifact_id: object,
    trace_id: str,
    artifact_type: AuditArtifactType,
    plaintext_sha256: str,
    key_id: str,
) -> bytes:
    return canonical_json(
        {
            "schema_version": _ARTIFACT_AAD_SCHEMA,
            "artifact_id": str(artifact_id),
            "trace_id": trace_id,
            "artifact_type": artifact_type,
            "plaintext_sha256": plaintext_sha256,
            "encryption_key_id": key_id,
        }
    ).encode("utf-8")


def encrypt_audit_artifact(
    value: object,
    *,
    trace_id: str,
    artifact_type: AuditArtifactType,
    key: str | SecretStr | None = None,
    key_id: str | None = None,
    nonce_source: Callable[[int], bytes] = os.urandom,
    created_at: datetime | None = None,
) -> EncryptedAuditArtifact:
    """Encrypt canonical JSON with AES-256-GCM and authenticated metadata."""
    plaintext = canonical_json(value).encode("utf-8")
    digest = hashlib.sha256(plaintext).hexdigest()
    resolved_key_id = key_id or settings.AUDIT_ARTIFACT_KEY_ID
    artifact_id = _artifact_identity(
        trace_id,
        artifact_type,
        digest,
        resolved_key_id,
    )
    nonce = nonce_source(12)
    if len(nonce) != 12:
        raise ValueError("AES-GCM nonce source must return exactly 12 bytes")
    aad = _associated_data(
        artifact_id=artifact_id,
        trace_id=trace_id,
        artifact_type=artifact_type,
        plaintext_sha256=digest,
        key_id=resolved_key_id,
    )
    resolved_key = settings.AUDIT_ARTIFACT_ENCRYPTION_KEY if key is None else key
    ciphertext = AESGCM(decode_artifact_key(resolved_key)).encrypt(
        nonce,
        plaintext,
        aad,
    )
    return EncryptedAuditArtifact(
        artifact_id=artifact_id,
        trace_id=trace_id,
        artifact_type=artifact_type,
        plaintext_sha256=digest,
        encryption_key_id=resolved_key_id,
        nonce=nonce,
        ciphertext=ciphertext,
        created_at=created_at or utc_now(),
    )


def decrypt_audit_artifact(
    artifact: EncryptedAuditArtifact,
    *,
    keys: Mapping[str, str | SecretStr],
) -> bytes:
    """Authenticate, decrypt, and digest-check one protected artifact."""
    key = keys.get(artifact.encryption_key_id)
    if key is None:
        raise AuditArtifactEncryptionError("Unknown audit artifact key identifier")
    aad = _associated_data(
        artifact_id=artifact.artifact_id,
        trace_id=artifact.trace_id,
        artifact_type=artifact.artifact_type,
        plaintext_sha256=artifact.plaintext_sha256,
        key_id=artifact.encryption_key_id,
    )
    try:
        plaintext = AESGCM(decode_artifact_key(key)).decrypt(
            artifact.nonce,
            artifact.ciphertext,
            aad,
        )
    except InvalidTag as exc:
        raise AuditArtifactEncryptionError(
            "Audit artifact authentication failed"
        ) from exc
    if not hashlib.sha256(plaintext).hexdigest() == artifact.plaintext_sha256:
        raise AuditArtifactEncryptionError("Audit artifact digest mismatch")
    return plaintext
