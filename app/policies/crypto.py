"""Policy-specific encryption, content digests, and authenticated seals."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from typing import Any, Mapping

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic_core import to_jsonable_python

from app.core.config import settings
from app.core.integrity import canonical_json
from app.policies.models import EncryptedPolicyPayload


_MAC_DOMAIN = b"cora.policy-candidate-mac.v1\x00"
_ENCRYPTION_DOMAIN = b"cora.policy-artifact.v1\x00"


def policy_digest(value: object) -> str:
    normalized = to_jsonable_python(value)
    return hashlib.sha256(canonical_json(normalized).encode("utf-8")).hexdigest()


def _encryption_key() -> bytes:
    return base64.urlsafe_b64decode(
        settings.POLICY_ARTIFACT_ENCRYPTION_KEY.get_secret_value()
    )


def encrypt_policy_payload(plaintext: bytes, *, context: str) -> EncryptedPolicyPayload:
    if not plaintext:
        raise ValueError("policy artifact plaintext cannot be empty")
    digest = hashlib.sha256(plaintext).hexdigest()
    aad = _ENCRYPTION_DOMAIN + context.encode("utf-8") + b"\x00" + digest.encode("ascii")
    nonce = os.urandom(12)
    ciphertext = AESGCM(_encryption_key()).encrypt(nonce, plaintext, aad)
    return EncryptedPolicyPayload(
        encryption_key_id=settings.POLICY_ARTIFACT_KEY_ID,
        nonce=nonce,
        ciphertext=ciphertext,
        plaintext_sha256=digest,
    )


def decrypt_policy_payload(payload: EncryptedPolicyPayload, *, context: str) -> bytes:
    if payload.encryption_key_id != settings.POLICY_ARTIFACT_KEY_ID:
        raise RuntimeError("Untrusted policy artifact encryption key ID")
    aad = (
        _ENCRYPTION_DOMAIN
        + context.encode("utf-8")
        + b"\x00"
        + payload.plaintext_sha256.encode("ascii")
    )
    plaintext = AESGCM(_encryption_key()).decrypt(payload.nonce, payload.ciphertext, aad)
    if not hmac.compare_digest(hashlib.sha256(plaintext).hexdigest(), payload.plaintext_sha256):
        raise RuntimeError("Policy artifact plaintext digest mismatch")
    return plaintext


def candidate_seal_payload(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in candidate.items()
        if key not in {"candidate_sha256", "candidate_mac", "key_id"}
    }


def candidate_digest(candidate: Mapping[str, Any]) -> str:
    return policy_digest(candidate_seal_payload(candidate))


def candidate_mac(candidate: Mapping[str, Any], *, key: str | None = None) -> str:
    digest = candidate_digest(candidate)
    secret = (key or settings.POLICY_HMAC_KEY.get_secret_value()).encode("utf-8")
    return hmac.new(secret, _MAC_DOMAIN + digest.encode("ascii"), hashlib.sha256).hexdigest()


def verify_candidate(candidate: Mapping[str, Any]) -> bool:
    if candidate.get("key_id") != settings.POLICY_HMAC_KEY_ID:
        return False
    digest = candidate_digest(candidate)
    stored_digest = candidate.get("candidate_sha256")
    stored_mac = candidate.get("candidate_mac")
    return (
        isinstance(stored_digest, str)
        and isinstance(stored_mac, str)
        and hmac.compare_digest(digest, stored_digest)
        and hmac.compare_digest(candidate_mac(candidate), stored_mac)
    )
