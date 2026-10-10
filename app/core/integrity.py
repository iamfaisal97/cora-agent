"""Deterministic integrity digests for generated and reviewed graph artifacts."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import date, datetime
from typing import Any, Mapping

from pydantic import BaseModel, SecretStr

from app.core.config import settings
from app.core.types import Sha256Digest


_REVIEW_CONTENT_SCHEMA_VERSION = "cora.critic-review-content.v1"
_REVIEW_MAC_SCHEMA_VERSION = "cora.critic-review-mac.v1"


def _json_default(value: object) -> object:
    """Convert supported domain values into deterministic JSON values."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Unsupported digest value: {type(value).__name__}")


def canonical_json(value: object) -> str:
    """Serialize a value identically across runs and process instances."""
    return json.dumps(
        value,
        default=_json_default,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def artifact_digest(value: object) -> Sha256Digest:
    """Return the lowercase SHA-256 digest of a canonical JSON representation."""
    payload = canonical_json(value).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _review_content(state: Mapping[str, Any]) -> dict[str, object]:
    """Return the governed content that must remain stable after Critic review."""
    return {
        "schema_version": _REVIEW_CONTENT_SCHEMA_VERSION,
        "trace_id": state.get("trace_id"),
        "user_query": state.get("user_query"),
        "risk_level": state.get("risk_level"),
        "user_context": state.get("user_context"),
        "retrieval_constraints": state.get("retrieval_constraints"),
        "governance_metadata": state.get("governance_metadata"),
        "uploaded_document": state.get("uploaded_document"),
        "evidence_packages": state.get("evidence_packages"),
        "draft_response": state.get("draft_response"),
        "writer_metadata": state.get("writer_metadata"),
    }


def review_content_digest(state: Mapping[str, Any]) -> Sha256Digest:
    """Return a non-secret content digest suitable for human-review tracking."""
    return artifact_digest(_review_content(state))


def review_mac(
    state: Mapping[str, Any],
    *,
    key: str | bytes | SecretStr | None = None,
    key_id: str | None = None,
) -> Sha256Digest:
    """Authenticate the exact governed inputs and Writer output with HMAC-SHA-256."""
    resolved_key = settings.INTEGRITY_HMAC_KEY if key is None else key
    if isinstance(resolved_key, SecretStr):
        resolved_key = resolved_key.get_secret_value()
    key_bytes = (
        resolved_key.encode("utf-8")
        if isinstance(resolved_key, str)
        else resolved_key
    )
    if not key_bytes:
        raise ValueError("INTEGRITY_HMAC_KEY must not be empty")

    resolved_key_id = key_id or settings.INTEGRITY_HMAC_KEY_ID
    if not resolved_key_id:
        raise ValueError("INTEGRITY_HMAC_KEY_ID must not be empty")

    payload = {
        "schema_version": _REVIEW_MAC_SCHEMA_VERSION,
        "key_id": resolved_key_id,
        "reviewed_content": _review_content(state),
    }
    return hmac.new(
        key_bytes,
        canonical_json(payload).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
