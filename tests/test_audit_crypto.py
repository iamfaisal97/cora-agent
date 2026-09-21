from datetime import UTC, datetime

import pytest
from cryptography.exceptions import InvalidTag
from pydantic import ValidationError

from app.observability.audit.crypto import (
    AuditArtifactEncryptionError,
    decode_artifact_key,
    decrypt_audit_artifact,
    encrypt_audit_artifact,
)


KEY = "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
OTHER_KEY = "ZmVkY2JhOTg3NjU0MzIxMGZlZGNiYTk4NzY1NDMyMTA="
NOW = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)


def test_artifact_round_trip_is_authenticated_and_content_addressed():
    first = encrypt_audit_artifact(
        {"draft": "confidential output"},
        trace_id="trace-1",
        artifact_type="writer_draft",
        key=KEY,
        key_id="artifact-v1",
        nonce_source=lambda size: b"a" * size,
        created_at=NOW,
    )
    second = encrypt_audit_artifact(
        {"draft": "confidential output"},
        trace_id="trace-1",
        artifact_type="writer_draft",
        key=KEY,
        key_id="artifact-v1",
        nonce_source=lambda size: b"b" * size,
        created_at=NOW,
    )

    assert first.artifact_id == second.artifact_id
    assert first.ciphertext != second.ciphertext
    assert decrypt_audit_artifact(first, keys={"artifact-v1": KEY}) == (
        b'{"draft":"confidential output"}'
    )
    assert first.reference.storage_reference == f"audit-artifact://{first.artifact_id}"


def test_key_rotation_creates_a_distinct_content_addressed_artifact():
    first = encrypt_audit_artifact(
        "same protected content",
        trace_id="trace-1",
        artifact_type="writer_draft",
        key=KEY,
        key_id="artifact-v1",
        nonce_source=lambda size: b"a" * size,
        created_at=NOW,
    )
    rotated = encrypt_audit_artifact(
        "same protected content",
        trace_id="trace-1",
        artifact_type="writer_draft",
        key=OTHER_KEY,
        key_id="artifact-v2",
        nonce_source=lambda size: b"a" * size,
        created_at=NOW,
    )

    assert first.plaintext_sha256 == rotated.plaintext_sha256
    assert first.artifact_id != rotated.artifact_id


def test_artifact_tampering_and_wrong_keys_fail_closed():
    artifact = encrypt_audit_artifact(
        "sensitive",
        trace_id="trace-1",
        artifact_type="final_response",
        key=KEY,
        key_id="artifact-v1",
        nonce_source=lambda size: b"a" * size,
        created_at=NOW,
    )
    tampered = artifact.model_copy(
        update={"ciphertext": artifact.ciphertext[:-1] + b"x"}
    )

    with pytest.raises(AuditArtifactEncryptionError, match="authentication"):
        decrypt_audit_artifact(tampered, keys={"artifact-v1": KEY})
    with pytest.raises(AuditArtifactEncryptionError, match="authentication"):
        decrypt_audit_artifact(artifact, keys={"artifact-v1": OTHER_KEY})
    with pytest.raises(AuditArtifactEncryptionError, match="Unknown"):
        decrypt_audit_artifact(artifact, keys={})


@pytest.mark.parametrize("value", ["not-base64", "YQ=="])
def test_artifact_key_must_be_exactly_32_base64_bytes(value):
    with pytest.raises(ValueError):
        decode_artifact_key(value)


def test_encrypted_artifact_is_immutable():
    artifact = encrypt_audit_artifact(
        "sensitive",
        trace_id="trace-1",
        artifact_type="final_response",
        key=KEY,
        key_id="artifact-v1",
        nonce_source=lambda size: b"a" * size,
        created_at=NOW,
    )
    with pytest.raises(ValidationError):
        artifact.trace_id = "changed"
