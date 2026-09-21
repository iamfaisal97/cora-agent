from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.observability.audit.models import AuditActorReference
from app.policies.crypto import (
    candidate_digest,
    candidate_mac,
    decrypt_policy_payload,
    encrypt_policy_payload,
    verify_candidate,
)
from app.policies.models import PolicyRuleCandidate, PolicyRules, RolePolicyRule, utc_now


def _candidate() -> PolicyRuleCandidate:
    base = {
        "schema_version": "cora.policy-candidate.v1",
        "candidate_id": uuid4(),
        "source_document_ids": (uuid4(),),
        "created_by": AuditActorReference(actor_type="user", actor_id_hmac="a" * 64),
        "created_at": utc_now(),
        "model_name": "test-model",
        "prompt_version": "test-v1",
        "rules": PolicyRules(
            roles={
                "faculty": RolePolicyRule(
                    department_scope="own", max_sensitivity="internal"
                )
            },
            default=RolePolicyRule(
                department_scope="own", max_sensitivity="public"
            ),
        ),
        "conflicts": (),
    }
    return PolicyRuleCandidate(
        **base,
        candidate_sha256=candidate_digest(base),
        key_id=settings.POLICY_HMAC_KEY_ID,
        candidate_mac=candidate_mac(base),
    )


def test_encrypted_policy_payload_round_trips_and_binds_context():
    payload = encrypt_policy_payload(b"confidential policy text", context="document:1")
    assert decrypt_policy_payload(payload, context="document:1") == b"confidential policy text"
    with pytest.raises(Exception):
        decrypt_policy_payload(payload, context="document:2")


def test_candidate_mac_is_deterministic_and_detects_rule_mutation():
    candidate = _candidate()
    payload = candidate.model_dump(mode="json")
    assert verify_candidate(payload) is True
    assert candidate_mac(payload) == candidate.candidate_mac

    payload["rules"]["roles"]["faculty"]["max_sensitivity"] = "restricted"
    assert verify_candidate(payload) is False


def test_policy_contracts_are_frozen_and_reject_invalid_broad_scope():
    candidate = _candidate()
    with pytest.raises(ValidationError):
        candidate.rules.roles["faculty"].max_sensitivity = "restricted"
    with pytest.raises(ValidationError, match="broad"):
        RolePolicyRule(department_scope="broad", max_sensitivity="public")
    with pytest.raises(TypeError, match="immutable"):
        candidate.rules.roles["faculty"] = RolePolicyRule(
            department_scope="all", max_sensitivity="restricted"
        )
