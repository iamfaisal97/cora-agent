from copy import deepcopy

import pytest

from app.core.integrity import artifact_digest, canonical_json, review_mac


_KEY = "a" * 32
_OTHER_KEY = "b" * 32
_KEY_ID = "test-v1"


def _review_state() -> dict:
    return {
        "trace_id": "trace-1",
        "user_query": "Summarize termination terms",
        "risk_level": "High",
        "user_context": {
            "user_id": "u-1",
            "tenant_id": "institution-tenant",
            "roles": ["faculty"],
            "department": "Physics",
            "is_authorized": True,
            "access_scope": {
                "accessible_departments": ["Physics"],
                "max_sensitivity": "internal",
            },
        },
        "retrieval_constraints": {"departments": ["Physics"]},
        "governance_metadata": {
            "is_compliant": True,
            "policy_source": "repository",
            "policy_activation_id": "activation-1",
            "policy_digest": "a" * 64,
            "policy_key_id": "policy-v1",
        },
        "evidence_packages": [{"citations": ["citation-1"]}],
        "draft_response": "The notice period is 30 days.",
        "writer_metadata": {"status": "generated"},
    }


def test_canonical_json_and_sha256_are_deterministic():
    left = {"z": [3, 2, 1], "a": {"second": 2, "first": 1}}
    right = {"a": {"first": 1, "second": 2}, "z": [3, 2, 1]}

    assert canonical_json(left) == canonical_json(right)
    assert artifact_digest(left) == artifact_digest(right)
    assert artifact_digest(left) == (
        "718b29e71122ce7f6ca08a28bb8cc81ecd32044f0a12971d81bd3d1df1b7b519"
    )


def test_review_mac_is_deterministic_and_dictionary_order_independent():
    state = _review_state()
    reordered = dict(reversed(list(state.items())))
    reordered["user_context"] = dict(
        reversed(list(state["user_context"].items()))
    )

    first = review_mac(state, key=_KEY, key_id=_KEY_ID)
    second = review_mac(state, key=_KEY, key_id=_KEY_ID)

    assert first == second
    assert first == review_mac(reordered, key=_KEY, key_id=_KEY_ID)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("draft_response", "Tampered draft"),
        ("evidence_packages", []),
        ("governance_metadata", {"is_compliant": False}),
        ("user_context", {"is_authorized": False}),
        ("user_query", "A different query"),
        ("risk_level", "Low"),
    ],
)
def test_review_mac_changes_when_governed_content_changes(field, replacement):
    original = _review_state()
    changed = deepcopy(original)
    changed[field] = replacement

    assert review_mac(original, key=_KEY, key_id=_KEY_ID) != review_mac(
        changed,
        key=_KEY,
        key_id=_KEY_ID,
    )


def test_review_mac_changes_with_key_or_key_identifier():
    state = _review_state()

    expected = review_mac(state, key=_KEY, key_id=_KEY_ID)

    assert expected != review_mac(state, key=_OTHER_KEY, key_id=_KEY_ID)
    assert expected != review_mac(state, key=_KEY, key_id="rotated-v2")


def test_review_mac_changes_when_access_scope_changes():
    original = _review_state()
    changed = deepcopy(original)
    changed["user_context"]["access_scope"]["max_sensitivity"] = "restricted"

    assert review_mac(original, key=_KEY, key_id=_KEY_ID) != review_mac(
        changed,
        key=_KEY,
        key_id=_KEY_ID,
    )


def test_review_mac_changes_when_verified_tenant_changes():
    original = _review_state()
    changed = deepcopy(original)
    changed["user_context"]["tenant_id"] = "another-tenant"

    assert review_mac(original, key=_KEY, key_id=_KEY_ID) != review_mac(
        changed,
        key=_KEY,
        key_id=_KEY_ID,
    )


def test_review_mac_changes_when_active_policy_binding_changes():
    original = _review_state()
    changed = deepcopy(original)
    changed["governance_metadata"]["policy_digest"] = "b" * 64

    assert review_mac(original, key=_KEY, key_id=_KEY_ID) != review_mac(
        changed,
        key=_KEY,
        key_id=_KEY_ID,
    )


def test_review_mac_binds_the_claimed_upload_reference():
    original = _review_state()
    original["uploaded_document"] = {
        "document_id": "00000000-0000-0000-0000-000000000001",
        "trace_id": "00000000-0000-0000-0000-000000000002",
        "content_sha256": "c" * 64,
    }
    changed = deepcopy(original)
    changed["uploaded_document"]["content_sha256"] = "d" * 64

    assert review_mac(original, key=_KEY, key_id=_KEY_ID) != review_mac(
        changed,
        key=_KEY,
        key_id=_KEY_ID,
    )
