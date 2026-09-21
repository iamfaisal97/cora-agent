from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.observability.audit.integrity import (
    audit_reference_hmac,
    seal_audit_event,
    verify_audit_chain,
)
from app.observability.audit.models import (
    AuditActorReference,
    AuditEventDraft,
    AuditEventEnvelope,
)


KEY = "audit-test-key-with-at-least-thirty-two-bytes"
OTHER_KEY = "other-audit-key-with-at-least-thirty-two-bytes"
KEY_ID = "audit-test-v1"
NOW = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)


def _draft(
    *,
    event_id: str = "00000000-0000-0000-0000-000000000001",
    idempotency_key: str = "trace-1:planner:completed:1",
    action: str = "Planner completed",
) -> AuditEventDraft:
    return AuditEventDraft(
        event_id=UUID(event_id),
        trace_id="trace-1",
        occurred_at=NOW,
        actor=AuditActorReference(actor_type="user", actor_id_hmac="a" * 64),
        event_type="node_completed",
        node_name="planner",
        action=action,
        tools_invoked=("search_contracts",),
        policy_decisions=("request classified",),
        idempotency_key=idempotency_key,
    )


def _chain() -> tuple[AuditEventEnvelope, AuditEventEnvelope]:
    first = seal_audit_event(
        _draft(),
        sequence_number=1,
        previous_event_mac=None,
        persisted_at=NOW,
        key=KEY,
        key_id=KEY_ID,
    )
    second = seal_audit_event(
        _draft(
            event_id="00000000-0000-0000-0000-000000000002",
            idempotency_key="trace-1:governance:completed:1",
            action="Governance completed",
        ),
        sequence_number=2,
        previous_event_mac=first.event_mac,
        persisted_at=NOW + timedelta(seconds=1),
        key=KEY,
        key_id=KEY_ID,
    )
    return first, second


def test_sealing_is_deterministic_and_event_is_immutable():
    first = seal_audit_event(
        _draft(),
        sequence_number=1,
        previous_event_mac=None,
        persisted_at=NOW,
        key=KEY,
        key_id=KEY_ID,
    )
    second = seal_audit_event(
        AuditEventDraft.model_validate(
            dict(reversed(list(_draft().model_dump(mode="json").items())))
        ),
        sequence_number=1,
        previous_event_mac=None,
        persisted_at=NOW,
        key=KEY,
        key_id=KEY_ID,
    )

    assert first.event_mac == second.event_mac
    with pytest.raises(ValidationError):
        first.action = "changed"


def test_chain_verification_accepts_valid_linkage_and_anchor():
    events = _chain()

    result = verify_audit_chain(
        events,
        keys={KEY_ID: KEY},
        expected_event_count=2,
        expected_head_event_mac=events[-1].event_mac,
    )

    assert result.valid is True
    assert result.errors == ()
    assert result.event_count == 2


@pytest.mark.parametrize(
    "events_factory, expected_error",
    [
        (
            lambda events: (
                events[0].model_copy(update={"action": "tampered"}),
                events[1],
            ),
            "event MAC mismatch",
        ),
        (lambda events: (events[1], events[0]), "stored sequence"),
        (lambda events: (events[1],), "stored sequence"),
        (lambda events: (events[0], events[0]), "duplicate event ID"),
    ],
)
def test_chain_verification_detects_tampering_missing_reordered_and_duplicate_events(
    events_factory,
    expected_error,
):
    result = verify_audit_chain(events_factory(_chain()), keys={KEY_ID: KEY})

    assert result.valid is False
    assert any(expected_error in error for error in result.errors)


def test_chain_verification_detects_deleted_tail_with_external_anchor():
    first, second = _chain()

    result = verify_audit_chain(
        (first,),
        keys={KEY_ID: KEY},
        expected_event_count=2,
        expected_head_event_mac=second.event_mac,
    )

    assert result.valid is False
    assert "event count mismatch" in result.errors[0]
    assert "head event MAC mismatch" in result.errors[1]


def test_chain_verification_rejects_unknown_or_wrong_key():
    events = _chain()

    unknown = verify_audit_chain(events, keys={})
    wrong = verify_audit_chain(events, keys={KEY_ID: OTHER_KEY})

    assert any("unknown audit key ID" in error for error in unknown.errors)
    assert any("event MAC mismatch" in error for error in wrong.errors)


def test_reference_hmac_is_deterministic_and_domain_separated():
    first = audit_reference_hmac("record", "contract-1", key=KEY)
    same = audit_reference_hmac("record", "contract-1", key=KEY)
    different_domain = audit_reference_hmac("actor", "contract-1", key=KEY)

    assert first == same
    assert first != different_domain
    assert len(first) == 64


@pytest.mark.parametrize(
    ("sequence_number", "previous_event_mac"),
    [(1, "b" * 64), (2, None)],
)
def test_event_envelope_rejects_invalid_chain_position(
    sequence_number,
    previous_event_mac,
):
    sealed = seal_audit_event(
        _draft(),
        sequence_number=1,
        previous_event_mac=None,
        persisted_at=NOW,
        key=KEY,
        key_id=KEY_ID,
    )
    payload = sealed.model_dump(mode="json")
    payload.update(
        sequence_number=sequence_number,
        previous_event_mac=previous_event_mac,
    )

    with pytest.raises(ValidationError):
        AuditEventEnvelope.model_validate(payload)
