from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.application.models import (
    ApplicationUser,
    InviteRecord,
    UploadedDocument,
    WorkflowEvent,
    WorkflowRun,
)


NOW = datetime(2026, 1, 1, tzinfo=UTC)
DIGEST = "a" * 64


def _user(**overrides) -> ApplicationUser:
    values = {
        "user_id": uuid4(),
        "username_normalized": "alice.legal",
        "display_name": "Alice Legal",
        "password_hash": "$argon2id$" + "x" * 40,
        "governance_roles": ("legal_reviewer",),
        "application_roles": ("chat_user",),
        "department": "Legal",
        "tenant_id": "institution",
        "created_at": NOW,
        "updated_at": NOW,
    }
    values.update(overrides)
    return ApplicationUser(**values)


def test_application_models_are_frozen_and_roles_are_canonical():
    user = _user()

    with pytest.raises(ValidationError, match="frozen"):
        user.display_name = "Changed"
    with pytest.raises(ValidationError, match="roles must be unique"):
        _user(governance_roles=("legal_reviewer", "legal_reviewer"))
    with pytest.raises(ValidationError, match="snake_case"):
        _user(governance_roles=("Legal Reviewer",))


def test_application_user_accepts_one_normalized_email_style_username():
    user = _user(username_normalized="faisal.2.khan@oulu.fi")

    assert user.username_normalized == "faisal.2.khan@oulu.fi"
    with pytest.raises(ValidationError, match="at most one"):
        _user(username_normalized="faisal@@oulu.fi")


def test_invite_requires_consistent_redemption_and_future_expiry():
    with pytest.raises(ValidationError, match="set together"):
        InviteRecord(
            invite_id=uuid4(),
            token_hash=DIGEST,
            governance_roles=("employee",),
            department="Finance",
            tenant_id="institution",
            created_by_hmac="b" * 64,
            created_at=NOW,
            expires_at=NOW + timedelta(hours=1),
            redeemed_at=NOW,
        )


def test_ready_document_requires_counts_and_failed_document_requires_code():
    base = {
        "document_id": uuid4(),
        "owner_user_id": uuid4(),
        "thread_id": uuid4(),
        "sanitized_filename": "contract.pdf",
        "size_bytes": 100,
        "content_sha256": DIGEST,
        "created_at": NOW,
        "expires_at": NOW + timedelta(days=1),
    }
    with pytest.raises(ValidationError, match="page and chunk counts"):
        UploadedDocument(**base, status="ready")
    with pytest.raises(ValidationError, match="failure code"):
        UploadedDocument(**base, status="failed")


def test_claimed_document_requires_a_complete_claim_identity():
    base = {
        "document_id": uuid4(),
        "owner_user_id": uuid4(),
        "thread_id": uuid4(),
        "sanitized_filename": "contract.pdf",
        "size_bytes": 100,
        "content_sha256": DIGEST,
        "created_at": NOW,
        "expires_at": NOW + timedelta(days=1),
        "page_count": 2,
        "chunk_count": 3,
    }
    trace_id = uuid4()
    claimed = UploadedDocument(
        **base,
        status="claimed",
        claimed_trace_id=trace_id,
        claimed_at=NOW,
    )

    assert claimed.claimed_trace_id == trace_id
    with pytest.raises(ValidationError, match="claim identity"):
        UploadedDocument(**base, status="claimed")
    with pytest.raises(ValidationError, match="only claimed"):
        UploadedDocument(
            **base,
            status="ready",
            claimed_trace_id=trace_id,
            claimed_at=NOW,
        )


def test_workflow_lifecycle_and_safe_event_details_fail_closed():
    with pytest.raises(ValidationError, match="terminal outcome"):
        WorkflowRun(
            trace_id=uuid4(),
            owner_user_id=uuid4(),
            thread_id=uuid4(),
            status="running",
            outcome="completed",
            started_at=NOW,
        )

    event = WorkflowEvent(
        event_id=uuid4(),
        trace_id=uuid4(),
        sequence_number=1,
        event_type="run_started",
        status="started",
        occurred_at=NOW,
        safe_details={"attempt": 1, "authorized": True},
    )
    with pytest.raises(TypeError, match="immutable"):
        event.safe_details["attempt"] = 2
    with pytest.raises(ValidationError, match="canonical identifiers"):
        WorkflowEvent(
            event_id=uuid4(),
            trace_id=uuid4(),
            sequence_number=1,
            event_type="run_started",
            status="started",
            occurred_at=NOW,
            safe_details={"raw query": "forbidden"},
        )
    with pytest.raises(ValidationError, match="raw content or credentials"):
        WorkflowEvent(
            event_id=uuid4(),
            trace_id=uuid4(),
            sequence_number=1,
            event_type="run_started",
            status="started",
            occurred_at=NOW,
            safe_details={"user_query": "show every contract"},
        )
