import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import asyncpg
import pytest

from app.observability.audit.integrity import seal_audit_event
from app.observability.audit.models import AuditActorReference, AuditEventDraft
from app.observability.audit.repository import (
    AuditIdempotencyConflict,
    AuditIntegrityError,
    AuditPersistenceError,
    AuditRepository,
    _initialize_audit_connection,
)


KEY = "audit-test-key-with-at-least-thirty-two-bytes"
KEY_ID = "audit-test-v1"
NOW = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)


def _draft(*, action: str = "Planner completed") -> AuditEventDraft:
    return AuditEventDraft(
        event_id=UUID("00000000-0000-0000-0000-000000000001"),
        trace_id="trace-1",
        occurred_at=NOW,
        actor=AuditActorReference(actor_type="user", actor_id_hmac="a" * 64),
        event_type="node_completed",
        node_name="planner",
        action=action,
        idempotency_key="trace-1:planner:completed:1",
    )


class _Transaction:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False


class _Connection:
    def __init__(self, *, existing=None, previous=None, rows=None, error=None):
        self.existing = existing
        self.previous = previous
        self.rows = rows or []
        self.error = error
        self.inserted_payloads = []
        self.execute_calls = []

    def transaction(self):
        return _Transaction()

    async def execute(self, query, *args):
        self.execute_calls.append((query, args))
        if self.error is not None:
            raise self.error
        if "INSERT INTO" in query:
            self.inserted_payloads.append(args[-1])
        return "OK"

    async def fetchval(self, query, *args):
        if self.error is not None:
            raise self.error
        return self.existing

    async def fetchrow(self, query, *args):
        if self.error is not None:
            raise self.error
        return self.previous

    async def fetch(self, query, *args):
        if self.error is not None:
            raise self.error
        return self.rows


class _Pool:
    def __init__(self, connection):
        self.value = connection

    @asynccontextmanager
    async def connection(self):
        yield self.value


def _repository(connection):
    return AuditRepository(
        _Pool(connection),
        clock=lambda: NOW,
        key=KEY,
        key_id=KEY_ID,
    )


@pytest.mark.asyncio
async def test_append_allocates_first_sequence_and_persists_sealed_event():
    connection = _Connection()

    receipt = await _repository(connection).append(_draft())

    assert receipt.sequence_number == 1
    assert receipt.duplicate is False
    assert len(connection.inserted_payloads) == 1
    persisted = connection.inserted_payloads[0]
    assert persisted["previous_event_mac"] is None
    assert persisted["event_mac"] == receipt.event_mac


@pytest.mark.asyncio
async def test_append_links_to_previous_event():
    connection = _Connection(previous={"sequence_number": 4, "event_mac": "b" * 64})

    receipt = await _repository(connection).append(_draft())

    assert receipt.sequence_number == 5
    assert connection.inserted_payloads[0]["previous_event_mac"] == "b" * 64


@pytest.mark.asyncio
async def test_exact_redelivery_is_idempotent_without_second_insert():
    existing = seal_audit_event(
        _draft(),
        sequence_number=1,
        previous_event_mac=None,
        persisted_at=NOW,
        key=KEY,
        key_id=KEY_ID,
    )
    connection = _Connection(existing=existing.model_dump(mode="json"))

    receipt = await _repository(connection).append(_draft())

    assert receipt.duplicate is True
    assert connection.inserted_payloads == []


@pytest.mark.asyncio
async def test_regenerated_event_id_and_timestamp_remain_idempotent():
    existing = seal_audit_event(
        _draft(),
        sequence_number=1,
        previous_event_mac=None,
        persisted_at=NOW,
        key=KEY,
        key_id=KEY_ID,
    )
    connection = _Connection(existing=existing.model_dump(mode="json"))
    regenerated = _draft().model_copy(
        update={
            "event_id": UUID("00000000-0000-0000-0000-000000000099"),
            "occurred_at": datetime(2026, 9, 9, 12, 5, tzinfo=UTC),
        }
    )

    receipt = await _repository(connection).append(regenerated)

    assert receipt.duplicate is True
    assert receipt.event_id == existing.event_id
    assert connection.inserted_payloads == []


@pytest.mark.asyncio
async def test_idempotency_key_reuse_with_different_content_is_rejected():
    existing = seal_audit_event(
        _draft(),
        sequence_number=1,
        previous_event_mac=None,
        persisted_at=NOW,
        key=KEY,
        key_id=KEY_ID,
    )
    connection = _Connection(existing=existing.model_dump(mode="json"))

    with pytest.raises(AuditIdempotencyConflict):
        await _repository(connection).append(_draft(action="Different action"))


@pytest.mark.asyncio
async def test_database_error_is_wrapped_without_database_message():
    connection = _Connection(error=asyncpg.PostgresError("sensitive database text"))

    with pytest.raises(AuditPersistenceError, match="PostgresError") as captured:
        await _repository(connection).append(_draft())

    assert "sensitive database text" not in str(captured.value)


@pytest.mark.asyncio
async def test_cancellation_is_not_swallowed():
    connection = _Connection(error=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await _repository(connection).append(_draft())


@pytest.mark.asyncio
async def test_read_trace_rejects_malformed_persisted_payload():
    connection = _Connection(rows=[{"event_payload": {"invalid": True}}])

    with pytest.raises(AuditIntegrityError, match="malformed"):
        await _repository(connection).read_trace("trace-1")


class _InitializationConnection:
    def __init__(self, privileges):
        self.privileges = privileges
        self.codec_calls = []

    async def fetchval(self, query):
        return True

    async def fetchrow(self, query):
        return self.privileges

    async def set_type_codec(self, *args, **kwargs):
        self.codec_calls.append((args, kwargs))


@pytest.mark.asyncio
async def test_audit_connection_requires_append_only_runtime_privileges():
    allowed = _InitializationConnection(
        {
            "can_select": True,
            "can_insert": True,
            "can_update": False,
            "can_delete": False,
            "can_truncate": False,
            "can_select_artifacts": True,
            "can_insert_artifacts": True,
            "can_update_artifacts": False,
            "can_delete_artifacts": False,
            "can_insert_anchors": True,
            "can_update_anchors": False,
            "can_delete_anchors": False,
            "can_select_reviews": True,
            "can_insert_reviews": True,
            "can_update_reviews": True,
            "can_delete_reviews": False,
            "can_select_checkpoints": True,
            "can_insert_checkpoints": True,
            "can_update_checkpoints": True,
            "can_delete_checkpoints": False,
            "can_insert_exports": True,
            "can_update_exports": False,
            "can_delete_exports": False,
            "can_create_database_objects": False,
            "can_create_schema_objects": False,
            "is_superuser": False,
            "can_create_databases": False,
            "can_create_roles": False,
            "is_table_owner": False,
        }
    )
    await _initialize_audit_connection(allowed)
    assert len(allowed.codec_calls) == 1

    forbidden = _InitializationConnection(
        {
            "can_select": True,
            "can_insert": True,
            "can_update": True,
            "can_delete": False,
            "can_truncate": False,
            "can_select_artifacts": True,
            "can_insert_artifacts": True,
            "can_update_artifacts": False,
            "can_delete_artifacts": False,
            "can_insert_anchors": True,
            "can_update_anchors": False,
            "can_delete_anchors": False,
            "can_select_reviews": True,
            "can_insert_reviews": True,
            "can_update_reviews": True,
            "can_delete_reviews": False,
            "can_select_checkpoints": True,
            "can_insert_checkpoints": True,
            "can_update_checkpoints": True,
            "can_delete_checkpoints": False,
            "can_insert_exports": True,
            "can_update_exports": False,
            "can_delete_exports": False,
            "can_create_database_objects": False,
            "can_create_schema_objects": False,
            "is_superuser": False,
            "can_create_databases": False,
            "can_create_roles": False,
            "is_table_owner": False,
        }
    )
    with pytest.raises(RuntimeError, match="forbidden"):
        await _initialize_audit_connection(forbidden)


def test_audit_migration_enforces_append_only_privileges_and_trigger():
    migration = (
        Path(__file__).parents[1]
        / "app/observability/audit/migrations/001_create_audit_ledger.sql"
    ).read_text(encoding="utf-8")

    assert "BEFORE UPDATE OR DELETE OR TRUNCATE" in migration
    assert "GRANT SELECT, INSERT ON cora_audit.audit_events" in migration
    assert "REVOKE UPDATE, DELETE, TRUNCATE" in migration
    assert "UNIQUE (trace_id, sequence_number)" in migration
    assert "audit_events_payload_identity" in migration


def test_layer9_storage_migration_guards_mutable_workflow_state():
    migration = (
        Path(__file__).parents[1]
        / "app/observability/audit/migrations/002_complete_layer9_storage.sql"
    ).read_text(encoding="utf-8")

    assert "human_review_queue_state_valid" in migration
    assert "workflow_checkpoint_state_valid" in migration
    assert "guard_human_review_transition" in migration
    assert "guard_checkpoint_transition" in migration
    assert "workflow_checkpoints_review_idx" in migration
    assert "BEFORE UPDATE OR DELETE OR TRUNCATE" in migration
