from contextlib import asynccontextmanager
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from app.application.models import ApplicationUser, UploadedDocument, WorkflowEvent
from app.application.repository import (
    DocumentRepository,
    IdentityRepository,
    WorkflowRunRepository,
)


NOW = datetime(2026, 1, 1, tzinfo=UTC)


class _Connection:
    def __init__(self, *, row=None, status="UPDATE 1"):
        self.row = row
        self.status = status
        self.calls = []

    async def fetchrow(self, query, *args):
        self.calls.append(("fetchrow", query, args))
        return self.row

    async def execute(self, query, *args):
        self.calls.append(("execute", query, args))
        return self.status


class _Transaction:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False


class _IndexingConnection(_Connection):
    def transaction(self):
        return _Transaction()

    async def fetchval(self, query, *args):
        self.calls.append(("fetchval", query, args))
        return True

    async def executemany(self, query, args):
        self.calls.append(("executemany", query, args))


class _Pool:
    def __init__(self, connection):
        self.value = connection

    @asynccontextmanager
    async def connection(self):
        yield self.value


def _user_row():
    user_id = uuid4()
    return {
        "user_id": user_id,
        "username_normalized": "alice",
        "display_name": "Alice",
        "password_hash": "$argon2id$" + "x" * 40,
        "governance_roles": ["employee"],
        "application_roles": ["chat_user"],
        "department": "Legal",
        "tenant_id": "institution",
        "is_active": True,
        "created_at": NOW,
        "updated_at": NOW,
    }


@pytest.mark.asyncio
async def test_identity_repository_uses_parameterized_user_insert():
    row = _user_row()
    connection = _Connection(row=row)
    repository = IdentityRepository(pool=_Pool(connection))
    user = ApplicationUser(**row)

    stored = await repository.create_user(user)

    assert stored == user
    _, query, args = connection.calls[0]
    assert "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)" in query
    assert args[1] == "alice"
    assert args[4] == ["employee"]


@pytest.mark.asyncio
async def test_identity_lookup_by_id_is_parameterized():
    row = _user_row()
    connection = _Connection(row=row)
    repository = IdentityRepository(pool=_Pool(connection))

    stored = await repository.get_user_by_id(row["user_id"])

    assert stored.user_id == row["user_id"]
    _, query, args = connection.calls[0]
    assert "WHERE user_id=$1" in query
    assert args == (row["user_id"],)


@pytest.mark.asyncio
async def test_session_revocation_is_token_hash_scoped():
    connection = _Connection(status="UPDATE 1")
    repository = IdentityRepository(pool=_Pool(connection))

    changed = await repository.revoke_session("a" * 64, revoked_at=NOW)

    assert changed is True
    _, query, args = connection.calls[0]
    assert "WHERE token_hash=$1" in query
    assert args == ("a" * 64, NOW)


@pytest.mark.asyncio
async def test_document_lookup_is_always_owner_scoped():
    document_id = uuid4()
    owner_user_id = uuid4()
    row = {
        "document_id": document_id,
        "owner_user_id": owner_user_id,
        "thread_id": uuid4(),
        "sanitized_filename": "contract.pdf",
        "media_type": "application/pdf",
        "size_bytes": 100,
        "content_sha256": "b" * 64,
        "status": "uploaded",
        "page_count": None,
        "chunk_count": None,
        "failure_code": None,
        "created_at": NOW,
        "expires_at": datetime(2026, 1, 2, tzinfo=UTC),
    }
    connection = _Connection(row=row)
    repository = DocumentRepository(pool=_Pool(connection))

    stored = await repository.get_owned_document(document_id, owner_user_id)

    assert stored == UploadedDocument(**row)
    _, query, args = connection.calls[0]
    assert "document_id=$1 AND owner_user_id=$2" in query
    assert args == (document_id, owner_user_id)


@pytest.mark.asyncio
async def test_workflow_event_insert_contains_only_safe_event_contract():
    event = WorkflowEvent(
        event_id=uuid4(),
        trace_id=uuid4(),
        sequence_number=1,
        event_type="node_completed",
        node_name="governance",
        status="succeeded",
        occurred_at=NOW,
        safe_details={"is_compliant": True, "record_count": 2},
    )
    row = event.model_dump()
    connection = _Connection(row=row)
    repository = WorkflowRunRepository(pool=_Pool(connection))

    stored = await repository.append_event(event)

    assert stored == event
    _, query, args = connection.calls[0]
    assert "safe_details" in query
    assert args[-1] == {"is_compliant": True, "record_count": 2}
    assert "query" not in args[-1]
    assert "evidence" not in args[-1]


@pytest.mark.asyncio
async def test_document_claim_is_atomic_owner_thread_trace_and_expiry_scoped():
    owner_user_id = uuid4()
    document_id = uuid4()
    thread_id = uuid4()
    trace_id = uuid4()
    row = {
        "document_id": document_id,
        "owner_user_id": owner_user_id,
        "thread_id": thread_id,
        "sanitized_filename": "contract.pdf",
        "media_type": "application/pdf",
        "size_bytes": 100,
        "content_sha256": "b" * 64,
        "status": "claimed",
        "page_count": 1,
        "chunk_count": 1,
        "failure_code": None,
        "claimed_trace_id": trace_id,
        "claimed_at": NOW,
        "created_at": NOW,
        "expires_at": datetime(2026, 1, 2, tzinfo=UTC),
    }
    connection = _Connection(row=row)
    repository = DocumentRepository(pool=_Pool(connection))

    claimed = await repository.claim_ready_document(
        document_id=document_id,
        owner_user_id=owner_user_id,
        thread_id=thread_id,
        trace_id=trace_id,
        claimed_at=NOW,
    )

    assert claimed.status == "claimed"
    _, query, args = connection.calls[0]
    assert "status='ready'" in query
    assert "expires_at>$5" in query
    assert "owner_user_id=$2 AND thread_id=$3" in query
    assert args == (document_id, owner_user_id, thread_id, trace_id, NOW)


@pytest.mark.asyncio
async def test_document_claim_release_is_owner_thread_and_trace_scoped():
    owner_user_id = uuid4()
    document_id = uuid4()
    thread_id = uuid4()
    trace_id = uuid4()
    connection = _Connection(status="UPDATE 1")
    repository = DocumentRepository(pool=_Pool(connection))

    released = await repository.release_document_claim(
        document_id=document_id,
        owner_user_id=owner_user_id,
        thread_id=thread_id,
        trace_id=trace_id,
    )

    assert released is True
    _, query, args = connection.calls[0]
    assert "SET status='ready', claimed_trace_id=NULL, claimed_at=NULL" in query
    assert "owner_user_id=$2 AND thread_id=$3" in query
    assert "status='claimed' AND claimed_trace_id=$4" in query
    assert args == (document_id, owner_user_id, thread_id, trace_id)


@pytest.mark.asyncio
async def test_finalize_indexing_stores_chunks_and_ready_state_in_one_transaction():
    owner_user_id = uuid4()
    document_id = uuid4()
    row = {
        "document_id": document_id,
        "owner_user_id": owner_user_id,
        "thread_id": uuid4(),
        "sanitized_filename": "contract.pdf",
        "media_type": "application/pdf",
        "size_bytes": 100,
        "content_sha256": "b" * 64,
        "status": "ready",
        "page_count": 1,
        "chunk_count": 1,
        "failure_code": None,
        "claimed_trace_id": None,
        "claimed_at": None,
        "created_at": NOW,
        "expires_at": datetime(2026, 1, 2, tzinfo=UTC),
    }
    connection = _IndexingConnection(row=row)
    repository = DocumentRepository(pool=_Pool(connection))
    from app.application.models import UploadedDocumentChunk

    chunk = UploadedDocumentChunk(
        chunk_id=uuid4(),
        document_id=document_id,
        page_number=1,
        chunk_ordinal=0,
        chunk_text="Termination clause",
        plaintext_sha256="c" * 64,
        embedding=(0.0,) * 1024,
        created_at=NOW,
    )

    ready = await repository.finalize_indexing(
        owner_user_id=owner_user_id,
        chunks=(chunk,),
        page_count=1,
    )

    assert ready.status == "ready"
    assert [call[0] for call in connection.calls] == [
        "fetchval",
        "executemany",
        "fetchrow",
    ]
    assert "status='indexing'" in connection.calls[0][1]
    assert "SET status='ready'" in connection.calls[2][1]
