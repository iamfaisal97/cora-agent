from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

import app.api.routes.chat as chat_module
from app.api.models import ChatRequest
from app.api.routes.chat import ChatExecutionService
from app.application.models import UploadedDocument, WorkflowEvent
from app.graph.state import AccessScope, GovernanceMetadata, UserContext


NOW = datetime(2026, 9, 21, tzinfo=UTC)
OWNER_ID = UUID("00000000-0000-0000-0000-000000000321")


def _user() -> UserContext:
    return UserContext(
        user_id=str(OWNER_ID),
        roles=["legal"],
        department="Legal",
        is_authorized=True,
        access_scope=AccessScope(
            accessible_departments=["Legal"],
            max_sensitivity="confidential",
        ),
    )


class _RunRepository:
    def __init__(self) -> None:
        self.run = None
        self.events = []
        self.completions = []

    async def create_run(self, run):
        self.run = run
        return run

    async def append_next_event(self, **kwargs):
        event = WorkflowEvent(
            event_id=kwargs["event_id"],
            trace_id=kwargs["trace_id"],
            sequence_number=len(self.events) + 1,
            event_type=kwargs["event_type"],
            node_name=kwargs["node_name"],
            status=kwargs["status"],
            occurred_at=kwargs["occurred_at"],
            safe_details=kwargs["safe_details"],
        )
        self.events.append(event)
        return event

    async def complete_run(self, **kwargs):
        self.completions.append(kwargs)
        return None


class _DocumentRepository:
    def __init__(self, document_id: UUID, thread_id: UUID) -> None:
        self.document_id = document_id
        self.thread_id = thread_id
        self.claims = []
        self.released = []

    async def claim_ready_document(self, **kwargs):
        self.claims.append(kwargs)
        return UploadedDocument(
            document_id=self.document_id,
            owner_user_id=OWNER_ID,
            thread_id=self.thread_id,
            sanitized_filename="agreement.pdf",
            size_bytes=100,
            content_sha256="a" * 64,
            status="claimed",
            page_count=1,
            chunk_count=1,
            claimed_trace_id=kwargs["trace_id"],
            claimed_at=kwargs["claimed_at"],
            created_at=NOW,
            expires_at=NOW + timedelta(hours=1),
        )

    async def release_document_claim(self, **kwargs):
        self.released.append(kwargs)
        return True


def _workflow_result(state):
    return {
        **state,
        "final_response": "The upload requires notice [upload_00000000-0000-0000-0000-000000000010_page_1_chunk_0].",
        "governance_metadata": GovernanceMetadata(is_compliant=True),
        "writer_metadata": {
            "status": "generated",
            "response_type": "summary",
            "citations_used": [
                "[upload_00000000-0000-0000-0000-000000000010_page_1_chunk_0]"
            ],
            "evidence_sufficient": True,
        },
        "critic_verdict": {
            "decision": "approve",
            "grounding_ok": True,
            "citations_ok": True,
            "policy_ok": True,
            "leakage_ok": True,
            "review_mac": "a" * 64,
            "review_key_id": "development-integrity-v1",
        },
        "retrieved_clauses": [],
        "retrieved_upload_chunks": [{"safe": "counted only"}],
        "evidence_packages": [
            {
                "citations": [
                    {
                        "source_kind": "user_upload",
                        "citation_id": "[upload_00000000-0000-0000-0000-000000000010_page_1_chunk_0]",
                        "chunk_id": "00000000-0000-0000-0000-000000000020",
                        "document_id": "00000000-0000-0000-0000-000000000010",
                        "document_name": "agreement.pdf",
                        "page_number": 1,
                        "chunk_ordinal": 0,
                        "chunk_text": "PRIVATE UPLOAD TEXT",
                    }
                ],
                "formatted_context": "PRIVATE UPLOAD TEXT",
            }
        ],
        "audit_trace": [],
    }


@pytest.mark.asyncio
async def test_execution_claims_upload_persists_progress_and_releases_for_followup(
    monkeypatch,
):
    thread_id = uuid4()
    document_id = uuid4()
    runs = _RunRepository()
    documents = _DocumentRepository(document_id, thread_id)
    delivered = []

    async def workflow(state, *, event_sink):
        assert state["uploaded_document"].document_id == document_id
        assert state["uploaded_document"].owner_user_id == OWNER_ID
        await event_sink("node_started", "planner", "started", {})
        await event_sink("node_completed", "planner", "succeeded", {})
        return _workflow_result(state)

    async def no_trace_url(_trace_id):
        return None

    monkeypatch.setattr(chat_module, "invoke_workflow", workflow)
    monkeypatch.setattr(chat_module, "async_private_trace_url", no_trace_url)
    service = ChatExecutionService(
        run_repository=runs,
        document_repository=documents,
    )

    response = await service.execute(
        ChatRequest(
            message="Compare this upload",
            thread_id=thread_id,
            document_id=document_id,
        ),
        _user(),
        on_event=lambda event: _capture(delivered, event),
    )

    assert response.outcome == "completed"
    assert response.retrieved_record_count == 1
    assert response.citations[0].source_kind == "user_upload"
    assert "PRIVATE UPLOAD TEXT" not in response.model_dump_json()
    assert [event.sequence_number for event in runs.events] == [1, 2, 3, 4]
    assert [event.event_type for event in delivered] == [
        "run_started",
        "node_started",
        "node_completed",
        "run_completed",
    ]
    assert documents.released[0]["document_id"] == document_id
    assert documents.released[0]["owner_user_id"] == OWNER_ID
    assert documents.released[0]["thread_id"] == thread_id
    assert documents.released[0]["trace_id"] == documents.claims[0]["trace_id"]
    assert runs.completions[0]["status"] == "completed"


@pytest.mark.asyncio
async def test_execution_failure_never_returns_draft_and_releases_upload_claim(
    monkeypatch,
):
    thread_id = uuid4()
    document_id = uuid4()
    runs = _RunRepository()
    documents = _DocumentRepository(document_id, thread_id)

    async def failing_workflow(state, *, event_sink):
        raise RuntimeError("unverified draft: secret")

    monkeypatch.setattr(chat_module, "invoke_workflow", failing_workflow)
    service = ChatExecutionService(
        run_repository=runs,
        document_repository=documents,
    )

    with pytest.raises(RuntimeError, match="unverified draft"):
        await service.execute(
            ChatRequest(
                message="Analyze",
                thread_id=thread_id,
                document_id=document_id,
            ),
            _user(),
        )

    assert documents.released[0]["document_id"] == document_id
    assert documents.released[0]["owner_user_id"] == OWNER_ID
    assert documents.released[0]["thread_id"] == thread_id
    assert documents.released[0]["trace_id"] == documents.claims[0]["trace_id"]
    assert runs.completions[0]["status"] == "failed"
    assert runs.events[-1].safe_details == {"outcome": "failed"}


async def _capture(events, event):
    events.append(event)
