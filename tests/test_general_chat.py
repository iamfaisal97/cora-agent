from uuid import uuid4

import pytest
from pydantic import ValidationError

import app.api.routes.chat as chat_module
from app.api.models import ChatRequest
from app.api.routes.chat import ChatExecutionService
from app.graph.nodes.writer import INSUFFICIENT_EVIDENCE_RESPONSE
from app.graph.state import GovernanceMetadata, UserContext


def _user() -> UserContext:
    return UserContext(
        user_id=str(uuid4()),
        roles=["legal"],
        department="Legal",
        is_authorized=True,
        access_scope=None,
    )


@pytest.mark.asyncio
async def test_plain_question_always_invokes_governed_workflow(monkeypatch):
    captured = {}

    async def workflow(state):
        captured.update(state)
        return {
            **state,
            "final_response": INSUFFICIENT_EVIDENCE_RESPONSE,
            "governance_metadata": GovernanceMetadata(is_compliant=True),
            "writer_metadata": {
                "status": "insufficient_evidence",
                "response_type": "insufficient_evidence",
                "citations_used": [],
                "evidence_sufficient": False,
                "failure_reason": "No matching contract clauses.",
            },
            "retrieved_clauses": [],
            "retrieved_upload_chunks": [],
            "evidence_packages": [],
            "audit_trace": [],
        }

    async def no_trace_url(_trace_id):
        return None

    monkeypatch.setattr(chat_module, "invoke_workflow", workflow)
    monkeypatch.setattr(chat_module, "async_private_trace_url", no_trace_url)

    response = await ChatExecutionService(persist_runs=False).execute(
        ChatRequest(message="Summarize renewal terms", thread_id=uuid4()),
        _user(),
    )

    assert captured["user_query"] == "Summarize renewal terms"
    assert response.mode == "governed"
    assert response.outcome == "insufficient_evidence"
    assert response.policy_compliant is True


def test_browser_cannot_select_general_mode():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ChatRequest(
            message="Explain recursion",
            thread_id=uuid4(),
            mode="general",
        )


def test_chat_request_contract_has_no_mode_field():
    request = ChatRequest(message="Hello", thread_id=uuid4())

    assert "mode" not in request.model_dump()
