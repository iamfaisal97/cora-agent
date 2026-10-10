from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import httpx
import pytest

import app.api.routes.chat as chat_module
import app.api.routes.documents as documents_module
from app.api.app import create_app
from app.api.models import ChatResponse
from app.application.models import UploadedDocument, WorkflowEvent
from app.application.repository import (
    ApplicationRepositoryError,
    DocumentUnavailableError,
)
from app.auth.dependencies import get_oidc_verifier
from app.auth.models import AuthenticatedPrincipal
from app.auth.oidc import TokenVerificationError
from app.core.config import settings


TOKEN = "signed-institutional-access-token"
USER_ID = "00000000-0000-0000-0000-000000000321"
NOW = datetime(2026, 9, 21, tzinfo=UTC)


class _Verifier:
    async def verify(self, token: str) -> AuthenticatedPrincipal:
        if token != TOKEN:
            raise TokenVerificationError("invalid token")
        return AuthenticatedPrincipal(
            subject=USER_ID,
            issuer="https://identity.example/realms/cora",
            tenant_id="institution-tenant",
            roles=("legal",),
            department="Legal",
            authentication_methods=("pwd", "mfa"),
        )


class _IngestionService:
    def __init__(self) -> None:
        self.calls = []

    async def ingest(self, **kwargs):
        self.calls.append(kwargs)
        return UploadedDocument(
            document_id=uuid4(),
            owner_user_id=kwargs["owner_user_id"],
            thread_id=kwargs["thread_id"],
            sanitized_filename="agreement.pdf",
            size_bytes=len(kwargs["content"]),
            content_sha256="a" * 64,
            status="ready",
            page_count=2,
            chunk_count=3,
            created_at=NOW,
            expires_at=NOW + timedelta(hours=1),
        )


class _StreamingService:
    async def execute(self, request, user_context, *, on_event=None):
        trace_id = uuid4()
        if on_event is not None:
            await on_event(
                WorkflowEvent(
                    event_id=uuid4(),
                    trace_id=trace_id,
                    sequence_number=1,
                    event_type="node_started",
                    node_name="governance",
                    status="started",
                    occurred_at=NOW,
                    safe_details={"authorized": True},
                )
            )
        return ChatResponse(
            message="Publication-safe answer.",
            trace_id=trace_id,
            outcome="completed",
            mode="governed",
            policy_compliant=True,
            retrieval_tools=("hybrid_clause_search",),
            retrieved_record_count=1,
            audit_event_count=7,
            trace_url="https://langfuse.example/project/trace",
        )


class _FailingStreamingService:
    async def execute(self, request, user_context, *, on_event=None):
        raise ApplicationRepositoryError("secret database failure")


class _UnavailableDocumentStreamingService:
    async def execute(self, request, user_context, *, on_event=None):
        raise DocumentUnavailableError("expired private document details")


def _app(monkeypatch, *, ingestion=None, streaming=None):
    monkeypatch.setattr(settings, "OIDC_ENABLED", True)
    app = create_app()

    async def verifier_override():
        return _Verifier()

    app.dependency_overrides[get_oidc_verifier] = verifier_override
    if ingestion is not None:
        async def ingestion_override():
            return ingestion

        app.dependency_overrides[
            documents_module.get_document_ingestion_service
        ] = ingestion_override
    if streaming is not None:
        async def streaming_override():
            return streaming

        app.dependency_overrides[chat_module.get_chat_execution_service] = (
            streaming_override
        )
    return app


@pytest.mark.asyncio
async def test_document_upload_requires_authentication(monkeypatch):
    app = _app(monkeypatch, ingestion=_IngestionService())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/documents",
            data={"thread_id": str(uuid4())},
            files={"file": ("agreement.pdf", b"%PDF-1.7 content", "application/pdf")},
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_document_upload_returns_only_safe_receipt(monkeypatch):
    ingestion = _IngestionService()
    app = _app(monkeypatch, ingestion=ingestion)
    transport = httpx.ASGITransport(app=app)
    raw = b"%PDF-1.7 private contract bytes"
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/documents",
            headers={"authorization": f"Bearer {TOKEN}"},
            data={"thread_id": str(UUID(int=11))},
            files={"file": ("../agreement.pdf", raw, "application/pdf")},
        )

    assert response.status_code == 201
    payload = response.json()
    assert set(payload) == {
        "document_id",
        "sanitized_filename",
        "status",
        "page_count",
        "chunk_count",
        "expires_at",
    }
    assert raw not in response.content
    assert ingestion.calls[0]["owner_user_id"] == UUID(USER_ID)
    assert ingestion.calls[0]["content"] == raw


@pytest.mark.asyncio
async def test_stream_emits_safe_status_then_verified_final(monkeypatch):
    app = _app(monkeypatch, streaming=_StreamingService())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat/stream",
            headers={"authorization": f"Bearer {TOKEN}"},
            json={"message": "private user query", "thread_id": str(UUID(int=12))},
        )

    assert response.status_code == 200
    assert "event: status" in response.text
    assert '"node_name": "governance"' in response.text
    assert "event: final" in response.text
    assert "Publication-safe answer." in response.text
    assert "private user query" not in response.text


@pytest.mark.asyncio
async def test_stream_failure_is_generic_and_never_streams_exception(monkeypatch):
    app = _app(monkeypatch, streaming=_FailingStreamingService())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat/stream",
            headers={"authorization": f"Bearer {TOKEN}"},
            json={"message": "question", "thread_id": str(UUID(int=13))},
        )

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "response_unavailable" in response.text
    assert "secret database failure" not in response.text


@pytest.mark.asyncio
async def test_stream_reports_unavailable_document_without_leaking_details(monkeypatch):
    app = _app(monkeypatch, streaming=_UnavailableDocumentStreamingService())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat/stream",
            headers={"authorization": f"Bearer {TOKEN}"},
            json={"message": "question", "thread_id": str(UUID(int=14))},
        )

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "document_unavailable" in response.text
    assert "expired private document details" not in response.text
