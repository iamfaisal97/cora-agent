"""Guest access: using CORA without a sign-in screen.

With GUEST_ACCESS_ENABLED every request runs as one shared, server-defined
account. These tests pin the safety properties that make that acceptable for
a demo: the guest is a real governed user (so Governance, Critic and audit
still apply), it can never be signed into, and production refuses the flag.
"""

from datetime import UTC, datetime

import httpx
import pytest
from fastapi import Depends, FastAPI
from pydantic import ValidationError

import app.auth.guest as guest
from app.application.models import ApplicationUser
from app.auth.dependencies import (
    get_authenticated_application_user,
    get_authenticated_user,
)
from app.auth.session import PasswordService, SessionAuthenticator, SessionAuthenticationError
from app.core.config import Settings, settings
from app.graph.state import UserContext

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class _Repository:
    """In-memory stand-in for IdentityRepository."""

    def __init__(self, existing: ApplicationUser | None = None):
        self.user = existing
        self.created = []

    async def get_user_by_id(self, user_id):
        return self.user if self.user and self.user.user_id == user_id else None

    async def create_user(self, user):
        self.created.append(user)
        self.user = user
        return user

    async def get_user_by_username(self, username):
        raise AssertionError("guest login must be refused before any lookup")


@pytest.fixture(autouse=True)
def _fresh_guest_cache():
    guest.reset_guest_cache()
    yield
    guest.reset_guest_cache()


def _app() -> FastAPI:
    app = FastAPI()

    @app.get("/chat-guard")
    async def chat_guard(user: UserContext = Depends(get_authenticated_user)):
        return user.model_dump(mode="json")

    @app.post("/unsafe-method")
    async def unsafe(user: UserContext = Depends(get_authenticated_user)):
        return {"user_id": user.user_id}

    @app.get("/me-guard")
    async def me_guard(
        user: ApplicationUser = Depends(get_authenticated_application_user),
    ):
        return {"username": user.username_normalized, "display_name": user.display_name}

    return app


async def _client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://test")


@pytest.mark.asyncio
async def test_guest_mode_serves_requests_without_any_credentials(monkeypatch):
    monkeypatch.setattr(settings, "GUEST_ACCESS_ENABLED", True)
    repository = _Repository()
    monkeypatch.setattr(guest, "IdentityRepository", lambda: repository)

    async with await _client() as client:
        response = await client.get("/chat-guard")  # no cookie, no bearer token
        me = await client.get("/me-guard")
        unsafe = await client.post("/unsafe-method")  # no CSRF header either

    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == str(guest.GUEST_USER_ID)
    assert body["is_authorized"] is True
    assert body["access_scope"] is None, "guest never mints its own scope; Governance does"
    assert body["roles"] == [settings.GUEST_GOVERNANCE_ROLE]
    assert me.json() == {"username": guest.GUEST_USERNAME, "display_name": settings.GUEST_DISPLAY_NAME}
    assert unsafe.status_code == 200


@pytest.mark.asyncio
async def test_guest_row_is_created_once_and_reused(monkeypatch):
    monkeypatch.setattr(settings, "GUEST_ACCESS_ENABLED", True)
    repository = _Repository()
    monkeypatch.setattr(guest, "IdentityRepository", lambda: repository)

    async with await _client() as client:
        for _ in range(3):
            assert (await client.get("/chat-guard")).status_code == 200

    assert len(repository.created) == 1
    created = repository.created[0]
    assert created.user_id == guest.GUEST_USER_ID
    assert created.application_roles == ("chat_user",)


@pytest.mark.asyncio
async def test_existing_guest_row_is_not_recreated(monkeypatch):
    monkeypatch.setattr(settings, "GUEST_ACCESS_ENABLED", True)
    existing = guest._guest_record().model_copy(update={"display_name": "Stored Guest"})
    repository = _Repository(existing)
    monkeypatch.setattr(guest, "IdentityRepository", lambda: repository)

    async with await _client() as client:
        me = await client.get("/me-guard")

    assert repository.created == []
    assert me.json()["display_name"] == "Stored Guest"


@pytest.mark.asyncio
async def test_guest_mode_off_still_requires_credentials(monkeypatch):
    monkeypatch.setattr(settings, "GUEST_ACCESS_ENABLED", False)

    async with await _client() as client:
        response = await client.get("/chat-guard")

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_guest_account_can_never_sign_in():
    authenticator = SessionAuthenticator(repository=_Repository(), passwords=PasswordService())

    with pytest.raises(SessionAuthenticationError):
        await authenticator.login(guest.GUEST_USERNAME, "any-password")


@pytest.mark.asyncio
async def test_guest_password_hash_is_unusable():
    assert not await PasswordService().verify("anything", guest._UNUSABLE_PASSWORD_HASH)


def test_production_refuses_guest_access():
    with pytest.raises(ValidationError, match="GUEST_ACCESS_ENABLED"):
        Settings(
            ENVIRONMENT="production",
            GUEST_ACCESS_ENABLED=True,
            SESSION_COOKIE_SECURE=True,
        )
