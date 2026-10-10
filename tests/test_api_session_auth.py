from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest

from app.api.app import create_app
from app.application.models import ApplicationUser, SessionRecord
from app.auth.dependencies import get_session_authenticator
from app.auth.session import IssuedSession, SessionAuthenticationError, secret_digest
from app.core.config import settings


NOW = datetime(2026, 1, 1, tzinfo=UTC)
TOKEN = "opaque-session-token-never-returned-in-json"


def _user() -> ApplicationUser:
    return ApplicationUser(
        user_id=uuid4(),
        username_normalized="alice",
        display_name="Alice",
        password_hash="$argon2id$" + "x" * 40,
        governance_roles=("legal",),
        application_roles=("chat_user",),
        department="Legal",
        tenant_id="institution",
        created_at=NOW,
        updated_at=NOW,
    )


class _Authenticator:
    def __init__(self):
        self.user = _user()
        self.valid = False
        self.revoked = []

    def issued(self):
        return IssuedSession(
            token=TOKEN,
            user=self.user,
            record=SessionRecord(
                token_hash=secret_digest(TOKEN),
                user_id=self.user.user_id,
                issued_at=NOW,
                expires_at=NOW + timedelta(hours=12),
                last_seen_at=NOW,
            ),
        )

    async def login(self, username, password):
        if username.lower() != "alice" or password != "valid-password":
            raise SessionAuthenticationError("internal detail")
        self.valid = True
        return self.issued()

    async def register_from_invite(self, **kwargs):
        self.user = self.user.model_copy(
            update={"username_normalized": kwargs["username"].strip().lower()}
        )
        self.valid = True
        return self.issued()

    async def authenticate(self, token):
        if not self.valid or token != TOKEN:
            raise SessionAuthenticationError("invalid")
        return self.user

    async def logout(self, token):
        self.revoked.append(token)
        self.valid = False


@pytest.fixture
def session_api(monkeypatch):
    monkeypatch.setattr(settings, "SESSION_AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "SESSION_COOKIE_SECURE", False)
    authenticator = _Authenticator()
    app = create_app()

    async def override():
        return authenticator

    app.dependency_overrides[get_session_authenticator] = override
    return app, authenticator


async def _csrf(client: httpx.AsyncClient) -> str:
    response = await client.get("/api/v1/auth/csrf")
    assert response.status_code == 200
    return response.json()["csrf_token"]


@pytest.mark.asyncio
async def test_login_requires_csrf_and_sets_opaque_httponly_cookie(session_api):
    app, _ = session_api
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        rejected = await client.post(
            "/api/v1/auth/login",
            json={"username": "alice", "password": "valid-password"},
        )
        csrf = await _csrf(client)
        response = await client.post(
            "/api/v1/auth/login",
            headers={"x-csrf-token": csrf},
            json={"username": "alice", "password": "valid-password"},
        )

    assert rejected.status_code == 403
    assert response.status_code == 200
    assert response.json()["username"] == "alice"
    assert TOKEN not in response.text
    session_cookie = next(
        value for value in response.headers.get_list("set-cookie")
        if value.startswith(f"{settings.SESSION_COOKIE_NAME}=")
    )
    assert "HttpOnly" in session_cookie
    assert "SameSite=lax" in session_cookie


@pytest.mark.asyncio
async def test_invalid_login_is_generic(session_api):
    app, _ = session_api
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        csrf = await _csrf(client)
        response = await client.post(
            "/api/v1/auth/login",
            headers={"x-csrf-token": csrf},
            json={"username": "alice", "password": "wrong"},
        )

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication failed."}
    assert "internal detail" not in response.text


@pytest.mark.asyncio
async def test_invite_registration_establishes_a_session(session_api):
    app, _ = session_api
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        csrf = await _csrf(client)
        response = await client.post(
            "/api/v1/auth/register",
            headers={"x-csrf-token": csrf},
            json={
                "invite_token": "i" * 40,
                "username": "Faisal.2.Khan@oulu.fi",
                "display_name": "Alice",
                "password": "valid-password",
            },
        )
        me = await client.get("/api/v1/auth/me")

    assert response.status_code == 200
    assert TOKEN not in response.text
    assert response.json()["username"] == "faisal.2.khan@oulu.fi"
    assert me.status_code == 200
    assert me.json()["user_id"] == response.json()["user_id"]


@pytest.mark.asyncio
async def test_current_user_and_logout_follow_session_lifecycle(session_api):
    app, authenticator = session_api
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        csrf = await _csrf(client)
        await client.post(
            "/api/v1/auth/login",
            headers={"x-csrf-token": csrf},
            json={"username": "alice", "password": "valid-password"},
        )
        me = await client.get("/api/v1/auth/me")
        csrf = await _csrf(client)
        logout = await client.post(
            "/api/v1/auth/logout",
            headers={"x-csrf-token": csrf},
        )
        after = await client.get("/api/v1/auth/me")

    assert me.status_code == 200
    assert "department" not in me.json()
    assert logout.status_code == 204
    assert authenticator.revoked == [TOKEN]
    assert after.status_code == 401
