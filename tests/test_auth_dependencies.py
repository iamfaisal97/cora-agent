import httpx
import pytest
from fastapi import Depends, FastAPI
from datetime import UTC, datetime
from uuid import uuid4

from app.application.models import ApplicationUser
from app.auth.dependencies import (
    get_authenticated_user,
    get_oidc_verifier,
    get_session_authenticator,
)
from app.auth.models import AuthenticatedPrincipal
from app.auth.oidc import IdentityProviderUnavailable, TokenVerificationError
from app.auth.session import SessionAuthenticationError
from app.core.config import settings
from app.graph.state import UserContext


class _Verifier:
    def __init__(self, *, succeeds: bool = True, unavailable: bool = False) -> None:
        self.succeeds = succeeds
        self.unavailable = unavailable

    async def verify(self, token: str) -> AuthenticatedPrincipal:
        if self.unavailable:
            raise IdentityProviderUnavailable("internal identity provider detail")
        if not self.succeeds:
            raise TokenVerificationError("sensitive internal reason")
        return AuthenticatedPrincipal(
            subject="user-123",
            issuer="https://identity.example/realms/cora",
            tenant_id="institution-tenant",
            roles=("procurement",),
            department="Procurement",
            authentication_methods=("mfa",),
        )


class _SessionAuthenticator:
    def __init__(self):
        now = datetime(2026, 1, 1, tzinfo=UTC)
        self.user = ApplicationUser(
            user_id=uuid4(),
            username_normalized="alice",
            display_name="Alice",
            password_hash="$argon2id$" + "x" * 40,
            governance_roles=("legal",),
            application_roles=("chat_user",),
            department="Legal",
            tenant_id="institution-tenant",
            created_at=now,
            updated_at=now,
        )

    async def authenticate(self, token):
        if token != "valid-session":
            raise SessionAuthenticationError("invalid")
        return self.user


def _app(
    verifier: _Verifier | None,
    authenticator: _SessionAuthenticator | None = None,
) -> FastAPI:
    app = FastAPI()
    if verifier is not None:
        async def verifier_override():
            return verifier

        app.dependency_overrides[get_oidc_verifier] = verifier_override
    if authenticator is not None:
        async def authenticator_override():
            return authenticator

        app.dependency_overrides[get_session_authenticator] = authenticator_override

    @app.get("/protected")
    async def protected(
        user: UserContext = Depends(get_authenticated_user),
    ) -> dict[str, object]:
        return user.model_dump(mode="json")

    return app


@pytest.mark.asyncio
async def test_dependency_rejects_requests_when_oidc_is_disabled(monkeypatch):
    monkeypatch.setattr(settings, "OIDC_ENABLED", False)
    transport = httpx.ASGITransport(app=_app(None))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/protected", headers={"authorization": "Bearer token"}
        )

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_dependency_rejects_missing_and_invalid_tokens(monkeypatch):
    monkeypatch.setattr(settings, "OIDC_ENABLED", True)
    app = _app(_Verifier(succeeds=False))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        missing = await client.get("/protected")
        invalid = await client.get(
            "/protected", headers={"authorization": "Bearer invalid"}
        )

    assert missing.status_code == 401
    assert invalid.status_code == 401
    assert invalid.json() == {"detail": "Authentication failed."}
    assert "sensitive internal reason" not in invalid.text


@pytest.mark.asyncio
async def test_dependency_never_mints_effective_scope(monkeypatch):
    monkeypatch.setattr(settings, "OIDC_ENABLED", True)
    transport = httpx.ASGITransport(app=_app(_Verifier()))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/protected", headers={"authorization": "Bearer valid"}
        )

    assert response.status_code == 200
    assert response.json()["is_authorized"] is True
    assert response.json()["tenant_id"] == "institution-tenant"
    assert response.json()["access_scope"] is None


@pytest.mark.asyncio
async def test_dependency_reports_identity_provider_outage_generically(monkeypatch):
    monkeypatch.setattr(settings, "OIDC_ENABLED", True)
    transport = httpx.ASGITransport(app=_app(_Verifier(unavailable=True)))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/protected", headers={"authorization": "Bearer valid"}
        )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Institutional authentication is temporarily unavailable."
    }
    assert "internal identity provider detail" not in response.text


@pytest.mark.asyncio
async def test_session_identity_maps_database_roles_without_effective_scope(monkeypatch):
    monkeypatch.setattr(settings, "SESSION_AUTH_ENABLED", True)
    transport = httpx.ASGITransport(app=_app(None, _SessionAuthenticator()))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        client.cookies.set(settings.SESSION_COOKIE_NAME, "valid-session")
        response = await client.get("/protected")

    assert response.status_code == 200
    assert response.json()["roles"] == ["legal"]
    assert response.json()["department"] == "Legal"
    assert response.json()["access_scope"] is None


@pytest.mark.asyncio
async def test_multiple_authentication_methods_are_rejected(monkeypatch):
    monkeypatch.setattr(settings, "SESSION_AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "OIDC_ENABLED", True)
    transport = httpx.ASGITransport(
        app=_app(_Verifier(), _SessionAuthenticator())
    )
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        client.cookies.set(settings.SESSION_COOKIE_NAME, "valid-session")
        response = await client.get(
            "/protected",
            headers={"authorization": "Bearer valid"},
        )

    assert response.status_code == 400
