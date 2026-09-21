import httpx
import pytest
from fastapi import Depends, FastAPI

from app.auth.dependencies import get_authenticated_user, get_oidc_verifier
from app.auth.models import AuthenticatedPrincipal
from app.auth.oidc import IdentityProviderUnavailable, TokenVerificationError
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


def _app(verifier: _Verifier | None) -> FastAPI:
    app = FastAPI()
    if verifier is not None:
        async def verifier_override():
            return verifier

        app.dependency_overrides[get_oidc_verifier] = verifier_override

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
