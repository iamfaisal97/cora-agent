"""FastAPI dependencies for trusted OIDC principal construction."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.oidc import (
    IdentityProviderUnavailable,
    OidcTokenVerifier,
    OidcVerifierConfig,
    TokenVerificationError,
)
from app.core.config import settings
from app.graph.state import UserContext


_bearer = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def _cached_oidc_verifier() -> OidcTokenVerifier:
    return OidcTokenVerifier(OidcVerifierConfig.from_settings(settings))


async def get_oidc_verifier() -> OidcTokenVerifier:
    """Return the process-level verifier so bounded JWKS caching is effective."""
    if not settings.OIDC_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Institutional authentication is not configured.",
        )
    return _cached_oidc_verifier()


async def get_authenticated_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    verifier: OidcTokenVerifier = Depends(get_oidc_verifier),
) -> UserContext:
    """Authenticate first and expose no caller-controlled effective scope."""
    if not settings.OIDC_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Institutional authentication is not configured.",
        )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        principal = await verifier.verify(credentials.credentials)
    except IdentityProviderUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Institutional authentication is temporarily unavailable.",
        ) from exc
    except TokenVerificationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    return principal.to_user_context()
