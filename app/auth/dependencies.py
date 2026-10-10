"""FastAPI dependencies for trusted session or OIDC principal construction."""

from __future__ import annotations

from functools import lru_cache
import hmac
import logging

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.oidc import (
    IdentityProviderUnavailable,
    OidcTokenVerifier,
    OidcVerifierConfig,
    TokenVerificationError,
)
from app.core.config import settings
from app.graph.state import UserContext
from app.application.models import ApplicationUser
from app.auth.guest import get_guest_user
from app.auth.session import (
    CsrfProtector,
    SessionAuthenticationError,
    SessionAuthenticator,
    application_user_context,
)


_bearer = HTTPBearer(auto_error=False)
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _cached_oidc_verifier() -> OidcTokenVerifier:
    return OidcTokenVerifier(OidcVerifierConfig.from_settings(settings))


async def get_oidc_verifier() -> OidcTokenVerifier | None:
    """Return the process-level verifier so bounded JWKS caching is effective."""
    if not settings.OIDC_ENABLED:
        return None
    return _cached_oidc_verifier()


@lru_cache(maxsize=1)
def _cached_session_authenticator() -> SessionAuthenticator:
    return SessionAuthenticator()


@lru_cache(maxsize=1)
def _cached_csrf_protector() -> CsrfProtector:
    return CsrfProtector()


async def get_session_authenticator() -> SessionAuthenticator:
    """Resolve in the event loop; FastAPI must not executor-wrap this dependency."""
    return _cached_session_authenticator()


async def get_csrf_protector() -> CsrfProtector:
    return _cached_csrf_protector()


def require_csrf(request: Request, protector: CsrfProtector) -> None:
    cookie_token = request.cookies.get(settings.SESSION_CSRF_COOKIE_NAME)
    header_token = request.headers.get(settings.SESSION_CSRF_HEADER_NAME)
    if (
        not cookie_token
        or not header_token
        or not hmac.compare_digest(cookie_token, header_token)
        or not protector.verify(header_token)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF validation failed.",
        )


async def _guest_user(request: Request) -> ApplicationUser:
    """Resolve the shared guest account when sign-in is switched off."""
    try:
        user = await get_guest_user()
    except Exception as exc:
        logger.exception("Guest account lookup failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Guest access is temporarily unavailable.",
        ) from exc
    request.state.application_user = user
    return user


async def _session_user(
    request: Request,
    authenticator: SessionAuthenticator,
    protector: CsrfProtector,
) -> ApplicationUser:
    if not settings.SESSION_AUTH_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    if request.method.upper() not in {"GET", "HEAD", "OPTIONS"}:
        require_csrf(request, protector)
    try:
        user = await authenticator.authenticate(token)
    except SessionAuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed.",
        ) from exc
    except Exception as exc:
        logger.exception("Application session lookup failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is temporarily unavailable.",
        ) from exc
    request.state.application_user = user
    return user


async def get_authenticated_application_user(
    request: Request,
    authenticator: SessionAuthenticator = Depends(get_session_authenticator),
    protector: CsrfProtector = Depends(get_csrf_protector),
) -> ApplicationUser:
    """Require the application session path, including CSRF on unsafe methods."""
    if settings.GUEST_ACCESS_ENABLED:
        return await _guest_user(request)
    return await _session_user(request, authenticator, protector)


async def get_authenticated_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    verifier: OidcTokenVerifier | None = Depends(get_oidc_verifier),
    authenticator: SessionAuthenticator = Depends(get_session_authenticator),
    protector: CsrfProtector = Depends(get_csrf_protector),
) -> UserContext:
    """Authenticate by exactly one trusted path and never mint effective scope."""
    if settings.GUEST_ACCESS_ENABLED:
        return application_user_context(await _guest_user(request))
    session_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    bearer_token = (
        credentials.credentials
        if credentials is not None and credentials.scheme.lower() == "bearer"
        else None
    )
    if session_token and bearer_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Multiple authentication methods are not accepted.",
        )
    if session_token:
        user = await _session_user(request, authenticator, protector)
        return application_user_context(user)
    if bearer_token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not settings.OIDC_ENABLED or verifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Institutional authentication is not configured.",
        )
    try:
        principal = await verifier.verify(bearer_token)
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
