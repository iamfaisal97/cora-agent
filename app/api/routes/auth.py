"""Small invite-based application session API."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.application.models import ApplicationUser
from app.application.repository import ApplicationRepositoryError
from app.auth.dependencies import (
    get_authenticated_application_user,
    get_csrf_protector,
    get_session_authenticator,
    require_csrf,
)
from app.auth.session import (
    CsrfProtector,
    InviteRedemptionError,
    SessionAuthenticationError,
    SessionAuthenticator,
)
from app.core.config import settings


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    username: str = Field(
        min_length=3,
        max_length=254,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._%+@-]{1,252}[A-Za-z0-9]$",
    )
    password: str = Field(min_length=1, max_length=1_024)

    @field_validator("username")
    @classmethod
    def _validate_username_separator(cls, value: str) -> str:
        if value.count("@") > 1:
            raise ValueError("username may contain at most one @ separator")
        return value


class InviteRegistrationRequest(LoginRequest):
    invite_token: str = Field(min_length=32, max_length=512)
    display_name: str | None = Field(default=None, min_length=1, max_length=200)


class SessionUserResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: str
    username: str
    display_name: str


class CsrfResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    csrf_token: str


def _public_user(user: ApplicationUser) -> SessionUserResponse:
    return SessionUserResponse(
        user_id=str(user.user_id),
        username=user.username_normalized,
        display_name=user.display_name,
    )


def _set_csrf_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=settings.SESSION_CSRF_COOKIE_NAME,
        value=token,
        max_age=settings.SESSION_CSRF_TTL_SECONDS,
        secure=settings.SESSION_COOKIE_SECURE,
        httponly=False,
        samesite=settings.SESSION_COOKIE_SAMESITE,
        path="/",
    )


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=token,
        max_age=settings.SESSION_TTL_HOURS * 3_600,
        secure=settings.SESSION_COOKIE_SECURE,
        httponly=True,
        samesite=settings.SESSION_COOKIE_SAMESITE,
        path="/",
    )


def _clear_auth_cookies(response: Response) -> None:
    for name, httponly in (
        (settings.SESSION_COOKIE_NAME, True),
        (settings.SESSION_CSRF_COOKIE_NAME, False),
    ):
        response.delete_cookie(
            key=name,
            path="/",
            secure=settings.SESSION_COOKIE_SECURE,
            httponly=httponly,
            samesite=settings.SESSION_COOKIE_SAMESITE,
        )


@router.get("/csrf", response_model=CsrfResponse)
async def csrf_token(
    response: Response,
    protector: CsrfProtector = Depends(get_csrf_protector),
) -> CsrfResponse:
    if not settings.SESSION_AUTH_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session authentication is not configured.",
        )
    token = protector.issue()
    _set_csrf_cookie(response, token)
    response.headers["Cache-Control"] = "no-store"
    return CsrfResponse(csrf_token=token)


@router.post("/login", response_model=SessionUserResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    authenticator: SessionAuthenticator = Depends(get_session_authenticator),
    protector: CsrfProtector = Depends(get_csrf_protector),
) -> SessionUserResponse:
    if not settings.SESSION_AUTH_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session authentication is not configured.",
        )
    require_csrf(request, protector)
    try:
        issued = await authenticator.login(payload.username, payload.password)
    except SessionAuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed.",
        ) from exc
    except Exception as exc:
        logger.exception("Session login failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is temporarily unavailable.",
        ) from exc
    _set_session_cookie(response, issued.token)
    _set_csrf_cookie(response, protector.issue())
    response.headers["Cache-Control"] = "no-store"
    return _public_user(issued.user)


@router.post("/register", response_model=SessionUserResponse)
async def register(
    payload: InviteRegistrationRequest,
    request: Request,
    response: Response,
    authenticator: SessionAuthenticator = Depends(get_session_authenticator),
    protector: CsrfProtector = Depends(get_csrf_protector),
) -> SessionUserResponse:
    if not settings.SESSION_AUTH_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session authentication is not configured.",
        )
    require_csrf(request, protector)
    try:
        issued = await authenticator.register_from_invite(
            invite_token=payload.invite_token,
            username=payload.username,
            display_name=payload.display_name,
            password=payload.password,
        )
    except (InviteRedemptionError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Registration could not be completed.",
        ) from exc
    except Exception as exc:
        logger.exception("Invite registration failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Registration is temporarily unavailable.",
        ) from exc
    _set_session_cookie(response, issued.token)
    _set_csrf_cookie(response, protector.issue())
    response.headers["Cache-Control"] = "no-store"
    return _public_user(issued.user)


@router.get("/me", response_model=SessionUserResponse)
async def current_user(
    response: Response,
    user: ApplicationUser = Depends(get_authenticated_application_user),
) -> SessionUserResponse:
    response.headers["Cache-Control"] = "no-store"
    return _public_user(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    request: Request,
    response: Response,
    _: ApplicationUser = Depends(get_authenticated_application_user),
    authenticator: SessionAuthenticator = Depends(get_session_authenticator),
) -> Response:
    token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if token:
        try:
            await authenticator.logout(token)
        except ApplicationRepositoryError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Logout is temporarily unavailable.",
            ) from exc
    _clear_auth_cookies(response)
    response.status_code = status.HTTP_204_NO_CONTENT
    response.headers["Cache-Control"] = "no-store"
    return response
