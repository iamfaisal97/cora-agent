"""Opaque application sessions, Argon2id passwords, and signed CSRF tokens."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from datetime import timedelta
from uuid import uuid4

import asyncpg
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.application.models import ApplicationUser, SessionRecord, utc_now
from app.application.repository import ApplicationRepositoryError, IdentityRepository
from app.core.config import settings
from app.graph.state import UserContext


class SessionAuthenticationError(RuntimeError):
    """Raised for all invalid credentials without exposing which check failed."""


class InviteRedemptionError(RuntimeError):
    """Raised when registration cannot safely redeem an invitation."""


def secret_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_username(value: str) -> str:
    return value.strip().lower()


class PasswordService:
    """Memory-hard password hashing with bounded application inputs."""

    def __init__(self, hasher: PasswordHasher | None = None) -> None:
        self._hasher = hasher or PasswordHasher(
            time_cost=3,
            memory_cost=65_536,
            parallelism=4,
            hash_len=32,
            salt_len=16,
        )
        self._dummy_hash = self._hasher.hash("cora-invalid-credential-sentinel")

    def validate_plaintext(self, password: str) -> None:
        encoded_length = len(password.encode("utf-8"))
        if not (
            settings.SESSION_PASSWORD_MIN_LENGTH
            <= encoded_length
            <= settings.SESSION_PASSWORD_MAX_LENGTH
        ):
            raise ValueError("Password length is outside the configured bounds")

    async def hash(self, password: str) -> str:
        self.validate_plaintext(password)
        # This infrequent, bounded control-plane operation stays in-process.
        # Some libargon2 builds deadlock when nested inside a Python worker.
        return self._hasher.hash(password)

    async def verify(self, password: str, encoded_hash: str | None) -> bool:
        if len(password.encode("utf-8")) > settings.SESSION_PASSWORD_MAX_LENGTH:
            return False
        target = encoded_hash or self._dummy_hash
        try:
            verified = self._hasher.verify(target, password)
            return bool(verified) and encoded_hash is not None
        except (InvalidHashError, VerificationError, VerifyMismatchError):
            return False


class CsrfProtector:
    _VERSION = "v1"

    def issue(self, *, now: int | None = None) -> str:
        issued_at = int(time.time()) if now is None else now
        nonce = secrets.token_urlsafe(24)
        unsigned = f"{self._VERSION}.{issued_at}.{nonce}"
        mac = self._mac(unsigned)
        return f"{unsigned}.{mac}"

    def verify(self, token: str, *, now: int | None = None) -> bool:
        try:
            version, issued_raw, nonce, supplied_mac = token.split(".", 3)
            issued_at = int(issued_raw)
        except (TypeError, ValueError):
            return False
        if version != self._VERSION or not nonce or len(nonce) > 128:
            return False
        current = int(time.time()) if now is None else now
        if issued_at > current + 30:
            return False
        if current - issued_at > settings.SESSION_CSRF_TTL_SECONDS:
            return False
        unsigned = f"{version}.{issued_at}.{nonce}"
        return hmac.compare_digest(supplied_mac, self._mac(unsigned))

    @staticmethod
    def _mac(unsigned: str) -> str:
        key = settings.SESSION_CSRF_HMAC_KEY.get_secret_value().encode("utf-8")
        return hmac.new(
            key,
            b"cora.session-csrf.v1\x00" + unsigned.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()


@dataclass(frozen=True)
class IssuedSession:
    token: str
    record: SessionRecord
    user: ApplicationUser


def application_user_context(user: ApplicationUser) -> UserContext:
    if not user.is_active or "chat_user" not in user.application_roles:
        raise SessionAuthenticationError("Application account is not authorized")
    return UserContext(
        user_id=str(user.user_id),
        tenant_id=user.tenant_id,
        roles=list(user.governance_roles),
        department=user.department,
        is_authorized=True,
        access_scope=None,
    )


class SessionAuthenticator:
    def __init__(
        self,
        repository: IdentityRepository | None = None,
        passwords: PasswordService | None = None,
    ) -> None:
        self.repository = repository or IdentityRepository()
        self.passwords = passwords or PasswordService()

    async def login(self, username: str, password: str) -> IssuedSession:
        normalized = normalize_username(username)
        # The shared guest account exists only for GUEST_ACCESS_ENABLED and can
        # never be signed into; refuse before any lookup so it behaves exactly
        # like an unknown username.
        from app.auth.guest import GUEST_USERNAME

        if normalized == GUEST_USERNAME:
            await self.passwords.verify(password, None)
            raise SessionAuthenticationError("Guest account cannot sign in")
        user = await self.repository.get_user_by_username(normalized)
        password_ok = await self.passwords.verify(
            password,
            user.password_hash if user is not None else None,
        )
        if (
            not password_ok
            or user is None
            or not user.is_active
            or "chat_user" not in user.application_roles
        ):
            raise SessionAuthenticationError("Authentication failed")
        return await self._issue(user)

    async def register_from_invite(
        self,
        *,
        invite_token: str,
        username: str,
        display_name: str | None,
        password: str,
    ) -> IssuedSession:
        now = utc_now()
        token_hash = secret_digest(invite_token)
        invite = await self.repository.get_active_invite(token_hash, at=now)
        if invite is None:
            raise InviteRedemptionError("Invite is invalid or unavailable")
        password_hash = await self.passwords.hash(password)
        resolved_display_name = invite.display_name or (display_name or "").strip()
        if not resolved_display_name:
            raise InviteRedemptionError("A display name is required")
        user = ApplicationUser(
            user_id=uuid4(),
            username_normalized=normalize_username(username),
            display_name=resolved_display_name,
            password_hash=password_hash,
            governance_roles=invite.governance_roles,
            application_roles=invite.application_roles,
            department=invite.department,
            tenant_id=invite.tenant_id,
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        try:
            persisted, _ = await self.repository.register_from_invite(
                user=user,
                invite_token_hash=token_hash,
                redeemed_at=now,
            )
        except (ApplicationRepositoryError, asyncpg.UniqueViolationError) as exc:
            raise InviteRedemptionError("Invite registration failed") from exc
        return await self._issue(persisted)

    async def authenticate(self, token: str) -> ApplicationUser:
        token_hash = secret_digest(token)
        now = utc_now()
        active = await self.repository.get_active_session(token_hash, at=now)
        if active is None:
            raise SessionAuthenticationError("Authentication failed")
        _, user = active
        if (
            not user.is_active
            or "chat_user" not in user.application_roles
            or not await self.repository.touch_session(token_hash, last_seen_at=now)
        ):
            raise SessionAuthenticationError("Authentication failed")
        return user

    async def logout(self, token: str) -> None:
        await self.repository.revoke_session(
            secret_digest(token),
            revoked_at=utc_now(),
        )

    async def _issue(self, user: ApplicationUser) -> IssuedSession:
        token = secrets.token_urlsafe(32)
        now = utc_now()
        record = SessionRecord(
            token_hash=secret_digest(token),
            user_id=user.user_id,
            issued_at=now,
            expires_at=now + timedelta(hours=settings.SESSION_TTL_HOURS),
            last_seen_at=now,
        )
        persisted = await self.repository.create_session(record)
        return IssuedSession(token=token, record=persisted, user=user)
