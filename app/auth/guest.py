"""Shared guest account used when sign-in is switched off.

With ``GUEST_ACCESS_ENABLED`` every request runs as one server-defined
account. It is a real ``cora_app.users`` row, created on first use, because
uploads and workflow runs reference a user by foreign key. The row can never
be signed into: its password hash is a fixed sentinel that Argon2 verification
rejects, and login also refuses the guest username outright.

Everything downstream is unchanged. Governance still resolves the guest's
scope from its role, the Critic still reviews every answer, and audit records
still carry the guest identity.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from app.application.models import ApplicationUser, utc_now
from app.application.repository import IdentityRepository
from app.auth.session import application_user_context
from app.core.config import settings
from app.graph.state import UserContext

logger = logging.getLogger(__name__)

GUEST_USERNAME = "guest@cora.local"
# Stable across restarts and hosts: the same guest row is reused, so its
# uploads and run history stay attached to one account.
GUEST_USER_ID = uuid.uuid5(uuid.NAMESPACE_DNS, "guest.cora.local")
# Not an Argon2 hash, so PasswordService.verify can never accept it.
_UNUSABLE_PASSWORD_HASH = "!guest-account-has-no-password-" + "0" * 32

_cached_user: ApplicationUser | None = None
_lock = asyncio.Lock()


def _guest_record() -> ApplicationUser:
    now = utc_now()
    return ApplicationUser(
        user_id=GUEST_USER_ID,
        username_normalized=GUEST_USERNAME,
        display_name=settings.GUEST_DISPLAY_NAME,
        password_hash=_UNUSABLE_PASSWORD_HASH,
        governance_roles=(settings.GUEST_GOVERNANCE_ROLE,),
        application_roles=("chat_user",),
        department=settings.GUEST_DEPARTMENT,
        tenant_id=settings.GUEST_TENANT_ID,
        is_active=True,
        created_at=now,
        updated_at=now,
    )


async def get_guest_user(repository: IdentityRepository | None = None) -> ApplicationUser:
    """Return the shared guest account, creating its database row once."""
    global _cached_user
    if _cached_user is not None:
        return _cached_user
    async with _lock:
        if _cached_user is not None:
            return _cached_user
        repo = repository or IdentityRepository()
        user = await repo.get_user_by_id(GUEST_USER_ID)
        if user is None:
            user = await repo.create_user(_guest_record())
            logger.info("Created shared guest account %s", GUEST_USER_ID)
        _cached_user = user
        return user


def guest_user_context(user: ApplicationUser) -> UserContext:
    return application_user_context(user)


def reset_guest_cache() -> None:
    """Test hook."""
    global _cached_user
    _cached_user = None
