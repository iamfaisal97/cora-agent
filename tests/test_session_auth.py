from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from argon2 import PasswordHasher

from app.application.models import ApplicationUser, InviteRecord
from app.auth.session import (
    CsrfProtector,
    InviteRedemptionError,
    PasswordService,
    SessionAuthenticationError,
    SessionAuthenticator,
    application_user_context,
    secret_digest,
)


NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _user(*, active=True, application_roles=("chat_user",)) -> ApplicationUser:
    return ApplicationUser(
        user_id=uuid4(),
        username_normalized="alice",
        display_name="Alice",
        password_hash="$argon2id$" + "x" * 40,
        governance_roles=("legal",),
        application_roles=application_roles,
        department="Legal",
        tenant_id="institution",
        is_active=active,
        created_at=NOW,
        updated_at=NOW,
    )


def _passwords() -> PasswordService:
    return PasswordService(
        PasswordHasher(
            time_cost=1,
            memory_cost=1_024,
            parallelism=1,
            hash_len=16,
            salt_len=8,
        )
    )


@pytest.mark.asyncio
async def test_passwords_use_argon2id_and_verify_without_storing_plaintext():
    passwords = _passwords()
    encoded = await passwords.hash("correct horse battery staple")

    assert encoded.startswith("$argon2id$")
    assert "correct horse" not in encoded
    assert await passwords.verify("correct horse battery staple", encoded) is True
    assert await passwords.verify("wrong password", encoded) is False
    assert await passwords.verify("wrong password", None) is False


def test_csrf_tokens_are_signed_expiring_and_tamper_evident():
    protector = CsrfProtector()
    token = protector.issue(now=1_000)

    assert protector.verify(token, now=1_001) is True
    assert protector.verify(token + "x", now=1_001) is False
    assert protector.verify(token, now=5_000) is False


def test_application_user_maps_only_server_stored_governance_attributes():
    user = _user()
    context = application_user_context(user)

    assert context.user_id == str(user.user_id)
    assert context.roles == ["legal"]
    assert context.department == "Legal"
    assert context.tenant_id == "institution"
    assert context.access_scope is None


class _LoginRepository:
    def __init__(self, user: ApplicationUser | None, password_hash: str | None):
        self.user = (
            user.model_copy(update={"password_hash": password_hash})
            if user is not None and password_hash is not None
            else user
        )
        self.sessions = []

    async def get_user_by_username(self, username):
        assert username == "alice"
        return self.user

    async def create_session(self, session):
        self.sessions.append(session)
        return session


@pytest.mark.asyncio
async def test_login_stores_only_a_digest_of_the_opaque_session_token():
    passwords = _passwords()
    password_hash = await passwords.hash("correct horse battery staple")
    repository = _LoginRepository(_user(), password_hash)
    authenticator = SessionAuthenticator(repository=repository, passwords=passwords)

    issued = await authenticator.login(" Alice ", "correct horse battery staple")

    assert repository.sessions == [issued.record]
    assert issued.record.token_hash == secret_digest(issued.token)
    assert issued.token not in issued.record.model_dump_json()


@pytest.mark.asyncio
async def test_invalid_login_uses_one_generic_failure():
    authenticator = SessionAuthenticator(
        repository=_LoginRepository(None, None),
        passwords=_passwords(),
    )

    with pytest.raises(SessionAuthenticationError, match="Authentication failed"):
        await authenticator.login("alice", "not the password")


class _InviteRepository:
    def __init__(self, invite: InviteRecord | None):
        self.invite = invite
        self.registered = None
        self.sessions = []

    async def get_active_invite(self, token_hash, *, at):
        return self.invite

    async def register_from_invite(self, *, user, invite_token_hash, redeemed_at):
        self.registered = user
        return user, self.invite

    async def create_session(self, session):
        self.sessions.append(session)
        return session


@pytest.mark.asyncio
async def test_invite_authorization_attributes_override_registration_input():
    token = "invitation-token-with-more-than-32-characters"
    invite = InviteRecord(
        invite_id=uuid4(),
        token_hash=secret_digest(token),
        display_name="Invited Alice",
        governance_roles=("procurement",),
        application_roles=("chat_user",),
        department="Procurement",
        tenant_id="institution",
        created_by_hmac="a" * 64,
        created_at=NOW,
        expires_at=NOW + timedelta(days=1),
    )
    repository = _InviteRepository(invite)
    authenticator = SessionAuthenticator(repository=repository, passwords=_passwords())

    issued = await authenticator.register_from_invite(
        invite_token=token,
        username="Alice",
        display_name="Browser Supplied Name",
        password="correct horse battery staple",
    )

    assert issued.user.display_name == "Invited Alice"
    assert issued.user.governance_roles == ("procurement",)
    assert issued.user.department == "Procurement"
    assert issued.user.tenant_id == "institution"


@pytest.mark.asyncio
async def test_registration_rejects_unknown_invitation():
    authenticator = SessionAuthenticator(
        repository=_InviteRepository(None),
        passwords=_passwords(),
    )
    with pytest.raises(InviteRedemptionError):
        await authenticator.register_from_invite(
            invite_token="unknown-invitation-token-with-32-characters",
            username="alice",
            display_name="Alice",
            password="correct horse battery staple",
        )
