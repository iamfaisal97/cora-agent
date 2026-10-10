"""Create one invite in the isolated application store and print it once."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import secrets
from datetime import timedelta
from uuid import uuid4

from app.application.database import application_database_pool
from app.application.models import InviteRecord, utc_now
from app.application.repository import IdentityRepository
from app.auth.session import secret_digest
from app.core.config import settings


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--display-name", required=True)
    parser.add_argument("--department", default="General",
                        help="Stored label only; CORA does not filter by department.")
    parser.add_argument("--tenant", required=True)
    parser.add_argument(
        "--governance-role",
        action="append",
        dest="governance_roles",
        required=True,
        help="Repeat for each Governance role (for example: --governance-role legal)",
    )
    parser.add_argument("--expires-hours", type=int, default=24)
    parser.add_argument("--created-by", default="local-administrator")
    return parser.parse_args()


async def _create(args: argparse.Namespace) -> str:
    if not 1 <= args.expires_hours <= 168:
        raise ValueError("--expires-hours must be between 1 and 168")
    token = secrets.token_urlsafe(32)
    now = utc_now()
    creator_hmac = hmac.new(
        settings.SESSION_CSRF_HMAC_KEY.get_secret_value().encode("utf-8"),
        b"cora.invite-creator.v1\x00" + args.created_by.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    invite = InviteRecord(
        invite_id=uuid4(),
        token_hash=secret_digest(token),
        display_name=args.display_name,
        governance_roles=tuple(args.governance_roles),
        application_roles=("chat_user",),
        department=args.department,
        tenant_id=args.tenant,
        created_by_hmac=creator_hmac,
        created_at=now,
        expires_at=now + timedelta(hours=args.expires_hours),
    )
    await IdentityRepository().create_invite(invite)
    return token


async def _main() -> None:
    try:
        token = await _create(_arguments())
        print("Invite created. Copy this token now; it will not be shown again:")
        print(token)
    finally:
        await application_database_pool.close()


if __name__ == "__main__":
    asyncio.run(_main())
