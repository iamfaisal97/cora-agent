"""Create deploy/backend.env for the VM from your local .env.

Points database URLs at the compose service ``db`` instead of localhost,
sets staging values, turns on required durable auditing, and gives the server
its own audit and integrity keys. Run on YOUR MACHINE:
    python3 deploy/make_backend_env.py
The result contains secrets: copy it to the VM, never commit it, and keep a
backup - without these keys the server's audit records cannot be verified.

The server keys are generated once and kept on later runs, so re-running this
script never orphans the server's audit trail. Pass --rotate-server-keys only
when you also start the server's audit database afresh.
"""

from __future__ import annotations

import base64
import re
import secrets
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OVERRIDES = {
    "ENVIRONMENT": "staging",
    "GUEST_ACCESS_ENABLED": "true",
    # Browsers reach the backend only through the HTTPS Vercel proxy.
    "SESSION_COOKIE_SECURE": "true",
    # Every answer leaves a durable, tamper-evident audit trail; an answer
    # that cannot be recorded is not given. The folders live on a Docker
    # volume (deploy/docker-compose.yml) so anchors survive rebuilds.
    "AUDIT_LOG_ENABLED": "true",
    "AUDIT_PERSISTENCE_REQUIRED": "true",
    "AUDIT_ANCHOR_DIRECTORY": "/srv/cora/audit/anchors",
    "AUDIT_ARCHIVE_DIRECTORY": "/srv/cora/audit/archive",
    # No reviewer works the human-review queue in the guest demo.
    "CRITIC_ESCALATE_TO_HUMAN_REVIEW": "false",
    # Full content in traces (questions, evidence, answers) so the demo can be
    # inspected in Langfuse. Visitors' questions and PDF excerpts reach
    # Langfuse; set "redacted" to keep server traces content-free.
    "LANGFUSE_CONTENT_CAPTURE": "full",
}

# Keys the server must not share with any development machine. The built-in
# defaults are public in the source code, so they protect nothing. Policy keys
# are deliberately absent: the signed policy in cora_db was made with them.
_SERVER_KEY_IDS = {
    "INTEGRITY_HMAC_KEY": "INTEGRITY_HMAC_KEY_ID",  # seals Critic approvals
    "AUDIT_HMAC_KEY": "AUDIT_HMAC_KEY_ID",  # chains audit events
    "AUDIT_ARTIFACT_ENCRYPTION_KEY": "AUDIT_ARTIFACT_KEY_ID",  # encrypts audit evidence
    "AUDIT_ANCHOR_HMAC_KEY": "AUDIT_ANCHOR_KEY_ID",  # signs external anchors
}
_SERVER_KEY_PREFIX = "staging-"


def _new_server_keys() -> dict[str, str]:
    stamp = date.today().strftime("%Y-%m")
    keys: dict[str, str] = {}
    for key, key_id in _SERVER_KEY_IDS.items():
        keys[key] = (
            base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()
            if key == "AUDIT_ARTIFACT_ENCRYPTION_KEY"
            else secrets.token_hex(32)
        )
        name = key_id.removesuffix("_KEY_ID").removesuffix("_HMAC").lower().replace("_", "-")
        keys[key_id] = f"{_SERVER_KEY_PREFIX}{name}-{stamp}"
    return keys


def _existing_server_keys(target: Path) -> dict[str, str] | None:
    """The server keys already in backend.env, if it holds a complete set."""
    if not target.is_file():
        return None
    values: dict[str, str] = {}
    for raw in target.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", raw)
        if match:
            key, value = match.groups()
            values[key] = value[1:-1] if value[:1] == value[-1:] == "'" else value
    wanted = [*_SERVER_KEY_IDS, *_SERVER_KEY_IDS.values()]
    if all(values.get(name) for name in wanted) and all(
        values[key_id].startswith(_SERVER_KEY_PREFIX) for key_id in _SERVER_KEY_IDS.values()
    ):
        return {name: values[name] for name in wanted}
    return None


def _compose_value(key: str, value: str) -> str:
    """Return ``value`` written so Docker Compose passes it through verbatim.

    Compose interpolates ``$NAME`` in unquoted and double-quoted env_file
    values and treats `` #`` as a comment, so a password such as ``ab$cd``
    reached the container as ``ab``. Single-quoted values are taken literally.
    """
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    else:
        # Unquoted: " # ..." is an inline comment (dotenv semantics), as in
        # "LLM_MODEL=abc # gpt-oss-120b"; quoting it would keep the comment.
        value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
    if not re.search(r"[$#\s'\"\\]", value):
        return value
    if "'" in value:
        raise SystemExit(
            f"{key} contains both a single quote and characters Docker Compose "
            "would rewrite; change that value in .env and run this again."
        )
    return f"'{value}'"


def main() -> int:
    source = ROOT / ".env"
    if not source.is_file():
        print("No .env found in the repository root.", file=sys.stderr)
        return 1
    target = ROOT / "deploy" / "backend.env"
    kept = None if "--rotate-server-keys" in sys.argv else _existing_server_keys(target)
    server_keys = kept or _new_server_keys()
    lines: list[str] = []
    seen: set[str] = set()
    for raw in source.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", raw)
        if not match:
            # Comments are dropped: local .env comments can hold old
            # connection strings with credentials that must not travel.
            continue
        key, value = match.groups()
        if key in seen:  # .env may repeat a key; keep the last occurrence only
            lines = [line for line in lines if not line.startswith(f"{key}=")]
        seen.add(key)
        if key in server_keys:
            continue  # written below from the server key set
        if key in OVERRIDES:
            value = OVERRIDES[key]
        elif key.endswith("_URL") and "postgresql" in value:
            value = re.sub(r"@(localhost|127\.0\.0\.1)(:\d+)?/", "@db:5432/", value)
        lines.append(f"{key}={_compose_value(key, value)}")
    for key, value in OVERRIDES.items():
        if key not in seen:
            lines.append(f"{key}={value}")
    lines.extend(f"{key}={_compose_value(key, value)}" for key, value in server_keys.items())
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    target.chmod(0o600)
    print(f"Wrote {target.relative_to(ROOT)} (secrets inside; keep it off git).")
    print(
        "Server audit/integrity keys: "
        + ("kept from the existing file." if kept else "NEW keys generated.")
        + " Back up deploy/backend.env; the server's audit records need these keys."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
