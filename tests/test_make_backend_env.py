"""deploy/make_backend_env.py: server keys and required durable auditing."""

from __future__ import annotations

import base64
import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "deploy" / "make_backend_env.py"
_SERVER_KEYS = (
    "INTEGRITY_HMAC_KEY",
    "AUDIT_HMAC_KEY",
    "AUDIT_ARTIFACT_ENCRYPTION_KEY",
    "AUDIT_ANCHOR_HMAC_KEY",
)


def _load(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("make_backend_env", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = tmp_path
    (tmp_path / "deploy").mkdir(exist_ok=True)
    (tmp_path / ".env").write_text(
        "DATABASE_URL=postgresql+asyncpg://u:p@localhost:5432/cora_db\n"
        "AUDIT_HMAC_KEY=laptop-audit-key-laptop-audit-key-1234\n"
        "AUDIT_HMAC_KEY_ID=audit-production-v1\n"
        "POLICY_HMAC_KEY=policy-key-must-be-kept-policy-key-1234\n",
        encoding="utf-8",
    )
    return module


def _run(module, monkeypatch, *args) -> dict[str, str]:
    monkeypatch.setattr(sys, "argv", ["make_backend_env.py", *args])
    assert module.main() == 0
    values = {}
    for line in (module.ROOT / "deploy" / "backend.env").read_text().splitlines():
        key, value = line.split("=", 1)
        assert key not in values, f"{key} written twice"
        values[key] = value
    return values


def test_server_gets_its_own_keys_and_required_auditing(tmp_path, monkeypatch):
    values = _run(_load(tmp_path), monkeypatch)

    assert values["AUDIT_PERSISTENCE_REQUIRED"] == "true"
    assert values["AUDIT_ANCHOR_DIRECTORY"].startswith("/srv/cora/audit/")
    assert values["AUDIT_ANCHOR_DIRECTORY"] != values["AUDIT_ARCHIVE_DIRECTORY"]
    keys = [values[name] for name in _SERVER_KEYS]
    assert len(set(keys)) == 4  # all distinct
    assert values["AUDIT_HMAC_KEY"] != "laptop-audit-key-laptop-audit-key-1234"
    assert values["AUDIT_HMAC_KEY_ID"].startswith("staging-")
    assert len(base64.urlsafe_b64decode(values["AUDIT_ARTIFACT_ENCRYPTION_KEY"])) == 32
    # The signed policy in cora_db depends on the policy key: never replaced.
    assert values["POLICY_HMAC_KEY"] == "policy-key-must-be-kept-policy-key-1234"


def test_rerun_keeps_server_keys_and_rotation_is_explicit(tmp_path, monkeypatch):
    module = _load(tmp_path)
    first = _run(module, monkeypatch)
    second = _run(module, monkeypatch)
    rotated = _run(module, monkeypatch, "--rotate-server-keys")

    for name in _SERVER_KEYS:
        assert second[name] == first[name]  # re-running never orphans the audit trail
        assert rotated[name] != first[name]


@pytest.mark.parametrize("key", _SERVER_KEYS)
def test_generated_keys_pass_the_application_validators(tmp_path, monkeypatch, key):
    from app.core.config import Settings

    values = _run(_load(tmp_path), monkeypatch)
    field = Settings.model_fields[key]
    validated = Settings.__pydantic_validator__.validate_assignment(
        Settings.model_construct(), key, values[key]
    )
    assert getattr(validated, key).get_secret_value() == values[key]
    assert field is not None


def test_model_catalogue_json_survives_compose_quoting(tmp_path, monkeypatch):
    module = _load(tmp_path)
    (tmp_path / ".env").write_text(
        'LLM_MODEL_CATALOG=\'[{"id": "m1", "label": "Qwen", "api_key": "cm_api_x"}]\'\n',
        encoding="utf-8",
    )
    values = _run(module, monkeypatch)
    # Single-quoted so Compose keeps the JSON (and its double quotes) verbatim.
    assert values["LLM_MODEL_CATALOG"] == "'" + '[{"id": "m1", "label": "Qwen", "api_key": "cm_api_x"}]' + "'"
