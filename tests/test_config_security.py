import pytest
from pydantic import ValidationError

from app.core.config import Settings


_PRODUCTION_BASE = {
    "ENVIRONMENT": "production",
    "OIDC_ENABLED": True,
    "OIDC_ISSUER_URL": "https://identity.example/realms/cora",
    "OIDC_AUDIENCE": "cora-api",
    "OIDC_REQUIRED_TENANT": "institution-tenant",
    "SESSION_AUTH_ENABLED": True,
    "SESSION_COOKIE_SECURE": True,
    "SESSION_CSRF_HMAC_KEY": "production-session-csrf-key-with-32-bytes-minimum",
    "PLANNER_HEURISTIC_MODE": False,
    "APP_DATABASE_URL": (
        "postgresql+asyncpg://cora_app_runtime:secret@localhost:5432/cora_app"
    ),
    "APP_DATABASE_MIGRATION_URL": (
        "postgresql+asyncpg://cora_app_migrator:secret@localhost:5432/cora_app"
    ),
    "APP_DATABASE_SSL_MODE": "require",
    "POLICY_REPOSITORY_REQUIRED": True,
    "POLICY_ALLOW_YAML_FALLBACK": False,
    "POLICY_DATABASE_READ_URL": (
        "postgresql+asyncpg://cora_policy_runtime:secret@localhost:5432/contractdb"
    ),
    "POLICY_DATABASE_WRITE_URL": (
        "postgresql+asyncpg://cora_policy_writer:secret@localhost:5432/contractdb"
    ),
    "POLICY_DATABASE_SSL_MODE": "require",
    "POLICY_HMAC_KEY": "production-policy-key-with-32-bytes-minimum",
    "POLICY_HMAC_KEY_ID": "production-policy-v1",
    "POLICY_ARTIFACT_ENCRYPTION_KEY": (
        "cG9saWN5LWFydGlmYWN0LWtleS1tYXRlcmlhbC12MSE="
    ),
    "POLICY_ARTIFACT_KEY_ID": "production-policy-artifact-v1",
    "INTEGRITY_HMAC_KEY_ID": "production-v1",
    "AUDIT_DATABASE_URL": (
        "postgresql+asyncpg://cora_audit_writer:secret@localhost:5432/cora_audit"
    ),
    "AUDIT_HMAC_KEY": "production-audit-key-with-32-bytes-minimum",
    "AUDIT_HMAC_KEY_ID": "production-audit-v1",
    "AUDIT_PERSISTENCE_REQUIRED": True,
    "AUDIT_DATABASE_SSL_MODE": "require",
    "AUDIT_ARTIFACT_ENCRYPTION_KEY": (
        "ZmVkY2JhOTg3NjU0MzIxMGZlZGNiYTk4NzY1NDMyMTA="
    ),
    "AUDIT_ARTIFACT_KEY_ID": "production-artifact-v1",
    "AUDIT_ANCHOR_HMAC_KEY": "production-anchor-key-with-32-bytes-minimum",
    "AUDIT_ANCHOR_KEY_ID": "production-anchor-v1",
    "AUDIT_ANCHOR_DIRECTORY": "/var/lib/cora/audit-anchors",
    "AUDIT_ARCHIVE_DIRECTORY": "/var/lib/cora/audit-archives",
    "LLM_API_KEY": "llm-key",
    "LLM_BASE_URL": "https://gateway.example/v1",
    "LLM_MODEL": "chat-deployment",
    "EMBEDDING_API_KEY": "embedding-key",
    "EMBEDDING_BASE_URL": "https://gateway.example/v1",
    "EMBEDDING_MODEL": "embedding-deployment",
    "LANGFUSE_TRACING_ENABLED": True,
    "LANGFUSE_PUBLIC_KEY": "pk-lf-production",
    "LANGFUSE_SECRET_KEY": "sk-lf-production",
    "LANGFUSE_BASE_URL": "https://langfuse.example",
}


def test_production_rejects_default_integrity_hmac_key():
    with pytest.raises(ValidationError, match="default INTEGRITY_HMAC_KEY"):
        Settings(_env_file=None, **_PRODUCTION_BASE)


def test_integrity_hmac_key_cannot_be_missing_or_short():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            **_PRODUCTION_BASE,
            INTEGRITY_HMAC_KEY="",
        )


def test_production_accepts_explicit_integrity_key_and_identifier():
    configured = Settings(
        _env_file=None,
        **_PRODUCTION_BASE,
        INTEGRITY_HMAC_KEY="production-integrity-key-with-32-bytes-minimum",
    )

    assert configured.INTEGRITY_HMAC_KEY_ID == "production-v1"
    assert configured.INTEGRITY_HMAC_KEY.get_secret_value().startswith("production-")
