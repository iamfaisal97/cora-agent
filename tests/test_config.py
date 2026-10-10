import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _production_settings(**overrides) -> dict:
    values = {
        "ENVIRONMENT": "production",
        "OIDC_ENABLED": True,
        "OIDC_ISSUER_URL": "https://identity.example/realms/cora",
        "OIDC_AUDIENCE": "cora-api",
        "OIDC_REQUIRED_TENANT": "institution-tenant",
        "SESSION_AUTH_ENABLED": True,
        "SESSION_COOKIE_SECURE": True,
        "SESSION_CSRF_HMAC_KEY": "production-session-csrf-key-with-32-bytes-minimum",
        "DATABASE_READONLY": True,
        "APP_DATABASE_URL": (
            "postgresql+asyncpg://cora_app_runtime:secret@localhost:5432/cora_app"
        ),
        "APP_DATABASE_MIGRATION_URL": (
            "postgresql+asyncpg://cora_app_migrator:secret@localhost:5432/cora_app"
        ),
        "APP_DATABASE_SSL_MODE": "require",
        "PLANNER_HEURISTIC_MODE": False,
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
        "INTEGRITY_HMAC_KEY": "production-integrity-key-with-32-bytes-minimum",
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
        "AUDIT_ANCHOR_HMAC_KEY": (
            "production-anchor-key-with-32-bytes-minimum"
        ),
        "AUDIT_ANCHOR_KEY_ID": "production-anchor-v1",
        "AUDIT_ANCHOR_DIRECTORY": "/var/lib/cora/audit-anchors",
        "AUDIT_ARCHIVE_DIRECTORY": "/var/lib/cora/audit-archives",
        "LLM_API_KEY": "llm-key",
        "LLM_BASE_URL": "https://gateway.example/v1",
        "LLM_MODEL": "chat-deployment",
        "EMBEDDING_API_KEY": "embedding-key",
        "EMBEDDING_BASE_URL": "https://gateway.example/v1",
        "EMBEDDING_MODEL": "embedding-deployment",
        "EMBEDDING_DIMENSIONS": 1024,
        "LANGFUSE_TRACING_ENABLED": True,
        "LANGFUSE_PUBLIC_KEY": "pk-lf-production",
        "LANGFUSE_SECRET_KEY": "sk-lf-production",
        "LANGFUSE_BASE_URL": "https://langfuse.example",
    }
    values.update(overrides)
    return values


def test_development_defaults_use_explicit_planner_heuristic_mode():
    configured = Settings(_env_file=None)

    assert configured.ENVIRONMENT == "development"
    assert configured.PLANNER_HEURISTIC_MODE is True
    assert configured.DATABASE_READONLY is True
    assert configured.EMBEDDING_DIMENSIONS == 1024
    assert configured.LANGFUSE_TRACING_ENABLED is False
    assert configured.AUDIT_DATABASE_URL == ""
    assert configured.APP_DATABASE_URL == ""
    assert configured.APP_DATABASE_MIGRATION_URL == ""
    assert configured.OIDC_ENABLED is False


def test_production_requires_at_least_one_authentication_boundary():
    values = _production_settings(
        OIDC_ENABLED=False,
        SESSION_AUTH_ENABLED=False,
    )
    with pytest.raises(ValidationError, match="authentication mode"):
        Settings(_env_file=None, **values)


def test_production_accepts_session_authentication_without_oidc():
    configured = Settings(
        _env_file=None,
        **_production_settings(OIDC_ENABLED=False),
    )

    assert configured.SESSION_AUTH_ENABLED is True
    assert configured.OIDC_ENABLED is False


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"SESSION_COOKIE_SECURE": False}, "SESSION_COOKIE_SECURE"),
        (
            {"SESSION_CSRF_HMAC_KEY": "dev-only-session-csrf-key-change-me"},
            "SESSION_CSRF_HMAC_KEY",
        ),
        (
            {
                "SESSION_CSRF_HMAC_KEY": (
                    "production-integrity-key-with-32-bytes-minimum"
                )
            },
            "must not reuse",
        ),
    ],
)
def test_production_rejects_insecure_session_configuration(override, message):
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, **_production_settings(**override))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"OIDC_ISSUER_URL": ""}, "OIDC_ISSUER_URL"),
        ({"OIDC_AUDIENCE": ""}, "OIDC_AUDIENCE"),
        ({"OIDC_REQUIRED_TENANT": ""}, "OIDC_REQUIRED_TENANT"),
        ({"OIDC_ALLOWED_ALGORITHMS": "HS256"}, "asymmetric algorithms"),
        ({"OIDC_REQUIRE_MFA": False}, "OIDC_REQUIRE_MFA"),
        ({"OIDC_ISSUER_URL": "http://identity.example"}, "complete HTTPS URL"),
    ],
)
def test_production_rejects_insecure_oidc_configuration(override, message):
    values = _production_settings(**override)
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, **values)


def test_legacy_mock_db_environment_alias_remains_compatible(monkeypatch):
    monkeypatch.delenv("PLANNER_HEURISTIC_MODE", raising=False)
    monkeypatch.setenv("MOCK_DB", "false")
    configured = Settings(_env_file=None)

    assert configured.PLANNER_HEURISTIC_MODE is False
    assert "MOCK_DB" not in type(configured).model_fields


def test_unknown_configuration_is_rejected():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Settings(_env_file=None, CORS_ORIGINS=["https://example.test"])


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"POLICY_REPOSITORY_REQUIRED": False}, "POLICY_REPOSITORY_REQUIRED"),
        ({"POLICY_ALLOW_YAML_FALLBACK": True}, "POLICY_ALLOW_YAML_FALLBACK"),
        ({"POLICY_DATABASE_SSL_MODE": "disable"}, "POLICY_DATABASE_SSL_MODE"),
        ({"POLICY_DATABASE_READ_URL": ""}, "Policy read and write database URLs"),
        ({"POLICY_HMAC_KEY": "dev-only-policy-hmac-key-change-me"}, "POLICY_HMAC_KEY"),
        ({"POLICY_HMAC_KEY_ID": "development-policy-v1"}, "policy key ID"),
    ],
)
def test_production_rejects_insecure_policy_control_plane(override, message):
    values = _production_settings(**override)
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, **values)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"PLANNER_HEURISTIC_MODE": True}, "PLANNER_HEURISTIC_MODE"),
        ({"DATABASE_READONLY": False}, "DATABASE_READONLY"),
        ({"APP_DATABASE_URL": ""}, "Application runtime and migration"),
        ({"APP_DATABASE_MIGRATION_URL": ""}, "Application runtime and migration"),
        ({"APP_DATABASE_SSL_MODE": "disable"}, "APP_DATABASE_SSL_MODE"),
        (
            {
                "APP_DATABASE_URL": (
                    "postgresql+asyncpg://cora_app_runtime:secret@localhost:5432/contractdb"
                ),
                "APP_DATABASE_MIGRATION_URL": (
                    "postgresql+asyncpg://cora_app_migrator:secret@localhost:5432/contractdb"
                ),
            },
            "application database must be isolated",
        ),
        (
            {
                "APP_DATABASE_MIGRATION_URL": (
                    "postgresql+asyncpg://cora_app_migrator:secret@localhost:5432/other_app"
                )
            },
            "same application database",
        ),
        (
            {
                "APP_DATABASE_MIGRATION_URL": (
                    "postgresql+asyncpg://cora_app_runtime:secret@localhost:5432/cora_app"
                )
            },
            "distinct roles",
        ),
        (
            {"INTEGRITY_HMAC_KEY": "dev-only-integrity-hmac-key-change-me"},
            "INTEGRITY_HMAC_KEY",
        ),
        ({"LLM_API_KEY": ""}, "LLM_API_KEY"),
        ({"EMBEDDING_API_KEY": ""}, "EMBEDDING_API_KEY"),
        ({"LANGFUSE_TRACING_ENABLED": False}, "LANGFUSE_TRACING_ENABLED"),
        ({"LANGFUSE_SAMPLE_RATE": 0.5}, "LANGFUSE_SAMPLE_RATE"),
        ({"LANGFUSE_PUBLIC_KEY": ""}, "LANGFUSE_PUBLIC_KEY"),
        ({"LANGFUSE_SECRET_KEY": ""}, "LANGFUSE_SECRET_KEY"),
        ({"AUDIT_LOG_ENABLED": False}, "AUDIT_LOG_ENABLED"),
        ({"AUDIT_PERSISTENCE_REQUIRED": False}, "AUDIT_PERSISTENCE_REQUIRED"),
        ({"AUDIT_DATABASE_URL": ""}, "AUDIT_DATABASE_URL"),
        ({"AUDIT_DATABASE_SSL_MODE": "disable"}, "AUDIT_DATABASE_SSL_MODE"),
        (
            {
                "AUDIT_DATABASE_URL": (
                    "postgresql+asyncpg://cora_readonly:readonly_password@"
                    "localhost:5432/contractdb"
                )
            },
            "AUDIT_DATABASE_URL",
        ),
        (
            {
                "AUDIT_DATABASE_URL": (
                    "postgresql+asyncpg://cora_readonly:different_password@"
                    "localhost:5432/cora_audit"
                )
            },
            "AUDIT_DATABASE_URL",
        ),
        (
            {
                "AUDIT_DATABASE_URL": (
                    "postgresql+asyncpg://different_user:different_password@"
                    "localhost:5432/contractdb"
                )
            },
            "AUDIT_DATABASE_URL",
        ),
        (
            {"AUDIT_HMAC_KEY": "dev-only-audit-hmac-key-change-me"},
            "AUDIT_HMAC_KEY",
        ),
        (
            {
                "AUDIT_HMAC_KEY": (
                    "production-integrity-key-with-32-bytes-minimum"
                )
            },
            "AUDIT_HMAC_KEY",
        ),
        ({"AUDIT_HMAC_KEY_ID": "development-audit-v1"}, "AUDIT_HMAC_KEY_ID"),
        (
            {
                "AUDIT_ARTIFACT_ENCRYPTION_KEY": (
                    "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
                )
            },
            "AUDIT_ARTIFACT_ENCRYPTION_KEY",
        ),
        (
            {"AUDIT_ARTIFACT_KEY_ID": "development-artifact-v1"},
            "AUDIT_ARTIFACT_KEY_ID",
        ),
        (
            {"AUDIT_ANCHOR_HMAC_KEY": "dev-only-audit-anchor-key-change-me"},
            "AUDIT_ANCHOR_HMAC_KEY",
        ),
        (
            {"AUDIT_ANCHOR_KEY_ID": "development-anchor-v1"},
            "AUDIT_ANCHOR_KEY_ID",
        ),
        ({"AUDIT_ANCHOR_DIRECTORY": ""}, "AUDIT_ANCHOR_DIRECTORY"),
        ({"AUDIT_ARCHIVE_DIRECTORY": ""}, "AUDIT_ARCHIVE_DIRECTORY"),
        ({"LLM_BASE_URL": "gateway.invalid"}, "LLM_BASE_URL"),
        (
            {"EMBEDDING_BASE_URL": "http://gateway.example/v1"},
            "EMBEDDING_BASE_URL",
        ),
        ({"LANGFUSE_BASE_URL": "http://langfuse.example"}, "LANGFUSE_BASE_URL"),
    ],
)
def test_production_rejects_unsafe_or_incomplete_configuration(
    override, message
):
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, **_production_settings(**override))


@pytest.mark.parametrize(
    "override",
    [
        {"LLM_TIMEOUT_SECONDS": 0},
        {"LLM_TIMEOUT_SECONDS": 301},
        {"DATABASE_CONNECT_TIMEOUT_SECONDS": 0},
        {"DATABASE_COMMAND_TIMEOUT_SECONDS": 301},
        {"APP_DATABASE_CONNECT_TIMEOUT_SECONDS": 0},
        {"APP_DATABASE_COMMAND_TIMEOUT_SECONDS": 301},
        {"APP_DATABASE_MIN_POOL_SIZE": 0},
        {
            "APP_DATABASE_MIN_POOL_SIZE": 5,
            "APP_DATABASE_MAX_POOL_SIZE": 4,
        },
        {"GATEWAY_MAX_ATTEMPTS": 0},
        {"GATEWAY_MAX_ATTEMPTS": 11},
        {"GATEWAY_RETRY_BASE_DELAY_SECONDS": -1},
        {
            "GATEWAY_RETRY_BASE_DELAY_SECONDS": 2,
            "GATEWAY_RETRY_MAX_DELAY_SECONDS": 1,
        },
        {"EMBEDDING_DIMENSIONS": 1536},
        {"LLM_MODEL": ""},
        {"EMBEDDING_MODEL": ""},
        {"LANGFUSE_SAMPLE_RATE": 0},
        {"LANGFUSE_SAMPLE_RATE": 1.1},
        {"LANGFUSE_TIMEOUT_SECONDS": 0},
        {"LANGFUSE_TIMEOUT_SECONDS": 61},
        {"AUDIT_DATABASE_CONNECT_TIMEOUT_SECONDS": 0},
        {"AUDIT_DATABASE_COMMAND_TIMEOUT_SECONDS": 301},
        {"AUDIT_DATABASE_MIN_POOL_SIZE": 0},
        {"AUDIT_ARTIFACT_ENCRYPTION_KEY": "not-base64"},
        {"AUDIT_EXPORT_MAX_EVENTS": 0},
        {
            "AUDIT_DATABASE_MIN_POOL_SIZE": 5,
            "AUDIT_DATABASE_MAX_POOL_SIZE": 4,
        },
    ],
)
def test_invalid_runtime_bounds_are_rejected(override):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **_production_settings(**override))


def test_complete_production_configuration_is_valid():
    configured = Settings(_env_file=None, **_production_settings())

    assert configured.ENVIRONMENT == "production"
    assert configured.PLANNER_HEURISTIC_MODE is False
    assert configured.DATABASE_READONLY is True
