import base64
import binascii
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_INTEGRITY_HMAC_KEY = "dev-only-integrity-hmac-key-change-me"
_DEFAULT_AUDIT_HMAC_KEY = "dev-only-audit-hmac-key-change-me"
_DEFAULT_AUDIT_ARTIFACT_KEY = (
    "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
)
_DEFAULT_AUDIT_ANCHOR_HMAC_KEY = "dev-only-audit-anchor-key-change-me"
_DEFAULT_POLICY_HMAC_KEY = "dev-only-policy-hmac-key-change-me"
_DEFAULT_POLICY_ARTIFACT_KEY = (
    "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
)
_OIDC_ASYMMETRIC_SIGNING_ALGORITHMS = {
    "RS256",
    "RS384",
    "RS512",
    "ES256",
    "ES384",
    "ES512",
}


def _postgres_target(database_url: str) -> tuple[str | None, int, str]:
    """Return a credential-independent PostgreSQL destination identity."""
    normalized = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    parsed = urlparse(normalized)
    return parsed.hostname, parsed.port or 5432, parsed.path.strip("/")


def _postgres_username(database_url: str) -> str | None:
    normalized = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    return urlparse(normalized).username


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="forbid"
    )

    # ── Application ──────────────────────────────────────────────────────────
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    LOG_LEVEL: str = "INFO"

    # Layer 1 has no authority to construct identity.
    # ── Database (hard read-only boundary) ───────────────────────────────────
    DATABASE_URL: str = (
        "postgresql+asyncpg://cora_readonly:readonly_password@localhost:5432/contractdb"
    )
    DATABASE_READONLY: bool = True
    PLANNER_HEURISTIC_MODE: bool = Field(
        default=True,
        validation_alias=AliasChoices("PLANNER_HEURISTIC_MODE", "MOCK_DB"),
    )

    # ── LLM provider (OpenAI-compatible: ConfidentialMind) ───────────────────
    LLM_PROVIDER: str = "openai_compatible"
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = ""            # ConfidentialMind endpoint
    LLM_MODEL: str = Field(default="gpt-4o-mini", min_length=1)
    LLM_TIMEOUT_SECONDS: int = Field(default=60, ge=1, le=300)
    GATEWAY_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=10)
    GATEWAY_RETRY_BASE_DELAY_SECONDS: float = Field(default=0.25, ge=0, le=60)
    GATEWAY_RETRY_MAX_DELAY_SECONDS: float = Field(default=2.0, ge=0, le=300)
    EMBEDDING_MODEL: str = Field(
        default="embedding-model-sxnzy",
        min_length=1,
    )
    EMBEDDING_BASE_URL: str = ""      
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_DIMENSIONS: int = Field(default=1024, ge=1024, le=1024)
    WRITER_MAX_EVIDENCE_CHARS: int = Field(default=60_000, ge=1)
    WRITER_MAX_OUTPUT_TOKENS: int = Field(default=2_400, ge=1, le=100_000)
    CRITIC_MAX_OUTPUT_TOKENS: int = Field(default=1_600, ge=1, le=10_000)
    CRITIC_MAX_REVISIONS: int = Field(default=2, ge=0, le=10)
    DATABASE_CONNECT_TIMEOUT_SECONDS: int = Field(default=10, ge=1, le=300)
    DATABASE_COMMAND_TIMEOUT_SECONDS: int = Field(default=30, ge=1, le=300)

    # ── Langfuse tracing (non-authoritative observability) ───────────────────
    LANGFUSE_TRACING_ENABLED: bool = False
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: SecretStr = SecretStr("")
    LANGFUSE_BASE_URL: str = ""
    LANGFUSE_SAMPLE_RATE: float = Field(default=1.0, gt=0, le=1)
    LANGFUSE_TIMEOUT_SECONDS: int = Field(default=5, ge=1, le=60)
    LANGFUSE_RELEASE: str = ""

    # ── Authentication (RBAC / SSO) ──────────────────────────────────────────
    OIDC_ENABLED: bool = False
    OIDC_ISSUER_URL: str = ""
    OIDC_DISCOVERY_URL: str = ""
    OIDC_AUDIENCE: str = ""
    OIDC_ALLOWED_ALGORITHMS: str = "RS256"
    OIDC_ALLOWED_AUTHORIZED_PARTIES: str = ""
    OIDC_ROLES_CLAIM: str = Field(
        default="roles", min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._-]+$"
    )
    OIDC_DEPARTMENT_CLAIM: str = Field(
        default="department",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    OIDC_TENANT_CLAIM: str = Field(
        default="tenant_id",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    OIDC_REQUIRED_TENANT: str = Field(default="", max_length=256)
    OIDC_REQUIRE_MFA: bool = True
    OIDC_MFA_AMR_VALUES: str = "mfa"
    OIDC_ACCEPTED_ACR_VALUES: str = ""
    OIDC_HTTP_TIMEOUT_SECONDS: int = Field(default=5, ge=1, le=30)
    OIDC_JWKS_CACHE_SECONDS: int = Field(default=300, ge=30, le=86_400)
    OIDC_CLOCK_SKEW_SECONDS: int = Field(default=30, ge=0, le=300)

    # ── Application integrity sealing ───────────────────────────────────────
    INTEGRITY_HMAC_KEY: SecretStr = Field(
        default=SecretStr(_DEFAULT_INTEGRITY_HMAC_KEY),
        min_length=32,
    )
    INTEGRITY_HMAC_KEY_ID: str = Field(
        default="development-v1",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )

    # ── Memory (Mem0, non-authoritative) ─────────────────────────────────────
    MEM0_API_KEY: str = ""

    # ── Durable audit ledger (authoritative, separate PostgreSQL store) ──────
    AUDIT_LOG_ENABLED: bool = True
    AUDIT_PERSISTENCE_REQUIRED: bool = False
    AUDIT_DATABASE_URL: str = ""
    AUDIT_DATABASE_CONNECT_TIMEOUT_SECONDS: int = Field(default=10, ge=1, le=300)
    AUDIT_DATABASE_COMMAND_TIMEOUT_SECONDS: int = Field(default=30, ge=1, le=300)
    AUDIT_DATABASE_MIN_POOL_SIZE: int = Field(default=1, ge=1, le=20)
    AUDIT_DATABASE_MAX_POOL_SIZE: int = Field(default=5, ge=1, le=50)
    AUDIT_DATABASE_SSL_MODE: Literal[
        "disable", "require", "verify-ca", "verify-full"
    ] = "disable"
    AUDIT_HMAC_KEY: SecretStr = Field(
        default=SecretStr(_DEFAULT_AUDIT_HMAC_KEY),
        min_length=32,
    )
    AUDIT_HMAC_KEY_ID: str = Field(
        default="development-audit-v1",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    AUDIT_ARTIFACT_ENCRYPTION_KEY: SecretStr = SecretStr(
        _DEFAULT_AUDIT_ARTIFACT_KEY
    )
    AUDIT_ARTIFACT_KEY_ID: str = Field(
        default="development-artifact-v1",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    AUDIT_ANCHOR_HMAC_KEY: SecretStr = Field(
        default=SecretStr(_DEFAULT_AUDIT_ANCHOR_HMAC_KEY),
        min_length=32,
    )
    AUDIT_ANCHOR_KEY_ID: str = Field(
        default="development-anchor-v1",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    AUDIT_ANCHOR_DIRECTORY: str = ""
    AUDIT_ARCHIVE_DIRECTORY: str = ""
    AUDIT_RETENTION_MODE: Literal["indefinite"] = "indefinite"
    AUDIT_EXPORT_MAX_EVENTS: int = Field(default=10_000, ge=1, le=1_000_000)
    AUDIT_RESUMPTION_LEASE_SECONDS: int = Field(default=300, ge=30, le=86_400)

    # ── Governance (policy-as-code) ──────────────────────────────────────────
    POLICY_CONFIG_PATH: str = "app/governance/policies.yaml"
    POLICY_REPOSITORY_REQUIRED: bool = False
    POLICY_ALLOW_YAML_FALLBACK: bool = True
    POLICY_DATABASE_READ_URL: str = ""
    POLICY_DATABASE_WRITE_URL: str = ""
    POLICY_DATABASE_SSL_MODE: Literal[
        "disable", "require", "verify-ca", "verify-full"
    ] = "disable"
    POLICY_DATABASE_CONNECT_TIMEOUT_SECONDS: int = Field(default=10, ge=1, le=300)
    POLICY_DATABASE_COMMAND_TIMEOUT_SECONDS: int = Field(default=30, ge=1, le=300)
    POLICY_DATABASE_MIN_POOL_SIZE: int = Field(default=1, ge=1, le=20)
    POLICY_DATABASE_MAX_POOL_SIZE: int = Field(default=5, ge=1, le=50)
    POLICY_HMAC_KEY: SecretStr = Field(
        default=SecretStr(_DEFAULT_POLICY_HMAC_KEY), min_length=32
    )
    POLICY_HMAC_KEY_ID: str = Field(
        default="development-policy-v1",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    POLICY_ARTIFACT_ENCRYPTION_KEY: SecretStr = SecretStr(
        _DEFAULT_POLICY_ARTIFACT_KEY
    )
    POLICY_ARTIFACT_KEY_ID: str = Field(
        default="development-policy-artifact-v1",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    POLICY_MAX_UPLOAD_BYTES: int = Field(default=26_214_400, ge=1, le=104_857_600)
    POLICY_MAX_PAGES: int = Field(default=500, ge=1, le=10_000)
    POLICY_CHUNK_MAX_CHARS: int = Field(default=1_400, ge=200, le=8_000)
    POLICY_CHUNK_OVERLAP_CHARS: int = Field(default=150, ge=0, le=2_000)
    POLICY_EMBEDDING_BATCH_SIZE: int = Field(default=32, ge=1, le=256)
    POLICY_COMPILER_MAX_OUTPUT_TOKENS: int = Field(default=1_200, ge=1, le=10_000)

    @field_validator("AUDIT_ARTIFACT_ENCRYPTION_KEY")
    @classmethod
    def _validate_audit_artifact_key(cls, value: SecretStr) -> SecretStr:
        try:
            decoded = base64.b64decode(
                value.get_secret_value(),
                altchars=b"-_",
                validate=True,
            )
        except (binascii.Error, ValueError) as exc:
            raise ValueError(
                "AUDIT_ARTIFACT_ENCRYPTION_KEY must be valid URL-safe base64"
            ) from exc
        if len(decoded) != 32:
            raise ValueError(
                "AUDIT_ARTIFACT_ENCRYPTION_KEY must decode to exactly 32 bytes"
            )
        return value

    @field_validator("POLICY_ARTIFACT_ENCRYPTION_KEY")
    @classmethod
    def _validate_policy_artifact_key(cls, value: SecretStr) -> SecretStr:
        try:
            decoded = base64.b64decode(
                value.get_secret_value(), altchars=b"-_", validate=True
            )
        except (binascii.Error, ValueError) as exc:
            raise ValueError(
                "POLICY_ARTIFACT_ENCRYPTION_KEY must be valid URL-safe base64"
            ) from exc
        if len(decoded) != 32:
            raise ValueError(
                "POLICY_ARTIFACT_ENCRYPTION_KEY must decode to exactly 32 bytes"
            )
        return value


    # ── Production Guardrails ────────────────────────────────────────────────
    @model_validator(mode="after")
    def _enforce_production_security(self) -> "Settings":
        if (
            self.GATEWAY_RETRY_MAX_DELAY_SECONDS
            < self.GATEWAY_RETRY_BASE_DELAY_SECONDS
        ):
            raise ValueError(
                "GATEWAY_RETRY_MAX_DELAY_SECONDS must be greater than or equal "
                "to GATEWAY_RETRY_BASE_DELAY_SECONDS"
            )
        if self.AUDIT_DATABASE_MAX_POOL_SIZE < self.AUDIT_DATABASE_MIN_POOL_SIZE:
            raise ValueError(
                "AUDIT_DATABASE_MAX_POOL_SIZE must be greater than or equal "
                "to AUDIT_DATABASE_MIN_POOL_SIZE"
            )
        if self.POLICY_DATABASE_MAX_POOL_SIZE < self.POLICY_DATABASE_MIN_POOL_SIZE:
            raise ValueError(
                "POLICY_DATABASE_MAX_POOL_SIZE must be greater than or equal "
                "to POLICY_DATABASE_MIN_POOL_SIZE"
            )
        if self.POLICY_CHUNK_OVERLAP_CHARS >= self.POLICY_CHUNK_MAX_CHARS:
            raise ValueError(
                "POLICY_CHUNK_OVERLAP_CHARS must be less than POLICY_CHUNK_MAX_CHARS"
            )
        if self.OIDC_ENABLED:
            required_oidc = {
                "OIDC_ISSUER_URL": self.OIDC_ISSUER_URL,
                "OIDC_AUDIENCE": self.OIDC_AUDIENCE,
                "OIDC_REQUIRED_TENANT": self.OIDC_REQUIRED_TENANT,
            }
            missing_oidc = [
                name for name, value in required_oidc.items() if not value.strip()
            ]
            if missing_oidc:
                raise ValueError(
                    "OIDC configuration is incomplete: " + ", ".join(missing_oidc)
                )
            algorithms = {
                value.strip()
                for value in self.OIDC_ALLOWED_ALGORITHMS.split(",")
                if value.strip()
            }
            if not algorithms or not algorithms.issubset(
                _OIDC_ASYMMETRIC_SIGNING_ALGORITHMS
            ):
                raise ValueError(
                    "OIDC_ALLOWED_ALGORITHMS must contain asymmetric algorithms only"
                )
            mfa_values = {
                value.strip()
                for value in self.OIDC_MFA_AMR_VALUES.split(",")
                if value.strip()
            }
            acr_values = {
                value.strip()
                for value in self.OIDC_ACCEPTED_ACR_VALUES.split(",")
                if value.strip()
            }
            if self.OIDC_REQUIRE_MFA and not (mfa_values or acr_values):
                raise ValueError(
                    "OIDC MFA enforcement requires at least one accepted AMR or ACR value"
                )
        if self.ENVIRONMENT == "production":
            if not self.OIDC_ENABLED:
                raise ValueError("FATAL: OIDC_ENABLED must be true in production!")
            for name, value in (
                ("OIDC_ISSUER_URL", self.OIDC_ISSUER_URL),
                (
                    "OIDC_DISCOVERY_URL",
                    self.OIDC_DISCOVERY_URL
                    or f"{self.OIDC_ISSUER_URL.rstrip('/')}/.well-known/openid-configuration",
                ),
            ):
                parsed = urlparse(value)
                if parsed.scheme != "https" or not parsed.netloc:
                    raise ValueError(
                        f"FATAL: {name} must be a complete HTTPS URL in production!"
                    )
            if not self.OIDC_REQUIRE_MFA:
                raise ValueError("FATAL: OIDC_REQUIRE_MFA must be true in production!")
            if self.PLANNER_HEURISTIC_MODE:
                raise ValueError(
                    "FATAL: Cannot run PLANNER_HEURISTIC_MODE=true in production!"
                )
            if not self.DATABASE_READONLY:
                raise ValueError("FATAL: DATABASE_READONLY must be true in production!")
            if not self.POLICY_REPOSITORY_REQUIRED:
                raise ValueError(
                    "FATAL: POLICY_REPOSITORY_REQUIRED must be true in production!"
                )
            if self.POLICY_ALLOW_YAML_FALLBACK:
                raise ValueError(
                    "FATAL: POLICY_ALLOW_YAML_FALLBACK must be false in production!"
                )
            if not self.POLICY_DATABASE_READ_URL.strip() or not self.POLICY_DATABASE_WRITE_URL.strip():
                raise ValueError(
                    "FATAL: Policy read and write database URLs are required in production!"
                )
            if self.POLICY_DATABASE_SSL_MODE == "disable":
                raise ValueError(
                    "FATAL: POLICY_DATABASE_SSL_MODE must require TLS in production!"
                )
            if _postgres_target(self.POLICY_DATABASE_READ_URL) != _postgres_target(self.DATABASE_URL):
                raise ValueError(
                    "FATAL: POLICY_DATABASE_READ_URL must target the institutional database!"
                )
            if _postgres_target(self.POLICY_DATABASE_WRITE_URL) != _postgres_target(self.DATABASE_URL):
                raise ValueError(
                    "FATAL: POLICY_DATABASE_WRITE_URL must target the institutional database!"
                )
            policy_users = {
                _postgres_username(self.POLICY_DATABASE_READ_URL),
                _postgres_username(self.POLICY_DATABASE_WRITE_URL),
                _postgres_username(self.DATABASE_URL),
                _postgres_username(self.AUDIT_DATABASE_URL),
            }
            if None in policy_users or len(policy_users) != 4:
                raise ValueError(
                    "FATAL: AUDIT_DATABASE_URL and policy/contract database credentials "
                    "must use distinct roles!"
                )
            if self.POLICY_HMAC_KEY.get_secret_value() == _DEFAULT_POLICY_HMAC_KEY:
                raise ValueError("FATAL: Cannot use the default POLICY_HMAC_KEY in production!")
            if self.POLICY_HMAC_KEY_ID == "development-policy-v1":
                raise ValueError("FATAL: Cannot use the development policy key ID in production!")
            if self.POLICY_ARTIFACT_ENCRYPTION_KEY.get_secret_value() == _DEFAULT_POLICY_ARTIFACT_KEY:
                raise ValueError(
                    "FATAL: Cannot use the default policy artifact key in production!"
                )
            if self.POLICY_ARTIFACT_KEY_ID == "development-policy-artifact-v1":
                raise ValueError(
                    "FATAL: Cannot use the development policy artifact key ID in production!"
                )
            secret_values = {
                self.POLICY_HMAC_KEY.get_secret_value(),
                self.INTEGRITY_HMAC_KEY.get_secret_value(),
                self.AUDIT_HMAC_KEY.get_secret_value(),
                self.AUDIT_ANCHOR_HMAC_KEY.get_secret_value(),
            }
            if len(secret_values) != 4:
                raise ValueError(
                    "FATAL: POLICY_HMAC_KEY, INTEGRITY_HMAC_KEY, AUDIT_HMAC_KEY, "
                    "and AUDIT_ANCHOR_HMAC_KEY must be distinct!"
                )
            if (
                self.INTEGRITY_HMAC_KEY.get_secret_value()
                == _DEFAULT_INTEGRITY_HMAC_KEY
            ):
                raise ValueError(
                    "FATAL: Cannot use the default INTEGRITY_HMAC_KEY in production!"
                )
            if self.INTEGRITY_HMAC_KEY_ID == "development-v1":
                raise ValueError(
                    "FATAL: Cannot use the development integrity key ID in production!"
                )
            if not self.AUDIT_LOG_ENABLED:
                raise ValueError("FATAL: AUDIT_LOG_ENABLED must be true in production!")
            if not self.AUDIT_PERSISTENCE_REQUIRED:
                raise ValueError(
                    "FATAL: AUDIT_PERSISTENCE_REQUIRED must be true in production!"
                )
            if not self.AUDIT_DATABASE_URL.strip():
                raise ValueError("FATAL: AUDIT_DATABASE_URL is required in production!")
            if self.AUDIT_DATABASE_SSL_MODE == "disable":
                raise ValueError(
                    "FATAL: AUDIT_DATABASE_SSL_MODE must require TLS in production!"
                )
            if _postgres_target(self.AUDIT_DATABASE_URL) == _postgres_target(
                self.DATABASE_URL
            ):
                raise ValueError(
                    "FATAL: AUDIT_DATABASE_URL must not reuse the institutional "
                    "database target!"
                )
            if _postgres_username(self.AUDIT_DATABASE_URL) == _postgres_username(
                self.DATABASE_URL
            ):
                raise ValueError(
                    "FATAL: AUDIT_DATABASE_URL must use credentials distinct from "
                    "the institutional database!"
                )
            audit_database_url = self.AUDIT_DATABASE_URL.replace(
                "postgresql+asyncpg://", "postgresql://", 1
            )
            parsed_audit_database_url = urlparse(audit_database_url)
            if (
                parsed_audit_database_url.scheme not in {"postgresql", "postgres"}
                or not parsed_audit_database_url.netloc
                or not parsed_audit_database_url.path.strip("/")
            ):
                raise ValueError(
                    "FATAL: AUDIT_DATABASE_URL must be a complete PostgreSQL URL!"
                )
            if self.AUDIT_HMAC_KEY.get_secret_value() == _DEFAULT_AUDIT_HMAC_KEY:
                raise ValueError(
                    "FATAL: Cannot use the default AUDIT_HMAC_KEY in production!"
                )
            if (
                self.AUDIT_HMAC_KEY.get_secret_value()
                == self.INTEGRITY_HMAC_KEY.get_secret_value()
            ):
                raise ValueError(
                    "FATAL: AUDIT_HMAC_KEY must not reuse INTEGRITY_HMAC_KEY!"
                )
            if self.AUDIT_HMAC_KEY_ID == "development-audit-v1":
                raise ValueError(
                    "FATAL: Cannot use the development AUDIT_HMAC_KEY_ID in production!"
                )
            if (
                self.AUDIT_ARTIFACT_ENCRYPTION_KEY.get_secret_value()
                == _DEFAULT_AUDIT_ARTIFACT_KEY
            ):
                raise ValueError(
                    "FATAL: Cannot use the default AUDIT_ARTIFACT_ENCRYPTION_KEY "
                    "in production!"
                )
            if self.AUDIT_ARTIFACT_KEY_ID == "development-artifact-v1":
                raise ValueError(
                    "FATAL: Cannot use the development AUDIT_ARTIFACT_KEY_ID "
                    "in production!"
                )
            if (
                self.AUDIT_ANCHOR_HMAC_KEY.get_secret_value()
                == _DEFAULT_AUDIT_ANCHOR_HMAC_KEY
            ):
                raise ValueError(
                    "FATAL: Cannot use the default AUDIT_ANCHOR_HMAC_KEY in "
                    "production!"
                )
            if self.AUDIT_ANCHOR_KEY_ID == "development-anchor-v1":
                raise ValueError(
                    "FATAL: Cannot use the development AUDIT_ANCHOR_KEY_ID "
                    "in production!"
                )
            secrets = {
                self.INTEGRITY_HMAC_KEY.get_secret_value(),
                self.AUDIT_HMAC_KEY.get_secret_value(),
                self.AUDIT_ANCHOR_HMAC_KEY.get_secret_value(),
            }
            if len(secrets) != 3:
                raise ValueError(
                    "FATAL: integrity, audit-event, and anchor HMAC keys must "
                    "be distinct!"
                )
            artifact_key_bytes = base64.b64decode(
                self.AUDIT_ARTIFACT_ENCRYPTION_KEY.get_secret_value(),
                altchars=b"-_",
                validate=True,
            )
            if artifact_key_bytes in {
                secret.encode("utf-8") for secret in secrets
            }:
                raise ValueError(
                    "FATAL: the audit artifact encryption key must not reuse "
                    "an HMAC key!"
                )
            key_ids = {
                self.INTEGRITY_HMAC_KEY_ID,
                self.AUDIT_HMAC_KEY_ID,
                self.AUDIT_ARTIFACT_KEY_ID,
                self.AUDIT_ANCHOR_KEY_ID,
                self.POLICY_HMAC_KEY_ID,
                self.POLICY_ARTIFACT_KEY_ID,
            }
            if len(key_ids) != 6:
                raise ValueError("FATAL: production cryptographic key IDs must differ!")
            if not self.AUDIT_ANCHOR_DIRECTORY.strip():
                raise ValueError(
                    "FATAL: AUDIT_ANCHOR_DIRECTORY is required in production!"
                )
            if not self.AUDIT_ARCHIVE_DIRECTORY.strip():
                raise ValueError(
                    "FATAL: AUDIT_ARCHIVE_DIRECTORY is required in production!"
                )
            anchor_directory = Path(self.AUDIT_ANCHOR_DIRECTORY)
            archive_directory = Path(self.AUDIT_ARCHIVE_DIRECTORY)
            if not anchor_directory.is_absolute() or not archive_directory.is_absolute():
                raise ValueError(
                    "FATAL: audit anchor and archive directories must be absolute!"
                )
            if anchor_directory == archive_directory:
                raise ValueError(
                    "FATAL: audit anchor and archive directories must be separate!"
                )
            if not self.LANGFUSE_TRACING_ENABLED:
                raise ValueError("FATAL: LANGFUSE_TRACING_ENABLED must be true in production!")
            if self.LANGFUSE_SAMPLE_RATE != 1.0:
                raise ValueError(
                    "FATAL: LANGFUSE_SAMPLE_RATE must be 1.0 in production so "
                    "every governed workflow is traceable!"
                )

            required_values = {
                "LLM_API_KEY": self.LLM_API_KEY,
                "LLM_MODEL": self.LLM_MODEL,
                "EMBEDDING_API_KEY": self.EMBEDDING_API_KEY,
                "EMBEDDING_MODEL": self.EMBEDDING_MODEL,
                "LANGFUSE_PUBLIC_KEY": self.LANGFUSE_PUBLIC_KEY,
                "LANGFUSE_SECRET_KEY": self.LANGFUSE_SECRET_KEY.get_secret_value(),
            }
            missing = [name for name, value in required_values.items() if not value.strip()]
            if missing:
                raise ValueError(
                    "FATAL: Missing production gateway configuration: "
                    + ", ".join(missing)
                )

            for name, value in (
                ("LLM_BASE_URL", self.LLM_BASE_URL),
                ("EMBEDDING_BASE_URL", self.EMBEDDING_BASE_URL),
                ("LANGFUSE_BASE_URL", self.LANGFUSE_BASE_URL),
            ):
                parsed = urlparse(value)
                if parsed.scheme != "https" or not parsed.netloc:
                    raise ValueError(
                        f"FATAL: {name} must be a complete HTTPS URL in production!"
                    )
        return self


# Global settings instance
settings = Settings()
