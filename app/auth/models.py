"""Strict, minimized identity contracts produced by the authentication layer."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.graph.state import UserContext


class AuthenticatedPrincipal(BaseModel):
    """Identity attributes accepted only after complete OIDC verification.

    Effective data scope is intentionally absent. Governance derives that scope
    from these verified roles and department on every workflow invocation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    subject: str = Field(min_length=1, max_length=512)
    issuer: str = Field(min_length=1, max_length=2_048)
    tenant_id: str = Field(min_length=1, max_length=256)
    roles: tuple[str, ...] = Field(min_length=1, max_length=50)
    department: str = Field(min_length=1, max_length=256)
    authentication_methods: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    assurance_context: str | None = Field(default=None, max_length=512)

    @field_validator("roles")
    @classmethod
    def _normalize_roles(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(dict.fromkeys(item.strip() for item in value if item.strip()))
        if not normalized:
            raise ValueError("at least one non-empty role is required")
        return normalized

    @field_validator("authentication_methods")
    @classmethod
    def _normalize_authentication_methods(
        cls, value: tuple[str, ...]
    ) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.strip() for item in value if item.strip()))

    def to_user_context(self) -> UserContext:
        """Create graph identity without minting any authorization scope."""
        return UserContext(
            user_id=self.subject,
            tenant_id=self.tenant_id,
            roles=list(self.roles),
            department=self.department,
            is_authorized=True,
            access_scope=None,
        )
