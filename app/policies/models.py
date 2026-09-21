"""Immutable contracts for policy ingestion, review, and activation."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.core.types import SensitivityLevel, Sha256Digest
from app.observability.audit.models import AuditActorReference


DepartmentScope = Literal["own", "broad", "all"]
PolicyReviewDecision = Literal["approved", "rejected"]


class _FrozenDict(dict):
    """JSON-compatible mapping that rejects in-place policy mutation."""

    @staticmethod
    def _immutable(*args, **kwargs):
        raise TypeError("policy mappings are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable


class _FrozenPolicyModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class PolicyAdminPrincipal(_FrozenPolicyModel):
    actor: AuditActorReference
    roles: tuple[str, ...] = Field(min_length=1, max_length=20)
    is_authorized: bool = False


class EncryptedPolicyPayload(_FrozenPolicyModel):
    encryption_key_id: str = Field(
        min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$"
    )
    nonce: bytes = Field(min_length=12, max_length=12)
    ciphertext: bytes = Field(min_length=17)
    plaintext_sha256: Sha256Digest


class PolicyDocumentReceipt(_FrozenPolicyModel):
    document_id: UUID
    source_sha256: Sha256Digest
    uploaded_at: AwareDatetime
    duplicate: bool = False


class StoredPolicyDocument(_FrozenPolicyModel):
    document_id: UUID
    file_name: str = Field(min_length=1, max_length=255)
    media_type: Literal["application/pdf"] = "application/pdf"
    size_bytes: int = Field(ge=1)
    source_sha256: Sha256Digest
    payload: EncryptedPolicyPayload
    uploaded_by: AuditActorReference
    uploaded_at: AwareDatetime


class ExtractedPolicyPage(_FrozenPolicyModel):
    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)
    warnings: tuple[str, ...] = Field(default_factory=tuple, max_length=20)


class PolicyTextChunk(_FrozenPolicyModel):
    chunk_id: UUID
    document_id: UUID
    page_number: int = Field(ge=1)
    ordinal: int = Field(ge=1)
    section_heading: str | None = Field(default=None, max_length=500)
    text: str = Field(min_length=1)
    plaintext_sha256: Sha256Digest


class StoredPolicyPage(_FrozenPolicyModel):
    page_id: UUID
    document_id: UUID
    page_number: int = Field(ge=1)
    payload: EncryptedPolicyPayload
    warnings: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    created_at: AwareDatetime


class StoredPolicyChunk(_FrozenPolicyModel):
    chunk_id: UUID
    document_id: UUID
    page_number: int = Field(ge=1)
    ordinal: int = Field(ge=1)
    section_heading: str | None = Field(default=None, max_length=500)
    payload: EncryptedPolicyPayload
    embedding: tuple[float, ...] = Field(min_length=1024, max_length=1024)
    created_at: AwareDatetime


class RolePolicyRule(_FrozenPolicyModel):
    department_scope: DepartmentScope
    accessible_departments: tuple[str, ...] = Field(default_factory=tuple, max_length=200)
    max_sensitivity: SensitivityLevel
    source_chunk_ids: tuple[UUID, ...] = Field(default_factory=tuple, max_length=100)

    @field_validator("accessible_departments")
    @classmethod
    def _unique_departments(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value for value in values) or len(set(values)) != len(values):
            raise ValueError("accessible departments must be nonblank and unique")
        if "*" in values:
            raise ValueError("wildcard is represented by department_scope=all")
        return values

    @model_validator(mode="after")
    def _validate_scope(self) -> "RolePolicyRule":
        if self.department_scope == "broad" and not self.accessible_departments:
            raise ValueError("broad department scope requires accessible departments")
        if self.department_scope != "broad" and self.accessible_departments:
            raise ValueError("only broad scope may list accessible departments")
        return self


class PolicyRules(_FrozenPolicyModel):
    schema_version: Literal["cora.policy-rules.v1"] = "cora.policy-rules.v1"
    roles: dict[str, RolePolicyRule] = Field(min_length=1, max_length=200)
    default: RolePolicyRule

    @field_validator("roles")
    @classmethod
    def _validate_role_names(
        cls, values: dict[str, RolePolicyRule]
    ) -> dict[str, RolePolicyRule]:
        import re

        if any(not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", role) for role in values):
            raise ValueError("role names must be canonical snake_case identifiers")
        return _FrozenDict(values)


class PolicyConflict(_FrozenPolicyModel):
    rule_path: str = Field(min_length=1, max_length=256)
    details: str = Field(min_length=1, max_length=1_000)
    source_chunk_ids: tuple[UUID, ...] = Field(min_length=1, max_length=100)


class PolicyRuleCandidate(_FrozenPolicyModel):
    schema_version: Literal["cora.policy-candidate.v1"] = "cora.policy-candidate.v1"
    candidate_id: UUID
    source_document_ids: tuple[UUID, ...] = Field(min_length=1, max_length=100)
    created_by: AuditActorReference
    created_at: AwareDatetime
    model_name: str = Field(min_length=1, max_length=200)
    prompt_version: str = Field(min_length=1, max_length=64)
    rules: PolicyRules
    conflicts: tuple[PolicyConflict, ...] = Field(default_factory=tuple, max_length=100)
    candidate_sha256: Sha256Digest
    key_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    candidate_mac: Sha256Digest


class PolicyReview(_FrozenPolicyModel):
    review_id: UUID
    candidate_id: UUID
    reviewer: AuditActorReference
    decision: PolicyReviewDecision
    reason: str = Field(min_length=1, max_length=2_000)
    reviewed_at: AwareDatetime

    @property
    def approval(self) -> "PolicyApproval":
        return PolicyApproval(
            review_id=self.review_id,
            candidate_id=self.candidate_id,
            reviewer=self.reviewer,
            decision=self.decision,
            reviewed_at=self.reviewed_at,
        )


class PolicyApproval(_FrozenPolicyModel):
    """Minimized review record visible to the Governance runtime role."""

    review_id: UUID
    candidate_id: UUID
    reviewer: AuditActorReference
    decision: PolicyReviewDecision
    reviewed_at: AwareDatetime


class PolicyActivation(_FrozenPolicyModel):
    activation_id: UUID
    sequence_number: int = Field(ge=1)
    candidate_id: UUID
    previous_activation_id: UUID | None = None
    activated_by: AuditActorReference
    activated_at: AwareDatetime


class ActivePolicySnapshot(_FrozenPolicyModel):
    activation: PolicyActivation
    candidate: PolicyRuleCandidate
    review: PolicyApproval

    @model_validator(mode="after")
    def _validate_active_snapshot(self) -> "ActivePolicySnapshot":
        if self.activation.candidate_id != self.candidate.candidate_id:
            raise ValueError("activation and candidate do not match")
        if self.review.candidate_id != self.candidate.candidate_id:
            raise ValueError("review and candidate do not match")
        if self.review.decision != "approved" or self.candidate.conflicts:
            raise ValueError("active policy requires an approved conflict-free candidate")
        return self


def utc_now() -> datetime:
    from datetime import UTC

    return datetime.now(UTC)
