"""Immutable, versioned contracts for the authoritative audit ledger."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from app.core.types import Sha256Digest


AuditActorType = Literal["user", "reviewer", "service", "system"]
AuditEventType = Literal[
    "workflow_started",
    "node_started",
    "node_completed",
    "node_failed",
    "route_selected",
    "retrieval_started",
    "retrieval_completed",
    "publication_validated",
    "publication_rejected",
    "artifact_created",
    "workflow_interrupted",
    "checkpoint_created",
    "checkpoint_authorized",
    "checkpoint_claimed",
    "checkpoint_released",
    "checkpoint_consumed",
    "human_review_requested",
    "human_review_assigned",
    "human_review_decided",
    "workflow_resumed",
    "workflow_completed",
    "audit_exported",
    "audit_archived",
    "policy_document_uploaded",
    "policy_document_parsed",
    "policy_chunks_indexed",
    "policy_candidate_compiled",
    "policy_candidate_reviewed",
    "policy_activation_authorized",
    "policy_operation_failed",
]
AuditArtifactType = Literal[
    "evidence_package",
    "writer_draft",
    "critic_verdict",
    "final_response",
    "human_review_request",
    "human_review_decision",
    "audit_bundle",
    "checkpoint",
]
AuditAccessOperation = Literal[
    "read_events",
    "read_artifacts",
    "export_bundle",
    "assign_review",
    "decide_review",
    "resume_workflow",
    "archive_bundle",
    "verify_recovery",
]
HumanReviewQueueStatus = Literal[
    "pending",
    "assigned",
    "approved_for_rerun",
    "rejected",
]
HumanReviewDecisionType = Literal["approved_for_rerun", "rejected"]
CheckpointStatus = Literal[
    "interrupted",
    "authorized",
    "resuming",
    "consumed",
]


class _FrozenAuditModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class AuditActorReference(_FrozenAuditModel):
    """Pseudonymous actor reference; raw identity must never enter the ledger."""

    actor_type: AuditActorType
    actor_id_hmac: Sha256Digest


class AuditRecordReference(_FrozenAuditModel):
    """Pseudonymous institutional-record reference."""

    record_id_hmac: Sha256Digest
    document_id_hmac: Sha256Digest | None = None


class AuditArtifactReference(_FrozenAuditModel):
    """Digest and opaque location of an artifact stored outside the event row."""

    artifact_id: UUID
    artifact_type: AuditArtifactType
    sha256: Sha256Digest
    storage_reference: str | None = Field(default=None, min_length=1, max_length=512)
    encryption_key_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )

    @model_validator(mode="after")
    def _validate_storage_reference(self) -> "AuditArtifactReference":
        expected = f"audit-artifact://{self.artifact_id}"
        if self.storage_reference is not None and self.storage_reference != expected:
            raise ValueError("artifact storage reference does not match artifact ID")
        return self


class EncryptedAuditArtifact(_FrozenAuditModel):
    """AES-GCM ciphertext and authenticated metadata for protected artifacts."""

    schema_version: Literal["cora.audit-artifact.v1"] = "cora.audit-artifact.v1"
    artifact_id: UUID
    trace_id: str = Field(min_length=1, max_length=256)
    artifact_type: AuditArtifactType
    plaintext_sha256: Sha256Digest
    encryption_key_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    nonce: bytes = Field(min_length=12, max_length=12)
    ciphertext: bytes = Field(min_length=17)
    created_at: AwareDatetime

    @field_serializer("nonce", "ciphertext", when_used="json")
    def _serialize_binary(self, value: bytes) -> str:
        import base64

        return base64.urlsafe_b64encode(value).decode("ascii")

    @property
    def reference(self) -> AuditArtifactReference:
        return AuditArtifactReference(
            artifact_id=self.artifact_id,
            artifact_type=self.artifact_type,
            sha256=self.plaintext_sha256,
            storage_reference=f"audit-artifact://{self.artifact_id}",
            encryption_key_id=self.encryption_key_id,
        )


class AuditArtifactReceipt(_FrozenAuditModel):
    artifact: AuditArtifactReference
    created_at: AwareDatetime
    duplicate: bool = False


class AuditEventDraft(_FrozenAuditModel):
    """Caller-supplied immutable event data before sequence allocation and sealing."""

    schema_version: Literal["cora.audit-event.v1"] = "cora.audit-event.v1"
    event_id: UUID = Field(default_factory=uuid4)
    trace_id: str = Field(min_length=1, max_length=256)
    node_execution_id: UUID | None = None
    occurred_at: AwareDatetime
    actor: AuditActorReference
    event_type: AuditEventType
    node_name: str | None = Field(default=None, min_length=1, max_length=100)
    action: str = Field(min_length=1, max_length=1_000)
    tools_invoked: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    policy_decisions: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    record_references: tuple[AuditRecordReference, ...] = Field(
        default_factory=tuple,
        max_length=1_000,
    )
    artifact_references: tuple[AuditArtifactReference, ...] = Field(
        default_factory=tuple,
        max_length=100,
    )
    idempotency_key: str = Field(
        min_length=1,
        max_length=256,
        pattern=r"^[A-Za-z0-9._:-]+$",
    )

    @field_validator("tools_invoked", "policy_decisions")
    @classmethod
    def _reject_blank_values(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value.strip() for value in values):
            raise ValueError("audit string collections cannot contain blank values")
        return values


class AuditEventEnvelope(AuditEventDraft):
    """Persisted event with an immutable sequence and authenticated chain link."""

    mac_schema_version: Literal["cora.audit-event-mac.v1"] = (
        "cora.audit-event-mac.v1"
    )
    sequence_number: int = Field(ge=1)
    persisted_at: AwareDatetime
    previous_event_mac: Sha256Digest | None
    event_mac: Sha256Digest
    key_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )

    @model_validator(mode="after")
    def _validate_chain_position(self) -> "AuditEventEnvelope":
        if self.sequence_number == 1 and self.previous_event_mac is not None:
            raise ValueError("the first audit event cannot have a previous MAC")
        if self.sequence_number > 1 and self.previous_event_mac is None:
            raise ValueError("audit events after sequence 1 require a previous MAC")
        if self.persisted_at < self.occurred_at:
            raise ValueError("persisted_at cannot precede occurred_at")
        return self


class AuditAppendReceipt(_FrozenAuditModel):
    """Non-sensitive acknowledgement returned after durable append."""

    trace_id: str = Field(min_length=1, max_length=256)
    event_id: UUID
    sequence_number: int = Field(ge=1)
    event_mac: Sha256Digest
    persisted_at: AwareDatetime
    duplicate: bool = False


class AuditChainVerification(_FrozenAuditModel):
    """Result of checking event order, linkage, keys, and optional tail anchor."""

    valid: bool
    trace_id: str | None = None
    event_count: int = Field(ge=0)
    head_event_mac: Sha256Digest | None = None
    errors: tuple[str, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def _validate_result(self) -> "AuditChainVerification":
        if self.valid and self.errors:
            raise ValueError("a valid audit chain cannot contain verification errors")
        if not self.valid and not self.errors:
            raise ValueError("an invalid audit chain requires at least one error")
        return self


class AuditChainAnchor(_FrozenAuditModel):
    """Externally persisted signed commitment to one trace's current chain head."""

    schema_version: Literal["cora.audit-anchor.v1"] = "cora.audit-anchor.v1"
    anchor_id: UUID
    trace_id: str = Field(min_length=1, max_length=256)
    event_count: int = Field(ge=1)
    head_event_mac: Sha256Digest
    anchored_at: AwareDatetime
    key_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    anchor_mac: Sha256Digest


class AuditPrincipal(_FrozenAuditModel):
    """Auth-layer output required for protected audit operations."""

    actor: AuditActorReference
    roles: tuple[str, ...] = Field(min_length=1, max_length=20)
    is_authorized: bool = False


class HumanReviewQueueItem(_FrozenAuditModel):
    review_id: str = Field(pattern=r"^review_[0-9a-f]{16}$")
    trace_id: str = Field(min_length=1, max_length=256)
    request_artifact: AuditArtifactReference
    request_digest: Sha256Digest
    status: HumanReviewQueueStatus
    assigned_reviewer: AuditActorReference | None = None
    decision: HumanReviewDecisionType | None = None
    decision_artifact: AuditArtifactReference | None = None
    decision_digest: Sha256Digest | None = None
    requested_at: AwareDatetime
    assigned_at: AwareDatetime | None = None
    decided_at: AwareDatetime | None = None
    version: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_review_state(self) -> "HumanReviewQueueItem":
        if (
            self.request_artifact.artifact_type != "human_review_request"
            or self.request_artifact.sha256 != self.request_digest
        ):
            raise ValueError("review request artifact and digest must match")
        if self.status == "pending" and any(
            value is not None
            for value in (
                self.assigned_reviewer,
                self.decision,
                self.decision_artifact,
                self.decision_digest,
                self.assigned_at,
                self.decided_at,
            )
        ):
            raise ValueError("pending review cannot contain assignment or decision data")
        if self.status == "assigned" and (
            self.assigned_reviewer is None
            or self.assigned_at is None
            or self.decision is not None
            or self.decision_artifact is not None
            or self.decision_digest is not None
            or self.decided_at is not None
        ):
            raise ValueError("assigned review requires only assignment data")
        if self.status in {"approved_for_rerun", "rejected"} and (
            self.assigned_reviewer is None
            or self.assigned_at is None
            or self.decision != self.status
            or self.decision_artifact is None
            or self.decision_digest is None
            or self.decided_at is None
        ):
            raise ValueError("decided review requires complete matching decision data")
        if self.decision_artifact is not None and (
            self.decision_artifact.artifact_type != "human_review_decision"
            or self.decision_artifact.sha256 != self.decision_digest
        ):
            raise ValueError("review decision artifact and digest must match")
        return self


class HumanReviewDecision(_FrozenAuditModel):
    review_id: str = Field(pattern=r"^review_[0-9a-f]{16}$")
    decision: HumanReviewDecisionType
    reason: str = Field(min_length=1, max_length=1_000)
    reviewer: AuditActorReference
    decided_at: AwareDatetime


class AuditCheckpoint(_FrozenAuditModel):
    schema_version: Literal["cora.audit-checkpoint.v1"] = "cora.audit-checkpoint.v1"
    checkpoint_id: UUID
    source_trace_id: str = Field(min_length=1, max_length=256)
    state_artifact: AuditArtifactReference
    state_digest: Sha256Digest
    status: CheckpointStatus
    review_id: str | None = Field(
        default=None,
        pattern=r"^review_[0-9a-f]{16}$",
    )
    created_at: AwareDatetime
    authorized_at: AwareDatetime | None = None
    resumption_trace_id: str | None = Field(default=None, min_length=1, max_length=256)
    claimed_at: AwareDatetime | None = None
    lease_expires_at: AwareDatetime | None = None
    consumed_at: AwareDatetime | None = None
    version: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_checkpoint_state(self) -> "AuditCheckpoint":
        if (
            self.state_artifact.artifact_type != "checkpoint"
            or self.state_artifact.sha256 != self.state_digest
        ):
            raise ValueError("checkpoint artifact and state digest must match")
        if self.status == "interrupted" and (
            self.authorized_at is not None
            or self.resumption_trace_id is not None
            or self.claimed_at is not None
            or self.lease_expires_at is not None
            or self.consumed_at is not None
        ):
            raise ValueError("interrupted checkpoint cannot be authorized or consumed")
        if self.status == "authorized" and (
            self.authorized_at is None
            or self.review_id is None
            or self.resumption_trace_id is not None
            or self.claimed_at is not None
            or self.lease_expires_at is not None
            or self.consumed_at is not None
        ):
            raise ValueError("authorized checkpoint contains invalid transition data")
        if self.status == "resuming" and (
            self.authorized_at is None
            or self.review_id is None
            or self.resumption_trace_id is None
            or self.claimed_at is None
            or self.lease_expires_at is None
            or self.consumed_at is not None
        ):
            raise ValueError("resuming checkpoint requires a complete active lease")
        if self.status == "consumed" and (
            self.authorized_at is None
            or self.review_id is None
            or self.resumption_trace_id is None
            or self.claimed_at is None
            or self.lease_expires_at is None
            or self.consumed_at is None
        ):
            raise ValueError("consumed checkpoint requires complete transition data")
        if (
            self.claimed_at is not None
            and self.lease_expires_at is not None
            and self.lease_expires_at <= self.claimed_at
        ):
            raise ValueError("checkpoint lease must expire after it is claimed")
        return self


class AuditBundle(_FrozenAuditModel):
    """Authenticated export of one verified workflow trace."""

    schema_version: Literal["cora.audit-bundle.v1"] = "cora.audit-bundle.v1"
    export_id: UUID
    trace_id: str = Field(min_length=1, max_length=256)
    events: tuple[AuditEventEnvelope, ...] = Field(max_length=1_000_000)
    verification: AuditChainVerification
    anchor: AuditChainAnchor | None = None
    exporter_actor_hmac: Sha256Digest
    reason_digest: Sha256Digest
    exported_at: AwareDatetime
    key_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    bundle_digest: Sha256Digest
    bundle_mac: Sha256Digest

    @model_validator(mode="after")
    def _validate_bundle(self) -> "AuditBundle":
        if not self.events:
            raise ValueError("audit bundle requires at least one event")
        if not self.verification.valid:
            raise ValueError("audit bundle requires a valid chain verification")
        if self.verification.trace_id != self.trace_id:
            raise ValueError("audit bundle trace does not match verification")
        return self


class AuditExportReceipt(_FrozenAuditModel):
    export_id: UUID
    trace_id: str = Field(min_length=1, max_length=256)
    bundle_artifact: AuditArtifactReference
    bundle_digest: Sha256Digest
    exported_at: AwareDatetime


class AuditRecoveryVerification(_FrozenAuditModel):
    trace_id: str = Field(min_length=1, max_length=256)
    event_count: int = Field(ge=1)
    artifact_count: int = Field(ge=0)
    head_event_mac: Sha256Digest
    anchor_id: UUID
    verified_at: AwareDatetime


def utc_now() -> datetime:
    """Return an aware UTC timestamp; isolated for deterministic repository tests."""
    from datetime import UTC

    return datetime.now(UTC)
