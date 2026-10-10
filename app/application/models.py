"""Strict application-store contracts for sessions, uploads, and safe run data."""

from __future__ import annotations

import re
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

from app.core.types import Sha256Digest


DocumentStatus = Literal["uploaded", "indexing", "ready", "claimed", "failed"]
WorkflowRunStatus = Literal["running", "completed", "failed", "interrupted"]
WorkflowOutcome = Literal[
    "completed",
    "governance_denied",
    "insufficient_evidence",
    "blocked",
    "human_review",
    "failed",
    "interrupted",
]
WorkflowEventType = Literal[
    "run_started",
    "node_started",
    "node_completed",
    "route_selected",
    "run_completed",
    "run_failed",
]
WorkflowEventStatus = Literal["started", "succeeded", "failed", "blocked"]
SafeEventValue = str | int | float | bool | None
_UNSAFE_EVENT_KEY_FRAGMENTS = (
    "authorization",
    "chunk_text",
    "clause_text",
    "cookie",
    "document_text",
    "evidence",
    "header",
    "password",
    "prompt",
    "query",
    "response",
    "secret",
    "token",
)


class _FrozenDict(dict):
    @staticmethod
    def _immutable(*args, **kwargs):
        raise TypeError("safe workflow details are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable


class _FrozenApplicationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


def _validate_roles(values: tuple[str, ...]) -> tuple[str, ...]:
    if len(set(values)) != len(values):
        raise ValueError("roles must be unique")
    if any(not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value) for value in values):
        raise ValueError("roles must be canonical snake_case identifiers")
    return values


class ApplicationUser(_FrozenApplicationModel):
    user_id: UUID
    username_normalized: str = Field(
        min_length=3,
        max_length=254,
        pattern=r"^[a-z0-9][a-z0-9._%+@-]{1,252}[a-z0-9]$",
    )
    display_name: str = Field(min_length=1, max_length=200)
    password_hash: str = Field(min_length=20, max_length=512)
    governance_roles: tuple[str, ...] = Field(min_length=1, max_length=20)
    application_roles: tuple[str, ...] = Field(
        default=("chat_user",), min_length=1, max_length=20
    )
    department: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=256)
    is_active: bool = True
    created_at: AwareDatetime
    updated_at: AwareDatetime

    @field_validator("username_normalized")
    @classmethod
    def _validate_username_separator(cls, value: str) -> str:
        if value.count("@") > 1:
            raise ValueError("username may contain at most one @ separator")
        return value

    _validate_governance_roles = field_validator("governance_roles")(
        _validate_roles
    )
    _validate_application_roles = field_validator("application_roles")(
        _validate_roles
    )

    @model_validator(mode="after")
    def _validate_timestamps(self) -> "ApplicationUser":
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not precede created_at")
        return self


class InviteRecord(_FrozenApplicationModel):
    invite_id: UUID
    token_hash: Sha256Digest
    display_name: str | None = Field(default=None, min_length=1, max_length=200)
    governance_roles: tuple[str, ...] = Field(min_length=1, max_length=20)
    application_roles: tuple[str, ...] = Field(
        default=("chat_user",), min_length=1, max_length=20
    )
    department: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=256)
    created_by_hmac: Sha256Digest
    created_at: AwareDatetime
    expires_at: AwareDatetime
    redeemed_at: AwareDatetime | None = None
    redeemed_user_id: UUID | None = None

    _validate_governance_roles = field_validator("governance_roles")(
        _validate_roles
    )
    _validate_application_roles = field_validator("application_roles")(
        _validate_roles
    )

    @model_validator(mode="after")
    def _validate_lifecycle(self) -> "InviteRecord":
        if self.expires_at <= self.created_at:
            raise ValueError("invite expiry must follow creation")
        if (self.redeemed_at is None) != (self.redeemed_user_id is None):
            raise ValueError("redeemed_at and redeemed_user_id must be set together")
        if self.redeemed_at is not None and self.redeemed_at < self.created_at:
            raise ValueError("invite redemption cannot precede creation")
        return self


class SessionRecord(_FrozenApplicationModel):
    token_hash: Sha256Digest
    user_id: UUID
    issued_at: AwareDatetime
    expires_at: AwareDatetime
    last_seen_at: AwareDatetime
    revoked_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _validate_lifecycle(self) -> "SessionRecord":
        if self.expires_at <= self.issued_at:
            raise ValueError("session expiry must follow issue time")
        if self.last_seen_at < self.issued_at:
            raise ValueError("last_seen_at cannot precede issue time")
        if self.revoked_at is not None and self.revoked_at < self.issued_at:
            raise ValueError("revocation cannot precede issue time")
        return self


class UploadedDocument(_FrozenApplicationModel):
    document_id: UUID
    owner_user_id: UUID
    thread_id: UUID
    sanitized_filename: str = Field(min_length=1, max_length=255)
    media_type: Literal["application/pdf"] = "application/pdf"
    size_bytes: int = Field(ge=1, le=52_428_800)
    content_sha256: Sha256Digest
    status: DocumentStatus = "uploaded"
    page_count: int | None = Field(default=None, ge=1)
    chunk_count: int | None = Field(default=None, ge=0)
    failure_code: str | None = Field(default=None, min_length=1, max_length=128)
    claimed_trace_id: UUID | None = None
    claimed_at: AwareDatetime | None = None
    created_at: AwareDatetime
    expires_at: AwareDatetime

    @model_validator(mode="after")
    def _validate_lifecycle(self) -> "UploadedDocument":
        if self.expires_at <= self.created_at:
            raise ValueError("document expiry must follow creation")
        if self.status in {"ready", "claimed"}:
            if self.page_count is None or self.chunk_count is None:
                raise ValueError("indexed documents require page and chunk counts")
            if self.failure_code is not None:
                raise ValueError("indexed documents cannot contain a failure code")
        elif self.status == "failed":
            if self.failure_code is None:
                raise ValueError("failed documents require a failure code")
        elif self.failure_code is not None:
            raise ValueError("non-failed documents cannot contain a failure code")
        if self.status == "claimed":
            if self.claimed_trace_id is None or self.claimed_at is None:
                raise ValueError("claimed documents require claim identity and time")
        elif self.claimed_trace_id is not None or self.claimed_at is not None:
            raise ValueError("only claimed documents may contain claim metadata")
        return self


class UploadedDocumentChunk(_FrozenApplicationModel):
    chunk_id: UUID
    document_id: UUID
    page_number: int = Field(ge=1)
    chunk_ordinal: int = Field(ge=0)
    section_heading: str | None = Field(default=None, max_length=500)
    chunk_text: str = Field(min_length=1, max_length=20_000)
    plaintext_sha256: Sha256Digest
    embedding: tuple[float, ...] = Field(min_length=1024, max_length=1024)
    created_at: AwareDatetime


class WorkflowRun(_FrozenApplicationModel):
    trace_id: UUID
    owner_user_id: UUID
    thread_id: UUID
    status: WorkflowRunStatus = "running"
    outcome: WorkflowOutcome | None = None
    started_at: AwareDatetime
    completed_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _validate_lifecycle(self) -> "WorkflowRun":
        if self.status == "running":
            if self.outcome is not None or self.completed_at is not None:
                raise ValueError("running workflows cannot have a terminal outcome")
        elif self.outcome is None or self.completed_at is None:
            raise ValueError("terminal workflows require outcome and completion time")
        elif self.completed_at < self.started_at:
            raise ValueError("workflow completion cannot precede start")
        return self


class WorkflowEvent(_FrozenApplicationModel):
    schema_version: Literal["cora.run-event.v1"] = "cora.run-event.v1"
    event_id: UUID
    trace_id: UUID
    sequence_number: int = Field(ge=1)
    event_type: WorkflowEventType
    node_name: str | None = Field(
        default=None, max_length=64, pattern=r"^[a-z][a-z0-9_]{0,63}$"
    )
    status: WorkflowEventStatus
    occurred_at: AwareDatetime
    safe_details: dict[str, SafeEventValue] = Field(default_factory=dict)

    @field_validator("safe_details")
    @classmethod
    def _validate_safe_details(
        cls, value: dict[str, SafeEventValue]
    ) -> dict[str, SafeEventValue]:
        if len(value) > 30:
            raise ValueError("safe event details may contain at most 30 entries")
        for key, item in value.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", key):
                raise ValueError("safe event detail keys must be canonical identifiers")
            if any(fragment in key for fragment in _UNSAFE_EVENT_KEY_FRAGMENTS):
                raise ValueError(
                    "safe event details cannot contain raw content or credentials"
                )
            if isinstance(item, str) and len(item) > 500:
                raise ValueError("safe event detail strings may not exceed 500 characters")
        return _FrozenDict(value)


def utc_now() -> datetime:
    from datetime import UTC

    return datetime.now(UTC)
