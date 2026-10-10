"""Strict, data-minimized contracts for the presentation chat API."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


ChatMode = Literal["governed"]


class ChatHistoryTurn(BaseModel):
    """One earlier message of the thread, used only to resolve follow-ups."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(max_length=4_000)
    citation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=50)


class ChatRequest(BaseModel):
    """The only browser-controlled values accepted by the chat boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=4_000)
    thread_id: UUID
    document_id: UUID | None = None
    # Earlier turns of this thread, oldest first. Untrusted like the message:
    # the Contextualizer uses them only to rewrite a follow-up ("which law
    # governs it?") into a standalone question; they are never evidence.
    history: tuple[ChatHistoryTurn, ...] = Field(default_factory=tuple, max_length=12)
    # Catalogue id of the chat model chosen in the UI; None means the default.
    # Validated against the server's catalogue by the route (never trusted as-is).
    model_id: str | None = Field(default=None, max_length=100, pattern=r"^[A-Za-z0-9._:/-]+$")


class ChatCitationReference(BaseModel):
    """A minimized source reference; clause text remains inside governed state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    citation_id: str = Field(min_length=1, max_length=512)
    source_kind: Literal["institutional_contract", "user_upload"]
    document_id: str = Field(min_length=1, max_length=512)
    document_name: str | None = Field(default=None, max_length=1_000)
    clause_type: str | None = Field(default=None, max_length=512)
    page_number: int | None = Field(default=None, ge=1)
    chunk_ordinal: int | None = Field(default=None, ge=0)


ChatOutcome = Literal[
    "completed",
    "governance_denied",
    "insufficient_evidence",
    "blocked",
    "human_review",
]


class ChatClaimVerdict(BaseModel):
    """The Critic's finding for one claim of an approved answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0)
    text: str = Field(min_length=1, max_length=3_000)
    support: Literal[
        "supported", "partially_supported", "unsupported", "contradicted", "unverifiable"
    ]
    reason: str = Field(default="", max_length=400)


class ChatModelReference(BaseModel):
    """The chat model that produced the answer (the Critic always uses the default)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=100)
    label: str = Field(min_length=1, max_length=80)
    default: bool


class ChatModelOption(ChatModelReference):
    """One entry of the public model list."""

    provider: str | None = Field(default=None, max_length=40)


class ChatVerification(BaseModel):
    """How the answer was checked before publication (shown under the answer).

    Claim texts and reasons are included only for approved answers; for a
    blocked or escalated draft they would describe content the user must not see.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["approve", "revise", "retrieve_more", "block", "escalate"]
    verification_source: Literal["deterministic", "claim_verifier", "llm_gateway"]
    grounding_ok: bool
    citations_ok: bool
    policy_ok: bool
    leakage_ok: bool
    risk_level: Literal["Low", "Medium", "High", "Critical"] | None = None
    revision_count: int = Field(ge=0)
    evidence_document_count: int = Field(ge=0)
    claims: tuple[ChatClaimVerdict, ...] = Field(default_factory=tuple, max_length=100)


class ChatResponse(BaseModel):
    """Only publication-safe output and operational transparency leave the API."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str = Field(min_length=1)
    trace_id: UUID
    mode: ChatMode
    outcome: ChatOutcome
    policy_compliant: bool | None
    policy_source: Literal["repository", "yaml_bootstrap"] | None = None
    retrieval_tools: tuple[str, ...] = Field(default_factory=tuple)
    retrieved_record_count: int = Field(ge=0)
    audit_event_count: int = Field(ge=0)
    citations: tuple[ChatCitationReference, ...] = Field(default_factory=tuple)
    trace_url: str | None = Field(default=None, max_length=4_096)
    verification: ChatVerification | None = None
    model: ChatModelReference | None = None


class DocumentUploadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: UUID
    sanitized_filename: str
    status: Literal["ready"]
    page_count: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    expires_at: AwareDatetime


class ChatStreamStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["cora.chat-stream.v1"] = "cora.chat-stream.v1"
    trace_id: UUID
    sequence_number: int = Field(ge=1)
    event_type: Literal[
        "run_started",
        "node_started",
        "node_completed",
        "route_selected",
        "run_completed",
        "run_failed",
    ]
    node_name: str | None = None
    status: Literal["started", "succeeded", "failed", "blocked"]
    occurred_at: AwareDatetime
    safe_details: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )
