"""Strict, data-minimized contracts for the presentation chat API."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    """The only browser-controlled values accepted by the chat boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=4_000)
    thread_id: UUID


class ChatCitationReference(BaseModel):
    """A minimized source reference; clause text remains inside governed state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    citation_id: str = Field(min_length=1, max_length=512)
    document_id: str = Field(min_length=1, max_length=512)
    document_name: str | None = Field(default=None, max_length=1_000)
    clause_type: str = Field(min_length=1, max_length=512)


ChatOutcome = Literal[
    "completed",
    "governance_denied",
    "insufficient_evidence",
    "blocked",
    "human_review",
]


class ChatResponse(BaseModel):
    """Only publication-safe output and operational transparency leave the API."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str = Field(min_length=1)
    trace_id: UUID
    outcome: ChatOutcome
    policy_compliant: bool
    policy_source: Literal["repository", "yaml_bootstrap"] | None = None
    retrieval_tools: tuple[str, ...] = Field(default_factory=tuple)
    retrieved_record_count: int = Field(ge=0)
    audit_event_count: int = Field(ge=0)
    citations: tuple[ChatCitationReference, ...] = Field(default_factory=tuple)
