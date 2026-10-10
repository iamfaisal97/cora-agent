"""Strict, content-free contracts for exported operational telemetry."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.types import RiskLevel, SensitivityLevel, Sha256Digest


TelemetryComponent = Literal[
    "workflow",
    "contextualizer",
    "planner",
    "governance",
    "retrieval",
    "evidence",
    "writer",
    "critic",
    "routing",
    "finalizer",
    "human_review",
    "policy",
    "document",
]
TelemetryOutcome = Literal[
    "success",
    "published",
    "completed",
    "governance_rejected",
    "rejected",
    "blocked",
    "failed",
    "escalated",
    "insufficient_evidence",
    "no_response",
]
TelemetryFailureCode = Literal[
    "planning_failed",
    "authorization_missing",
    "governance_rejected",
    "governance_failed",
    "retrieval_plan_invalid",
    "retrieval_failed",
    "evidence_invalid",
    "evidence_insufficient",
    "writer_blocked",
    "writer_failed",
    "critic_blocked",
    "critic_escalated",
    "correction_limit_exhausted",
    "integrity_validation_failed",
    "human_review_required",
    "policy_failed",
]
TelemetryRoute = Literal[
    "governance",
    "governance_rejection",
    "retrieval",
    "writer",
    "planner",
    "finalizer",
    "human_review",
]
RetrievalStrategy = Literal["sql", "rag", "hybrid"]
AnalysisSource = Literal["deterministic_heuristic", "llm_gateway"]
GenerationMode = Literal["json_schema", "json_object", "deterministic"]
WriterResponseType = Literal[
    "summary",
    "comparison",
    "obligations",
    "report",
    "insufficient_evidence",
]
CriticDecision = Literal["approve", "revise", "retrieve_more", "block", "escalate"]

_SUPPORTED_TOOLS = frozenset(
    {
        "search_contracts",
        "semantic_clause_search",
        "hybrid_clause_search",
        "full_text_search",
    }
)


class TraceMetadata(BaseModel):
    """Allowlisted Langfuse metadata that cannot carry institutional content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component: TelemetryComponent
    outcome: TelemetryOutcome | None = None
    failure_code: TelemetryFailureCode | None = None
    error_type: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z_][A-Za-z0-9_.]*$",
    )
    risk_level: RiskLevel | None = None
    analysis_source: AnalysisSource | None = None
    retrieval_strategy: RetrievalStrategy | None = None
    selected_tools: tuple[str, ...] = Field(default_factory=tuple, max_length=3)
    route: TelemetryRoute | None = None
    authorized: bool | None = None
    governance_compliant: bool | None = None
    unrestricted_scope: bool | None = None
    sensitivity_ceiling: SensitivityLevel | None = None
    department_scope_count: int | None = Field(default=None, ge=0)
    department_filter_applied: bool | None = None
    sensitivity_filter_applied: bool | None = None
    vendor_filter_applied: bool | None = None
    expiration_filter_applied: bool | None = None
    clause_type_filter_applied: bool | None = None
    document_filter_applied: bool | None = None
    metadata_filter_applied: bool | None = None
    filename_filter_applied: bool | None = None
    request_limit: int | None = Field(default=None, ge=0, le=10_000)
    input_record_count: int | None = Field(default=None, ge=0)
    candidate_count: int | None = Field(default=None, ge=0)
    lexical_candidate_count: int | None = Field(default=None, ge=0)
    semantic_candidate_count: int | None = Field(default=None, ge=0)
    overlap_count: int | None = Field(default=None, ge=0)
    result_count: int | None = Field(default=None, ge=0)
    deduplicated_count: int | None = Field(default=None, ge=0)
    unique_document_count: int | None = Field(default=None, ge=0)
    citation_count: int | None = Field(default=None, ge=0)
    evidence_character_count: int | None = Field(default=None, ge=0)
    response_character_count: int | None = Field(default=None, ge=0)
    response_type: WriterResponseType | None = None
    generation_mode: GenerationMode | None = None
    gateway_attempt_count: int | None = Field(default=None, ge=1, le=10)
    gateway_retried: bool | None = None
    gateway_exhausted: bool | None = None
    evidence_sufficient: bool | None = None
    format_valid: bool | None = None
    grounding_ok: bool | None = None
    citations_ok: bool | None = None
    policy_ok: bool | None = None
    leakage_ok: bool | None = None
    critic_decision: CriticDecision | None = None
    evidence_required: int | None = Field(default=None, ge=0)
    correction_count: int | None = Field(default=None, ge=0)
    correction_limit: int | None = Field(default=None, ge=0)
    correction_limit_exhausted: bool | None = None
    review_key_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    review_key_match: bool | None = None
    review_mac_valid: bool | None = None
    publication_approved: bool | None = None
    human_review_status: Literal["pending"] | None = None
    issue_count: int | None = Field(default=None, ge=0)
    claim_count: int | None = Field(default=None, ge=0)
    unsupported_claim_count: int | None = Field(default=None, ge=0)
    audit_event_count: int | None = Field(default=None, ge=0)
    policy_stage: Literal[
        "upload", "parse", "index", "compile", "review", "activate", "load"
    ] | None = None
    policy_document_count: int | None = Field(default=None, ge=0)
    policy_chunk_count: int | None = Field(default=None, ge=0)
    policy_rule_count: int | None = Field(default=None, ge=0)
    record_hmacs: tuple[Sha256Digest, ...] = Field(default_factory=tuple, max_length=100)
    artifact_hmac: Sha256Digest | None = None

    @field_validator("selected_tools")
    @classmethod
    def _validate_selected_tools(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(value not in _SUPPORTED_TOOLS for value in values):
            raise ValueError("selected_tools contains an unsupported retrieval tool")
        return values

    def export(self) -> dict[str, object]:
        """Return compact JSON-compatible metadata for Langfuse."""
        return self.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
