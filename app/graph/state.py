import operator
from datetime import date
from typing import Annotated, List, Literal, Optional, TypedDict

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from app.evidence.assembler import EvidencePackage
from app.core.types import RiskLevel, SensitivityLevel, Sha256Digest
from app.retrieval.models import ContractClauseRecord
from app.documents.models import UploadedDocumentChunkRecord, UploadedDocumentContext



# ==========================================
# 1. Strict Pydantic Models (Validation Layer)
# ==========================================

class AccessScope(BaseModel):
    accessible_departments: List[str] = Field(default_factory=list)
    max_sensitivity: SensitivityLevel = 'public'

class UserContext(BaseModel):
    user_id: str
    tenant_id: Optional[str] = None
    roles: List[str]
    department: str
    is_authorized: bool = False
    access_scope: Optional[AccessScope] = None  # populated by auth/governance, read by retrieval


class RetrievalConstraints(BaseModel):
    departments: List[str] = Field(default_factory=list)
    vendors: List[str] = Field(default_factory=list)
    expiring_before: Optional[date] = None
    clause_types: List[str] = Field(default_factory=list)
    selected_tools: List[str] = Field(default_factory=list)
    # False only when a PDF is attached and the question is about that PDF
    # alone; Retrieval then searches the upload and skips the contract database.
    search_institutional_contracts: bool = True
    # Contracts the previous answer cited, set only when a follow-up refers to
    # them ("which law governs it?"). Governance scope still applies on top.
    document_ids: List[str] = Field(default_factory=list, max_length=20)
    # Also search full contract text (contract_passages): set when the question
    # is not about a specific labelled CUAD clause category.
    search_full_text: bool = False


class ConversationTurn(BaseModel):
    """One earlier message of the same chat thread, supplied by the browser.

    Untrusted, like the question itself: used only to resolve references in a
    follow-up, never as evidence.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: str = Field(max_length=4_000)
    citation_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=50)


class GovernanceMetadata(BaseModel):
    policy_decisions_made: List[str] = Field(default_factory=list)
    is_compliant: bool = False
    rejection_reason: Optional[str] = None
    policy_source: Optional[Literal['repository', 'yaml_bootstrap']] = None
    policy_activation_id: Optional[str] = None
    policy_digest: Optional[Sha256Digest] = None
    policy_key_id: Optional[str] = None


PlanningStatus = Literal['ready', 'failed']


class PlanningMetadata(BaseModel):
    """Immutable Planner outcome used by fail-closed graph routing."""

    model_config = ConfigDict(extra='forbid', frozen=True, str_strip_whitespace=True)

    status: PlanningStatus
    failure_reason: Optional[str] = Field(default=None, min_length=1, max_length=1_000)

    @model_validator(mode='after')
    def _validate_status_contract(self) -> 'PlanningMetadata':
        if self.status == 'ready' and self.failure_reason is not None:
            raise ValueError('ready planning metadata cannot include a failure reason')
        if self.status == 'failed' and self.failure_reason is None:
            raise ValueError('failed planning metadata requires a failure reason')
        return self


CriticDecision = Literal['approve', 'revise', 'retrieve_more', 'block', 'escalate']


class WriterClaim(BaseModel):
    """One fact the Writer stated, with the evidence IDs it cites for it.

    Structured Writer output is already segmented into facts, so the Critic
    can verify each claim against exactly the excerpts cited for it.
    """

    model_config = ConfigDict(extra='forbid', frozen=True, str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=3_000)
    citation_ids: tuple[str, ...] = Field(min_length=1, max_length=6)


ClaimSupport = Literal[
    'supported',          # the cited excerpt states the claim
    'partially_supported',  # part of the claim is not in the cited excerpt
    'unsupported',        # the cited excerpt does not state the claim
    'contradicted',       # the cited excerpt states something different
    'unverifiable',       # the excerpt cannot confirm or deny (e.g. redacted)
]


class ClaimVerdict(BaseModel):
    """The Critic's finding for one Writer claim; stored with the verdict."""

    model_config = ConfigDict(extra='forbid', frozen=True, str_strip_whitespace=True)

    claim_index: int = Field(ge=0, le=99)
    support: ClaimSupport
    reason: str = Field(default='', max_length=400)


class CriticAssessment(BaseModel):
    """Unsealed Critic assessment returned by deterministic or LLM review."""

    model_config = ConfigDict(extra='forbid', frozen=True, str_strip_whitespace=True)

    decision: CriticDecision
    issues: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    grounding_ok: bool = False
    citations_ok: bool = False
    policy_ok: bool = False
    leakage_ok: bool = False
    revision_instructions: tuple[str, ...] = Field(default_factory=tuple, max_length=20)
    retrieval_query: Optional[str] = Field(default=None, min_length=1, max_length=2_000)
    # Per-claim findings (empty for deterministic or legacy whole-draft review).
    claim_verdicts: tuple[ClaimVerdict, ...] = Field(default_factory=tuple, max_length=100)

    @model_validator(mode='after')
    def _validate_decision_contract(self) -> 'CriticAssessment':
        checks = (
            self.grounding_ok,
            self.citations_ok,
            self.policy_ok,
            self.leakage_ok,
        )
        if self.decision == 'approve':
            if not all(checks):
                raise ValueError('approve requires every Critic check to pass')
            if self.issues or self.revision_instructions or self.retrieval_query:
                raise ValueError('approve cannot include issues or corrective guidance')
        elif self.decision == 'revise':
            if not self.issues or not self.revision_instructions:
                raise ValueError('revise requires issues and revision instructions')
            if self.retrieval_query is not None:
                raise ValueError('revise cannot include a retrieval query')
            if not self.policy_ok or not self.leakage_ok:
                raise ValueError('policy or leakage failures cannot be revised by Writer')
        elif self.decision == 'retrieve_more':
            if not self.issues or not self.retrieval_query:
                raise ValueError('retrieve_more requires issues and a retrieval query')
            if self.revision_instructions:
                raise ValueError('retrieve_more cannot include revision instructions')
            if not self.policy_ok or not self.leakage_ok:
                raise ValueError('policy or leakage failures cannot trigger retrieval')
        else:
            if not self.issues:
                raise ValueError('block or escalate requires at least one issue')
            if self.revision_instructions or self.retrieval_query:
                raise ValueError('terminal Critic decisions cannot include corrective guidance')
        return self


class CriticVerdict(CriticAssessment):
    """Application-sealed Critic result that controls post-Writer routing."""

    review_mac: Optional[Sha256Digest] = None
    review_key_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r'^[A-Za-z0-9._-]+$',
    )

    @model_validator(mode='after')
    def _validate_sealed_verdict(self) -> 'CriticVerdict':
        has_seal = self.review_mac is not None and self.review_key_id is not None
        has_partial_seal = (self.review_mac is None) != (self.review_key_id is None)
        if has_partial_seal:
            raise ValueError('review MAC and key identifier must be supplied together')
        if self.decision == 'approve' and not has_seal:
            raise ValueError('approve requires an application-generated review MAC')
        if self.decision != 'approve' and has_seal:
            raise ValueError('only approve may include a review MAC')
        return self


WriterStatus = Literal['generated', 'insufficient_evidence', 'blocked', 'failed']
WriterResponseType = Literal[
    'summary', 'comparison', 'obligations', 'report', 'insufficient_evidence'
]


class WriterMetadata(BaseModel):
    """Immutable generation metadata handed from Writer to the Critic."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    status: WriterStatus
    response_type: Optional[WriterResponseType] = None
    citations_used: tuple[str, ...] = Field(default_factory=tuple)
    evidence_sufficient: bool = False
    failure_reason: Optional[str] = None
    render_contract_version: Optional[Literal['cora.writer-claims.v1']] = None
    # The facts in the draft, each with its citations; set for structured
    # output so the Critic verifies claim by claim.
    claims: tuple[WriterClaim, ...] = Field(default_factory=tuple, max_length=100)

    @model_validator(mode='after')
    def _validate_status_contract(self) -> 'WriterMetadata':
        if self.status == 'generated':
            if not self.evidence_sufficient or not self.citations_used:
                raise ValueError(
                    'generated Writer metadata requires sufficient cited evidence'
                )
            if self.response_type in (None, 'insufficient_evidence'):
                raise ValueError('generated Writer metadata requires a response type')
            if self.failure_reason is not None:
                raise ValueError('generated Writer metadata cannot contain a failure reason')
            if self.claims and not {c for claim in self.claims for c in claim.citation_ids} <= set(self.citations_used):
                raise ValueError('claims may only cite citations the draft declares')
        elif self.status == 'insufficient_evidence':
            if self.evidence_sufficient or self.citations_used:
                raise ValueError('insufficient evidence cannot include grounded citations')
            if self.response_type != 'insufficient_evidence' or not self.failure_reason:
                raise ValueError(
                    'insufficient evidence requires its response type and a reason'
                )
            if self.render_contract_version is not None:
                raise ValueError(
                    'insufficient evidence cannot include a render contract'
                )
        else:
            if self.evidence_sufficient or self.citations_used or self.claims:
                raise ValueError('blocked or failed generation cannot include citations')
            if self.response_type is not None or not self.failure_reason:
                raise ValueError(
                    'blocked or failed generation requires only a failure reason'
                )
            if self.render_contract_version is not None:
                raise ValueError(
                    'blocked or failed generation cannot include a render contract'
                )
        return self


HumanReviewStatus = Literal['pending']


class HumanReviewRequest(BaseModel):
    """Immutable handoff contract for future durable human-review infrastructure."""

    model_config = ConfigDict(extra='forbid', frozen=True, str_strip_whitespace=True)

    review_id: str = Field(pattern=r'^review_[0-9a-f]{16}$')
    trace_id: str = Field(min_length=1, max_length=256)
    status: HumanReviewStatus = 'pending'
    reason: str = Field(min_length=1, max_length=1_000)
    issues: tuple[str, ...] = Field(default_factory=tuple, min_length=1, max_length=20)
    reviewed_content_digest: Optional[Sha256Digest] = None
    requested_at: AwareDatetime



class AuditRecord(BaseModel):
    node_name: str
    action: str
    tools_invoked: List[str] = Field(default_factory=list)
    records_accessed: List[str] = Field(default_factory=list)
    policy_decisions: List[str] = Field(default_factory=list)
    artifact_digests: dict[str, Sha256Digest] = Field(default_factory=dict)
    timestamp: str  # ISO 8601, set by each node



# ==========================================
# 2. Mem0 Session Memory (Non-Authoritative)
# ==========================================

class ClauseMatchCount(BaseModel):
    """How many contracts in governed scope hold the requested clause categories.

    Computed by Retrieval with the same governed filters as the search itself,
    so a list answer can say how many contracts match instead of implying its
    examples are the complete set. Only counts, never content.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    clause_types: tuple[str, ...] = Field(min_length=1)
    documents: int = Field(ge=0)


class SessionMemory(BaseModel):
    """
    WARNING: NON-AUTHORITATIVE STORAGE.
    This model stores conversational continuity (e.g., ongoing workflows, preferences).
    It MUST NEVER be used to bypass institutional databases, evidence repositories, 
    or RBAC checks.
    """
    session_id: str
    recent_context: List[str] = Field(default_factory=list)


# ==========================================
# 3. LangGraph Root State (Routing Layer)
# ==========================================


class GraphState(TypedDict):
    # Core Request
    trace_id: str
    user_query: str
    active_retrieval_query: Optional[str]
    user_context: UserContext
    retrieval_constraints: Optional[RetrievalConstraints]
    planning_metadata: Optional[PlanningMetadata]
    critic_verdict: Optional[CriticVerdict]
    human_review_request: Optional[HumanReviewRequest]
    revision_count: int   # guard against infinite revise loops
    uploaded_document: Optional[UploadedDocumentContext]



# 1. Planner Outputs
    # Gates how much evidence Critic requires before approving output
    risk_level: Optional[RiskLevel]
    execution_plan: Optional[List[str]]

# 2. Retrieval & Evidence
    # Raw, governed retrieval output. Evidence Assembly will later convert these
    # rows into EvidencePackage objects; do not accumulate across turns.
    retrieved_clauses: List[ContractClauseRecord]
    retrieved_upload_chunks: List[UploadedDocumentChunkRecord]
    # True when the search itself failed (database or embedding outage), as
    # opposed to finding nothing; the Writer then reports a temporary fault
    # instead of telling the user no matching contract exists.
    retrieval_failed: bool
    # Set for corpus-wide clause-category questions ("which contracts have a
    # non-compete clause?"); None otherwise. Rebuilt on every retrieval.
    clause_match_count: Optional[ClauseMatchCount]
    # Overwrite (no operator.add) — enforces strict per-query grounding.
    # Do NOT annotate with operator.add: evidence must be rebuilt fresh each query,
    # never accumulated across turns.
    evidence_packages: List[EvidencePackage]        # seeded to [] at entry

# 3. Generation & Verification
    draft_response: Optional[str]
    writer_metadata: Optional[WriterMetadata]
    governance_metadata: Optional[GovernanceMetadata]
    final_response: Optional[str]

# 4. Audit & Observability
    # operator.add ensures every node appends its actions to the log,
    # enabling full reconstruction of what was accessed and why.
    audit_trace: Annotated[List[AuditRecord], operator.add]
    
    # 5. Memory
    memory: Optional[SessionMemory]
    # Earlier turns of this thread (oldest first) and the question as typed;
    # the Contextualizer rewrites user_query into a standalone question.
    conversation_history: List[ConversationTurn]
    original_user_query: Optional[str]
    focus_document_ids: List[str]
    # Chat model chosen in the UI (catalogue id); None means the default. Used
    # by the Contextualizer, Planner and Writer only; the Critic always
    # verifies with the default model so the answering model never grades itself.
    model_id: Optional[str]
