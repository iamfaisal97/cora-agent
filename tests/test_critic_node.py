import json
from datetime import datetime, timezone
from uuid import UUID

import httpx
import pytest
from openai import APITimeoutError, BadRequestError, OpenAIError
from pydantic import ValidationError

from app.core.config import settings
from app.core.integrity import review_mac
from app.documents.models import UploadedDocumentChunkRecord, UploadedDocumentContext
from app.evidence.assembler import EvidenceAssembler, EvidencePackage
from app.graph.nodes.critic import (
    _bounded_verdict,
    _build_critic_messages,
    _generate_critic_verdict,
    critic_node,
)
from app.graph.nodes.finalizer import CRITIC_BLOCKED_RESPONSE, finalizer_node
from app.graph.nodes.human_review import HUMAN_REVIEW_RESPONSE, human_review_node
from app.graph.nodes.writer import INSUFFICIENT_EVIDENCE_RESPONSE
from app.graph.state import (
    AccessScope,
    CriticVerdict,
    GovernanceMetadata,
    UserContext,
    WriterMetadata,
)
from app.retrieval.models import ContractClauseRecord


def _record(index: int) -> ContractClauseRecord:
    return ContractClauseRecord(
        id=index,
        document_id=f"doc-{index}",
        filename=f"doc-{index}.pdf",
        document_name=f"Agreement {index}",
        clause_type="termination",
        clause_text=f"Clause {index} requires written notice.",
        answer_label="Yes",
        source_row=index + 1,
        source_column="Termination-Answer",
        metadata={"department": "Physics", "sensitivity": "internal"},
        created_at=datetime(2026, 1, index, tzinfo=timezone.utc),
    )


def _package(count: int = 1) -> EvidencePackage:
    return EvidenceAssembler().assemble([_record(i) for i in range(1, count + 1)])


def _user() -> UserContext:
    return UserContext(
        user_id="faculty-1",
        roles=["faculty"],
        department="Physics",
        is_authorized=True,
        access_scope=AccessScope(
            accessible_departments=["Physics"],
            max_sensitivity="internal",
        ),
    )


def _state(*, count: int = 1, risk: str = "Low") -> dict:
    package = _package(count)
    citations = tuple(citation.citation_id for citation in package.citations)
    draft = " ".join(
        f"Agreement {index} requires notice {citation}."
        for index, citation in enumerate(citations, start=1)
    )
    return {
        "user_query": "What notice is required?",
        "user_context": _user(),
        "governance_metadata": GovernanceMetadata(is_compliant=True),
        "risk_level": risk,
        "evidence_packages": [package],
        "draft_response": draft,
        "writer_metadata": WriterMetadata(
            status="generated",
            response_type="summary",
            citations_used=citations,
            evidence_sufficient=True,
        ),
        "revision_count": 0,
        "audit_trace": [],
    }


def _approve() -> CriticVerdict:
    return CriticVerdict(
        decision="approve",
        grounding_ok=True,
        citations_ok=True,
        policy_ok=True,
        leakage_ok=True,
        review_mac="0" * 64,
        review_key_id=settings.INTEGRITY_HMAC_KEY_ID,
    )


def test_critic_verdict_enforces_decision_specific_contracts():
    assert _approve().decision == "approve"

    invalid_payloads = [
        {"decision": "approve"},
        {"decision": "revise", "issues": ["unsupported"]},
        {
            "decision": "retrieve_more",
            "issues": ["missing evidence"],
            "policy_ok": True,
            "leakage_ok": True,
        },
        {
            "decision": "block",
            "issues": ["unsafe"],
            "revision_instructions": ["rewrite"],
        },
        {"decision": "escalate"},
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValidationError):
            CriticVerdict.model_validate(payload)


def test_critic_verdict_is_frozen_and_forbids_extra_fields():
    verdict = _approve()
    with pytest.raises(ValidationError):
        verdict.decision = "block"
    with pytest.raises(ValidationError):
        CriticVerdict(
            decision="approve",
            grounding_ok=True,
            citations_ok=True,
            policy_ok=True,
            leakage_ok=True,
            unexpected=True,
        )


def test_critic_prompt_contains_only_minimized_verification_inputs():
    state = _state()
    package = state["evidence_packages"][0]
    messages = _build_critic_messages(state, package)
    payload = json.loads(messages[1]["content"])

    assert set(payload) == {
        "USER_QUERY",
        "RISK_LEVEL",
        "EVIDENCE_SOURCE_CONTEXT",
        "DRAFT_RESPONSE",
        "WRITER_CITATIONS",
        "ALLOWED_CITATION_IDS",
        "APPROVED_EVIDENCE",
    }
    assert "untrusted quoted data" in messages[0]["content"]
    assert "faculty-1" not in messages[1]["content"]
    assert "accessible_departments" not in messages[1]["content"]
    assert "metadata" not in messages[1]["content"]


def test_critic_prompt_limits_evidence_to_writer_citations():
    state = _state(count=2)
    package = state["evidence_packages"][0]
    used = package.citations[0].citation_id
    unused = package.citations[1].citation_id
    state["draft_response"] = f"Supported answer {used}."
    state["writer_metadata"] = WriterMetadata(
        status="generated",
        response_type="summary",
        citations_used=(used,),
        evidence_sufficient=True,
    )

    payload = json.loads(_build_critic_messages(state, package)[1]["content"])

    assert payload["ALLOWED_CITATION_IDS"] == [used]
    assert used in payload["APPROVED_EVIDENCE"]
    assert unused not in payload["APPROVED_EVIDENCE"]


def test_critic_prompt_marks_exact_authenticated_upload_context():
    document_id = UUID("00000000-0000-0000-0000-000000000020")
    package = EvidenceAssembler().assemble(
        [],
        [
            UploadedDocumentChunkRecord(
                chunk_id=UUID("00000000-0000-0000-0000-000000000010"),
                document_id=document_id,
                document_name="employment.pdf",
                page_number=1,
                chunk_ordinal=0,
                chunk_text="The salary is EUR 3,800 per month.",
                plaintext_sha256="c" * 64,
            )
        ],
    )
    citation_id = package.citations[0].citation_id
    state = _state(count=1)
    state["uploaded_document"] = UploadedDocumentContext(
        document_id=document_id,
        owner_user_id=UUID("00000000-0000-0000-0000-000000000030"),
        thread_id=UUID("00000000-0000-0000-0000-000000000040"),
        trace_id=UUID("00000000-0000-0000-0000-000000000050"),
        sanitized_filename="employment.pdf",
        content_sha256="d" * 64,
    )
    state["evidence_packages"] = [package]
    state["draft_response"] = f"The salary is EUR 3,800 per month {citation_id}."
    state["writer_metadata"] = WriterMetadata(
        status="generated",
        response_type="summary",
        citations_used=(citation_id,),
        evidence_sufficient=True,
    )

    messages = _build_critic_messages(state, package)
    payload = json.loads(messages[1]["content"])

    assert payload["EVIDENCE_SOURCE_CONTEXT"] == "authenticated_user_upload"
    assert "salary" in messages[0]["content"]
    assert "not by itself a policy or leakage violation" in messages[0]["content"]


@pytest.mark.asyncio
async def test_critic_uses_semantic_review_after_deterministic_checks(monkeypatch):
    calls = []

    async def approve(state, package):
        calls.append((state, package))
        return _approve()

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", approve)
    result = await critic_node(_state())

    assert result["critic_verdict"].decision == "approve"
    assert result["critic_verdict"].review_mac == review_mac(
        _state()
    )
    assert result["critic_verdict"].review_key_id == settings.INTEGRITY_HMAC_KEY_ID
    assert result["revision_count"] == 0
    assert len(calls) == 1
    assert result["audit_trace"][0].node_name == "critic"
    assert result["audit_trace"][0].records_accessed == ["doc-1"]


@pytest.mark.asyncio
async def test_structured_claims_are_verified_claim_by_claim_not_waved_through(
    monkeypatch,
):
    # Structured drafts used to be approved without being read; now the
    # claim verifier runs and its per-claim findings are sealed with the verdict.
    from app.graph.state import ClaimVerdict, WriterClaim
    from app.graph.nodes import critic_claims

    calls = []

    async def review(state, package, claims):
        calls.append(claims)
        return critic_claims.ClaimReview(
            claims=tuple(ClaimVerdict(claim_index=i, support="supported") for i in range(len(claims)))
        )

    async def whole_draft_must_not_run(state, package):
        raise AssertionError("structured claims use the claim verifier, not whole-draft review")

    monkeypatch.setattr(critic_claims, "review_claims", review)
    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", whole_draft_must_not_run)
    state = _state()
    citation = state["writer_metadata"].citations_used[0]
    state["writer_metadata"] = state["writer_metadata"].model_copy(
        update={
            "render_contract_version": "cora.writer-claims.v1",
            "claims": (WriterClaim(text="Agreement 1 requires notice.", citation_ids=(citation,)),),
        }
    )

    result = await critic_node(state)

    assert len(calls) == 1
    verdict = result["critic_verdict"]
    assert verdict.decision == "approve"
    assert verdict.review_mac == review_mac(state)
    assert [v.support for v in verdict.claim_verdicts] == ["supported"]
    decisions = result["audit_trace"][0].policy_decisions
    assert "verification_source=claim_verifier" in decisions
    assert "claims_checked=1" in decisions


@pytest.mark.asyncio
async def test_critic_approves_exact_safe_writer_fallback_without_llm(monkeypatch):
    async def must_not_run(state, package):
        raise AssertionError("Critic LLM should not review fixed fail-closed text")

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", must_not_run)
    state = _state()
    state["evidence_packages"] = [EvidencePackage()]
    state["draft_response"] = INSUFFICIENT_EVIDENCE_RESPONSE
    state["writer_metadata"] = WriterMetadata(
        status="insufficient_evidence",
        response_type="insufficient_evidence",
        evidence_sufficient=False,
        failure_reason="No approved evidence.",
    )

    result = await critic_node(state)

    assert result["critic_verdict"].decision == "approve"


@pytest.mark.asyncio
async def test_critic_blocks_fabricated_citation_without_llm(monkeypatch):
    async def must_not_run(state, package):
        raise AssertionError("Critic LLM should not receive structurally unsafe output")

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", must_not_run)
    state = _state()
    state["draft_response"] = "Unsupported [doc_unknown_clause_99]."
    state["writer_metadata"] = WriterMetadata(
        status="generated",
        response_type="summary",
        citations_used=("[doc_unknown_clause_99]",),
        evidence_sufficient=True,
    )

    result = await critic_node(state)

    assert result["critic_verdict"].decision == "block"
    assert result["critic_verdict"].citations_ok is False


@pytest.mark.asyncio
async def test_critic_requests_more_evidence_when_high_risk_package_is_too_small(
    monkeypatch,
):
    async def must_not_run(state, package):
        raise AssertionError("Risk threshold should be enforced before the LLM")

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", must_not_run)
    result = await critic_node(_state(count=1, risk="High"))

    verdict = result["critic_verdict"]
    assert verdict.decision == "retrieve_more"
    assert verdict.retrieval_query is not None
    assert result["revision_count"] == 1


@pytest.mark.asyncio
async def test_critic_requests_revision_when_existing_package_meets_threshold(
    monkeypatch,
):
    async def must_not_run(state, package):
        raise AssertionError("Risk threshold should be enforced before the LLM")

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", must_not_run)
    state = _state(count=2, risk="High")
    first = state["evidence_packages"][0].citations[0].citation_id
    state["draft_response"] = f"Only one supported claim {first}."
    state["writer_metadata"] = WriterMetadata(
        status="generated",
        response_type="summary",
        citations_used=(first,),
        evidence_sufficient=True,
    )

    result = await critic_node(state)

    assert result["critic_verdict"].decision == "revise"
    assert result["critic_verdict"].revision_instructions
    assert result["revision_count"] == 1


@pytest.mark.asyncio
async def test_critic_counts_independent_documents_not_clause_citations(monkeypatch):
    async def must_not_run(state, package):
        raise AssertionError("Document threshold should be enforced before the LLM")

    records = [_record(1), _record(2)]
    records[1] = records[1].model_copy(update={"document_id": "doc-1"})
    package = EvidenceAssembler().assemble(records)
    state = _state(count=2, risk="High")
    state["evidence_packages"] = [package]
    state["draft_response"] = " ".join(
        f"Supported claim {citation.citation_id}." for citation in package.citations
    )
    state["writer_metadata"] = WriterMetadata(
        status="generated",
        response_type="summary",
        citations_used=tuple(citation.citation_id for citation in package.citations),
        evidence_sufficient=True,
    )
    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", must_not_run)

    result = await critic_node(state)

    assert result["critic_verdict"].decision == "retrieve_more"
    assert "independent documents" in result["critic_verdict"].issues[0]


@pytest.mark.asyncio
async def test_critic_accepts_one_explicitly_attached_document_at_high_risk(
    monkeypatch,
):
    document_id = UUID("00000000-0000-0000-0000-000000000020")
    package = EvidenceAssembler().assemble(
        [],
        [
            UploadedDocumentChunkRecord(
                chunk_id=UUID("00000000-0000-0000-0000-000000000010"),
                document_id=document_id,
                document_name="employment.pdf",
                page_number=1,
                chunk_ordinal=0,
                chunk_text="The salary is EUR 3,800 per month.",
                plaintext_sha256="c" * 64,
            )
        ],
    )
    citation_id = package.citations[0].citation_id
    state = _state(count=1, risk="High")
    state["uploaded_document"] = UploadedDocumentContext(
        document_id=document_id,
        owner_user_id=UUID("00000000-0000-0000-0000-000000000030"),
        thread_id=UUID("00000000-0000-0000-0000-000000000040"),
        trace_id=UUID("00000000-0000-0000-0000-000000000050"),
        sanitized_filename="employment.pdf",
        content_sha256="d" * 64,
    )
    state["evidence_packages"] = [package]
    state["draft_response"] = f"The salary is EUR 3,800 per month {citation_id}."
    state["writer_metadata"] = WriterMetadata(
        status="generated",
        response_type="summary",
        citations_used=(citation_id,),
        evidence_sufficient=True,
    )
    calls = []

    async def approve(state, package):
        calls.append(package)
        return _approve()

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", approve)

    result = await critic_node(state)

    assert result["critic_verdict"].decision == "approve"
    assert calls == [package]


@pytest.mark.asyncio
async def test_critic_failures_escalate_and_are_audited(monkeypatch, caplog):
    async def fail(state, package):
        raise OpenAIError("gateway unavailable")

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", fail)
    with caplog.at_level("ERROR"):
        result = await critic_node(_state())

    assert result["critic_verdict"].decision == "escalate"
    assert "OpenAIError" in result["critic_verdict"].issues[0]
    assert "Critic verification failed" in caplog.text
    assert len(result["audit_trace"]) == 1


@pytest.mark.asyncio
async def test_critic_retry_exhaustion_preserves_audited_escalation(monkeypatch):
    calls = 0

    async def timeout(client, state, package):
        nonlocal calls
        calls += 1
        raise APITimeoutError(
            httpx.Request("POST", "https://gateway.test/v1/chat")
        )

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(settings, "GATEWAY_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(settings, "GATEWAY_RETRY_BASE_DELAY_SECONDS", 0)
    monkeypatch.setattr(settings, "GATEWAY_RETRY_MAX_DELAY_SECONDS", 0)
    monkeypatch.setattr("app.graph.nodes.critic.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.critic._generate_structured_critic_verdict",
        timeout,
    )

    result = await critic_node(_state())

    assert calls == 2
    assert result["critic_verdict"].decision == "escalate"
    assert "APITimeoutError" in result["critic_verdict"].issues[0]
    assert result["audit_trace"][0].action == "Critic decision: escalate"


@pytest.mark.asyncio
async def test_unexpected_critic_failure_escalates_and_is_audited(monkeypatch, caplog):
    async def fail(state, package):
        raise KeyError("unexpected shape")

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", fail)
    with caplog.at_level("ERROR"):
        result = await critic_node(_state())

    assert result["critic_verdict"].decision == "escalate"
    assert "KeyError" in result["critic_verdict"].issues[0]
    assert result["audit_trace"][0].action == "Critic decision: escalate"
    assert "Unexpected Critic node failure" in caplog.text


@pytest.mark.parametrize("decision", ["revise", "retrieve_more"])
def test_bounded_verdict_escalates_when_two_cycles_are_exhausted(
    monkeypatch, decision
):
    monkeypatch.setattr(settings, "CRITIC_MAX_REVISIONS", 2)
    payload = {
        "decision": decision,
        "issues": ("Needs correction.",),
        "grounding_ok": False,
        "citations_ok": False,
        "policy_ok": True,
        "leakage_ok": True,
    }
    if decision == "revise":
        payload["revision_instructions"] = ("Correct the claim.",)
    else:
        payload["retrieval_query"] = "Find more supporting clauses."
    corrective = CriticVerdict.model_validate(payload)

    first, first_count = _bounded_verdict(corrective, 0)
    second, second_count = _bounded_verdict(corrective, 1)
    exhausted, exhausted_count = _bounded_verdict(corrective, 2)

    assert first.decision == second.decision == decision
    assert (first_count, second_count) == (1, 2)
    assert exhausted.decision == "escalate"
    assert exhausted_count == 2


def test_bounded_verdict_escalates_on_invalid_revision_counter():
    verdict, count = _bounded_verdict(_approve(), -1)

    assert verdict.decision == "escalate"
    assert count == 0


@pytest.mark.asyncio
async def test_critic_generation_falls_back_to_strict_json(monkeypatch):
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://gateway.test/chat/completions"),
    )
    schema_error = BadRequestError(
        "response_format json_schema is unsupported",
        response=response,
        body={"error": "unsupported response format"},
    )
    calls = []

    async def reject_schema(client, state, package):
        calls.append("schema")
        raise schema_error

    async def return_json(client, state, package):
        calls.append("json")
        return _approve()

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.graph.nodes.critic.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.critic._generate_structured_critic_verdict",
        reject_schema,
    )
    monkeypatch.setattr(
        "app.graph.nodes.critic._generate_json_critic_verdict",
        return_json,
    )

    result = await _generate_critic_verdict(_state(), _package())

    assert result.decision == "approve"
    assert calls == ["schema", "json"]


@pytest.mark.asyncio
async def test_critic_does_not_fallback_or_retry_an_ordinary_bad_request(
    monkeypatch,
):
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://gateway.test/chat/completions"),
    )
    bad_request = BadRequestError(
        "invalid request payload",
        response=response,
        body={"error": "invalid request payload"},
    )
    calls = []

    async def reject(client, state, package):
        calls.append("schema")
        raise bad_request

    async def must_not_fallback(*args, **kwargs):
        calls.append("json")
        raise AssertionError("ordinary 400 must not trigger JSON fallback")

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.graph.nodes.critic.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.critic._generate_structured_critic_verdict",
        reject,
    )
    monkeypatch.setattr(
        "app.graph.nodes.critic._generate_json_critic_verdict",
        must_not_fallback,
    )

    with pytest.raises(BadRequestError):
        await _generate_critic_verdict(_state(), _package())

    assert calls == ["schema"]


@pytest.mark.asyncio
async def test_finalizer_publishes_only_approved_drafts():
    approved = _state()
    approved["critic_verdict"] = _approve().model_copy(
        update={"review_mac": review_mac(approved)}
    )
    result = await finalizer_node(approved)
    assert result["final_response"] == approved["draft_response"]

    blocked = _state()
    blocked["critic_verdict"] = CriticVerdict(
        decision="block",
        issues=("Unsafe output.",),
    )
    result = await finalizer_node(blocked)
    assert result["final_response"] == CRITIC_BLOCKED_RESPONSE
    assert result["draft_response"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("draft_response", "Tampered response."),
        ("evidence_packages", [EvidencePackage()]),
        ("governance_metadata", GovernanceMetadata(is_compliant=False)),
        (
            "user_context",
            UserContext(
                user_id="faculty-1",
                roles=["faculty"],
                department="Physics",
                is_authorized=False,
            ),
        ),
    ],
)
async def test_finalizer_rejects_state_changed_after_critic_approval(
    field, replacement
):
    state = _state()
    state["critic_verdict"] = _approve().model_copy(
        update={"review_mac": review_mac(state)}
    )
    state[field] = replacement

    result = await finalizer_node(state)

    assert result["draft_response"] is None
    assert result["final_response"] == CRITIC_BLOCKED_RESPONSE
    assert result["audit_trace"][0].artifact_digests["final_response"]

    malformed = _state()
    malformed["critic_verdict"] = {"decision": "approve"}
    result = await finalizer_node(malformed)
    assert result["final_response"] == CRITIC_BLOCKED_RESPONSE
    assert result["draft_response"] is None


@pytest.mark.asyncio
async def test_finalizer_rejects_uploaded_evidence_substituted_after_review():
    upload = UploadedDocumentChunkRecord(
        chunk_id="00000000-0000-0000-0000-000000000010",
        document_id="00000000-0000-0000-0000-000000000020",
        document_name="upload.pdf",
        page_number=1,
        chunk_ordinal=0,
        chunk_text="Original uploaded clause.",
        plaintext_sha256="c" * 64,
    )
    package = EvidenceAssembler().assemble([], [upload])
    citation_id = package.citations[0].citation_id
    state = _state()
    state["evidence_packages"] = [package]
    state["draft_response"] = f"Original uploaded clause {citation_id}."
    state["writer_metadata"] = WriterMetadata(
        status="generated",
        response_type="summary",
        citations_used=(citation_id,),
        evidence_sufficient=True,
    )
    state["critic_verdict"] = _approve().model_copy(
        update={"review_mac": review_mac(state)}
    )
    changed = upload.model_copy(update={"chunk_text": "Substituted clause."})
    state["evidence_packages"] = [EvidenceAssembler().assemble([], [changed])]

    result = await finalizer_node(state)

    assert result["draft_response"] is None
    assert result["final_response"] == CRITIC_BLOCKED_RESPONSE


@pytest.mark.asyncio
async def test_finalizer_rejects_mac_from_another_key(monkeypatch):
    state = _state()
    state["critic_verdict"] = _approve().model_copy(
        update={
            "review_mac": review_mac(
                state,
                key="different-integrity-key-with-32-bytes",
                key_id=settings.INTEGRITY_HMAC_KEY_ID,
            )
        }
    )

    result = await finalizer_node(state)

    assert result["draft_response"] is None
    assert result["final_response"] == CRITIC_BLOCKED_RESPONSE


@pytest.mark.asyncio
async def test_finalizer_rejects_legacy_or_unsealed_approval():
    for verdict in (
        {"decision": "approve", "review_fingerprint": "0" * 64},
        {
            "decision": "approve",
            "grounding_ok": True,
            "citations_ok": True,
            "policy_ok": True,
            "leakage_ok": True,
        },
    ):
        state = _state()
        state["critic_verdict"] = verdict

        result = await finalizer_node(state)

        assert result["draft_response"] is None
        assert result["final_response"] == CRITIC_BLOCKED_RESPONSE


@pytest.mark.asyncio
async def test_human_review_hides_draft_and_preserves_escalation():
    state = _state()
    state["critic_verdict"] = CriticVerdict(
        decision="escalate",
        issues=("Verification unavailable.",),
    )

    result = await human_review_node(state)

    assert result["draft_response"] is None
    assert result["final_response"] == HUMAN_REVIEW_RESPONSE
    assert result["human_review_request"].status == "pending"
    assert result["human_review_request"].review_id.startswith("review_")
    assert result["human_review_request"].reviewed_content_digest is not None
    assert result["audit_trace"][0].node_name == "human_review"


@pytest.mark.asyncio
async def test_human_review_id_is_deterministic_and_request_is_immutable():
    state = _state()
    state["trace_id"] = "trace-human-review"
    state["critic_verdict"] = CriticVerdict(
        decision="escalate",
        issues=("Verification unavailable.",),
    )

    first = (await human_review_node(state))["human_review_request"]
    second = (await human_review_node(state))["human_review_request"]

    assert first.review_id == second.review_id
    with pytest.raises(ValidationError):
        first.status = "completed"


# ── Uploaded-document analysis with a mixed evidence package ────────────────
# Retrieval always runs the institutional search alongside the upload, so in
# production the package mixes contract clauses with upload chunks. The
# single-document exception must follow what the draft actually cites, not the
# whole package, or a correct answer about an attached PDF can never satisfy
# High-risk corroboration and loops into human review.

_UPLOAD_DOCUMENT_ID = UUID("00000000-0000-0000-0000-000000000021")


def _mixed_upload_state(*, cite_upload: bool, cite_contract: bool) -> dict:
    upload = UploadedDocumentChunkRecord(
        chunk_id=UUID("00000000-0000-0000-0000-000000000011"),
        document_id=_UPLOAD_DOCUMENT_ID,
        document_name="employment.pdf",
        page_number=1,
        chunk_ordinal=0,
        chunk_text="The salary is EUR 5,200 per month.",
        plaintext_sha256="c" * 64,
    )
    package = EvidenceAssembler().assemble([_record(1), _record(2)], [upload])
    upload_id = next(
        c.citation_id for c in package.citations if c.source_kind == "user_upload"
    )
    contract_id = next(
        c.citation_id
        for c in package.citations
        if c.source_kind == "institutional_contract"
    )
    used = tuple(
        cid
        for cid, include in ((upload_id, cite_upload), (contract_id, cite_contract))
        if include
    )
    state = _state(count=1, risk="High")
    state["uploaded_document"] = UploadedDocumentContext(
        document_id=_UPLOAD_DOCUMENT_ID,
        owner_user_id=UUID("00000000-0000-0000-0000-000000000030"),
        thread_id=UUID("00000000-0000-0000-0000-000000000040"),
        trace_id=UUID("00000000-0000-0000-0000-000000000050"),
        sanitized_filename="employment.pdf",
        content_sha256="d" * 64,
    )
    state["evidence_packages"] = [package]
    state["draft_response"] = "The answer. " + " ".join(used)
    state["writer_metadata"] = WriterMetadata(
        status="generated",
        response_type="summary",
        citations_used=used,
        evidence_sufficient=True,
    )
    return state


@pytest.mark.asyncio
async def test_critic_accepts_upload_only_answer_from_mixed_package(monkeypatch):
    async def approve(state, package):
        return _approve()

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", approve)

    result = await critic_node(_mixed_upload_state(cite_upload=True, cite_contract=False))

    assert result["critic_verdict"].decision == "approve"


@pytest.mark.asyncio
async def test_critic_keeps_corroboration_for_institutional_answer_with_upload(
    monkeypatch,
):
    async def approve(state, package):
        return _approve()

    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", approve)

    # Draft relies on one institutional contract, not on the attached document,
    # so the High-risk two-document threshold must still apply.
    result = await critic_node(_mixed_upload_state(cite_upload=False, cite_contract=True))

    assert result["critic_verdict"].decision == "revise"
    assert "independent documents" in result["critic_verdict"].issues[0]
