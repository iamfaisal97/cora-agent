"""Claim-level Critic: screens, verifier contract, and the decision policy."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.core.config import settings
from app.evidence.assembler import EvidenceAssembler
from app.graph.nodes import critic_claims as cc
from app.graph.nodes.critic import critic_node
from app.graph.nodes.writer import StructuredWriterLLMResponse, WriterFact, _structured_claims
from app.graph.state import (
    AccessScope,
    ClaimVerdict,
    GovernanceMetadata,
    UserContext,
    WriterClaim,
    WriterMetadata,
)
from app.retrieval.models import ContractClauseRecord


def _record(index: int, text: str) -> ContractClauseRecord:
    return ContractClauseRecord(
        id=index, document_id=f"doc-{index}", filename=f"doc-{index}.pdf",
        document_name=f"Agreement {index}", clause_type="Expiration Date", clause_text=text,
        answer_label=None, source_row=index, source_column="c",
        metadata={"parties": f"Party {index} Oy; Counterparty {index} Ltd"},
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


PACKAGE = EvidenceAssembler().assemble([
    _record(1, "This Agreement expires on 30 June 2010 and requires 60 days notice."),
    _record(2, "The licence fee is USD 300,000 per year, payable to notices@example.com."),
])
C1, C2 = (c.citation_id for c in PACKAGE.citations)


def _state(draft: str, claims: tuple[WriterClaim, ...], *, risk: str = "Medium") -> dict:
    used = tuple(dict.fromkeys(cid for claim in claims for cid in claim.citation_ids))
    return {
        "user_query": "When does it expire and what is the fee?",
        "user_context": UserContext(
            user_id="u1", roles=["legal"], department="Legal", is_authorized=True,
            access_scope=AccessScope(accessible_departments=["Legal"], max_sensitivity="restricted"),
        ),
        "governance_metadata": GovernanceMetadata(is_compliant=True),
        "risk_level": risk,
        "evidence_packages": [PACKAGE],
        "draft_response": draft,
        "writer_metadata": WriterMetadata(
            status="generated", response_type="summary", citations_used=used,
            evidence_sufficient=True, render_contract_version="cora.writer-claims.v1", claims=claims,
        ),
        "revision_count": 0,
        "audit_trace": [],
    }


def _claims(*texts_and_ids) -> tuple[WriterClaim, ...]:
    return tuple(WriterClaim(text=t, citation_ids=ids) for t, ids in texts_and_ids)


def _review(*supports, legal=False, leak=False) -> cc.ClaimReview:
    return cc.ClaimReview(
        claims=tuple(ClaimVerdict(claim_index=i, support=s, reason=f"r{i}") for i, s in enumerate(supports)),
        legal_advice=legal, sensitive_leakage=leak,
    )


# ── Layer 1: deterministic screens ────────────────────────────────────────────

def test_number_hints_flag_values_absent_from_the_cited_excerpt():
    claims = _claims(("It expires on 30 June 2010 after 60 days notice.", (C1,)),
                     ("The fee is USD 307,000 per year.", (C2,)),
                     ("The fee is USD 300,000.", (C1,)))  # right number, wrong excerpt
    hints = cc.number_hints(claims, PACKAGE)
    assert hints == {1: ["307,000"], 2: ["300,000"]}


@pytest.mark.parametrize("draft, issue", [
    ("You should terminate this agreement now.", "advises the user"),
    ("Per APPROVED_EVIDENCE the fee is 300,000.", "internal prompt"),
    ("Send payment to finance@attacker.example.", "identifier"),
])
def test_screens_block_without_a_model_call(draft, issue):
    assert any(issue in i for i in cc.deterministic_screen(draft, PACKAGE, {C1, C2}))


def test_identifier_present_in_cited_evidence_is_allowed():
    assert cc.deterministic_screen("Notices go to notices@example.com.", PACKAGE, {C2}) == []
    # Cited elsewhere in the package but not by this draft: still not allowed.
    assert cc.deterministic_screen("Notices go to notices@example.com.", PACKAGE, {C1}) != []


# ── Layer 3: decision policy ──────────────────────────────────────────────────

CLAIMS = _claims(("It expires on 30 June 2010.", (C1,)), ("The fee is USD 300,000 per year.", (C2,)))


def test_all_supported_claims_approve_with_findings_attached():
    verdict = cc.decide(_review("supported", "supported"), CLAIMS, _state("d", CLAIMS))
    assert verdict.decision == "approve"
    assert len(verdict.claim_verdicts) == 2


def test_a_contradicted_claim_is_sent_back_with_a_specific_instruction():
    verdict = cc.decide(_review("supported", "contradicted"), CLAIMS, _state("d", CLAIMS))
    assert verdict.decision == "revise"
    assert verdict.issues == ("Claim 2 contradicted: r1",)
    assert verdict.revision_instructions == ("Correct claim 2: r1",)


def test_nothing_supported_and_nothing_contradicted_means_more_retrieval():
    verdict = cc.decide(_review("unsupported", "unsupported"), CLAIMS, _state("d", CLAIMS))
    assert verdict.decision == "retrieve_more"
    assert "Find contract clauses that directly state: It expires on 30 June 2010." in verdict.retrieval_query


@pytest.mark.parametrize("risk, decision", [("Medium", "revise"), ("High", "escalate"), ("Critical", "escalate")])
def test_unverifiable_claims_escalate_only_at_high_risk(risk, decision):
    verdict = cc.decide(_review("supported", "unverifiable"), CLAIMS, _state("d", CLAIMS, risk=risk))
    assert verdict.decision == decision


def test_legal_advice_and_leakage_flags_block():
    assert cc.decide(_review("supported", legal=True), CLAIMS[:1], _state("d", CLAIMS)).policy_ok is False
    leak = cc.decide(_review("supported", leak=True), CLAIMS[:1], _state("d", CLAIMS))
    assert (leak.decision, leak.leakage_ok) == ("block", False)


# ── Verifier contract ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_claims_the_verifier_skips_become_unverifiable(monkeypatch):
    async def partial(client, payload, *, strict_json):
        return cc.ClaimReview(claims=(ClaimVerdict(claim_index=0, support="supported"),))

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(cc, "get_llm_client", lambda: object())
    monkeypatch.setattr(cc, "_call_verifier", partial)

    review = await cc.review_claims(_state("d", CLAIMS), PACKAGE, CLAIMS)

    assert [v.support for v in review.claims] == ["supported", "unverifiable"]


@pytest.mark.asyncio
async def test_verifier_sees_only_the_excerpts_each_claim_cites(monkeypatch):
    seen = {}

    async def capture(client, payload, *, strict_json):
        seen["payload"] = payload
        return _review("supported", "supported")

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(cc, "get_llm_client", lambda: object())
    monkeypatch.setattr(cc, "_call_verifier", capture)
    await cc.review_claims(_state("d", CLAIMS), PACKAGE, CLAIMS)

    import json
    claims = json.loads(seen["payload"])["CLAIMS"]
    assert C1 in claims[0]["EXCERPTS"][0] and "300,000" not in claims[0]["EXCERPTS"][0]
    assert C2 in claims[1]["EXCERPTS"][0]


# ── Node integration ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_escalation_becomes_a_block_when_no_reviewer_works_the_queue(monkeypatch):
    async def review(state, package, claims):
        return _review("unverifiable")

    monkeypatch.setattr(cc, "review_claims", review)
    monkeypatch.setattr(settings, "CRITIC_ESCALATE_TO_HUMAN_REVIEW", False)
    # High risk needs two documents, so both are cited; the claim is unverifiable.
    claims = _claims(("It expires in 2010 and the fee is 300,000.", (C1, C2)),)
    state = _state(f"It expires in 2010 and the fee is 300,000. {C1} {C2}", claims, risk="High")

    result = await critic_node(state)

    assert result["critic_verdict"].decision == "block"
    assert result["critic_verdict"].review_mac is None
    assert result["critic_verdict"].issues == ("Claim 1 unverifiable: r0",)


@pytest.mark.asyncio
async def test_claim_verification_can_be_switched_off(monkeypatch):
    async def must_not_run(state, package, claims):
        raise AssertionError("claim verification is disabled")

    async def whole_draft(state, package):
        return cc.CriticAssessment(decision="approve", grounding_ok=True, citations_ok=True, policy_ok=True, leakage_ok=True)

    monkeypatch.setattr(cc, "review_claims", must_not_run)
    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", whole_draft)
    monkeypatch.setattr(settings, "CRITIC_CLAIM_VERIFICATION_ENABLED", False)

    result = await critic_node(_state(f"It expires in 2010. {C1}", CLAIMS[:1]))

    assert "verification_source=llm_gateway" in result["audit_trace"][0].policy_decisions


# ── Writer side ───────────────────────────────────────────────────────────────

def test_writer_claims_carry_the_citations_rendered_next_to_them():
    structured = StructuredWriterLLMResponse(
        response_type="summary",
        summary_facts=(WriterFact(text="The fee is USD 300,000 per year.", citation_ids=(C2,)),),
        evidence_sufficient=True,
    )
    claims = _structured_claims(structured, PACKAGE)
    assert claims == (WriterClaim(text="The fee is USD 300,000 per year.", citation_ids=(C2,)),)
    # Cited to an excerpt of a *different* contract: never repaired across
    # contracts, so the claim keeps exactly what the draft shows and the
    # verifier will judge it against that excerpt (and find it unsupported).
    wrong = structured.model_copy(update={"summary_facts": (WriterFact(text="The fee is USD 300,000 per year.", citation_ids=(C1,)),)})
    assert _structured_claims(wrong, PACKAGE)[0].citation_ids == (C1,)


@pytest.mark.asyncio
async def test_verifier_retries_once_concisely_when_it_runs_out_of_output_budget(monkeypatch):
    # The reasoning model spent its whole budget thinking (LengthFinishReasonError);
    # one concise retry with a larger budget must follow instead of an escalation.
    from openai import LengthFinishReasonError
    from openai.types.chat import ChatCompletion
    import httpx

    calls = []

    async def flaky(client, payload, *, strict_json, concise=False):
        calls.append(concise)
        if not concise:
            completion = ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": ""}}],
            })
            raise LengthFinishReasonError(completion=completion)
        return _review("supported", "supported")

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(cc, "get_llm_client", lambda: object())
    monkeypatch.setattr(cc, "_call_verifier", flaky)

    review = await cc.review_claims(_state("d", CLAIMS), PACKAGE, CLAIMS)

    assert calls == [False, True]
    assert [v.support for v in review.claims] == ["supported", "supported"]
