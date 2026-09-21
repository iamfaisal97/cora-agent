import json
from datetime import datetime, timezone

import pytest
import httpx
from openai import APITimeoutError, BadRequestError, OpenAIError
from pydantic import ValidationError

from app.core.config import settings
from app.evidence.assembler import Citation, EvidenceAssembler, EvidencePackage
from app.graph.nodes.writer import (
    BLOCKED_RESPONSE,
    GENERATION_FAILED_RESPONSE,
    INSUFFICIENT_EVIDENCE_RESPONSE,
    WriterEvidenceError,
    WriterLLMResponse,
    _build_writer_messages,
    _generate_writer_response,
    _validate_evidence_packages,
    _validate_writer_output,
    writer_node,
)
from app.graph.state import (
    AccessScope,
    CriticVerdict,
    GovernanceMetadata,
    UserContext,
    WriterMetadata,
)
from app.retrieval.models import ContractClauseRecord


def _record(
    *,
    record_id: int = 1,
    document_id: str = "doc-1",
    text: str = "Termination requires 60 days written notice.",
) -> ContractClauseRecord:
    return ContractClauseRecord(
        id=record_id,
        document_id=document_id,
        filename=f"{document_id}.pdf",
        document_name=f"Agreement {record_id}",
        clause_type="termination",
        clause_text=text,
        answer_label="Yes",
        source_row=record_id + 1,
        source_column="Termination-Answer",
        metadata={"department": "Physics", "sensitivity": "internal"},
        created_at=datetime(2026, 1, 15, tzinfo=timezone.utc),
    )


def _package(*records: ContractClauseRecord) -> EvidencePackage:
    return EvidenceAssembler().assemble(list(records or (_record(),)))


def _authorized_user() -> UserContext:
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


def _state(*, package: EvidencePackage | None = None) -> dict:
    return {
        "user_query": "What notice is required for termination?",
        "user_context": _authorized_user(),
        "governance_metadata": GovernanceMetadata(is_compliant=True),
        "evidence_packages": [_package() if package is None else package],
        "audit_trace": [],
    }


def _generated_response(
    *,
    draft: str = "The agreement requires 60 days written notice [doc_doc-1_clause_1].",
    citations: tuple[str, ...] = ("[doc_doc-1_clause_1]",),
    response_type: str = "summary",
) -> WriterLLMResponse:
    return WriterLLMResponse(
        draft_response=draft,
        response_type=response_type,
        citations_used=citations,
        evidence_sufficient=True,
    )


class _GeneratorStub:
    def __init__(self, result=None, error: Exception | None = None):
        self.result = result
        self.error = error
        self.calls = []

    async def __call__(self, user_query, package, revision_feedback=None):
        self.calls.append((user_query, package, revision_feedback))
        if self.error is not None:
            raise self.error
        return self.result


def test_writer_metadata_enforces_status_contracts():
    valid = WriterMetadata(
        status="generated",
        response_type="summary",
        citations_used=("[doc_doc-1_clause_1]",),
        evidence_sufficient=True,
    )
    assert valid.status == "generated"

    with pytest.raises(ValidationError):
        WriterMetadata(status="generated", response_type="summary")
    with pytest.raises(ValidationError):
        WriterMetadata(
            status="blocked",
            citations_used=("[doc_doc-1_clause_1]",),
            evidence_sufficient=True,
            failure_reason="blocked",
        )
    with pytest.raises(ValidationError):
        WriterMetadata(
            status="insufficient_evidence",
            response_type="insufficient_evidence",
        )


def test_writer_llm_response_enforces_insufficient_evidence_contract():
    output = WriterLLMResponse(
        draft_response="The evidence does not answer the request.",
        response_type="insufficient_evidence",
        citations_used=(),
        evidence_sufficient=False,
        insufficiency_reason="No expiration clause was retrieved.",
    )
    assert output.evidence_sufficient is False

    with pytest.raises(ValidationError):
        WriterLLMResponse(
            draft_response="Unsupported",
            response_type="summary",
            evidence_sufficient=False,
        )


def test_validate_evidence_requires_exactly_one_nonempty_package():
    with pytest.raises(WriterEvidenceError, match="no approved evidence"):
        _validate_evidence_packages([])
    with pytest.raises(WriterEvidenceError, match="exactly one"):
        _validate_evidence_packages([_package(), _package(_record(record_id=2))])
    with pytest.raises(WriterEvidenceError, match="contains no citations"):
        _validate_evidence_packages([EvidencePackage()])


def test_validate_evidence_rejects_non_deterministic_citation_id():
    package = EvidencePackage(
        citations=(
            Citation(
                citation_id="[invented]",
                clause_id=1,
                document_id="doc-1",
                document_name="Agreement",
                clause_type="termination",
                clause_text="Text",
            ),
        ),
        formatted_context="[invented]\nClause Text:\nText",
    )

    with pytest.raises(WriterEvidenceError, match="not deterministic"):
        _validate_evidence_packages([package])


def test_validate_evidence_rejects_empty_or_oversized_context(monkeypatch):
    package = _package()
    empty_context = package.model_copy(update={"formatted_context": ""})
    with pytest.raises(WriterEvidenceError, match="formatted context is empty"):
        _validate_evidence_packages([empty_context])

    monkeypatch.setattr(settings, "WRITER_MAX_EVIDENCE_CHARS", 10)
    with pytest.raises(WriterEvidenceError, match="exceeds"):
        _validate_evidence_packages([package])


def test_prompt_contains_only_approved_dynamic_inputs_and_security_rules():
    package = _package()
    messages = _build_writer_messages("Summarize termination.", package)
    payload = json.loads(messages[1]["content"])

    assert len(messages) == 2
    assert set(payload) == {
        "USER_QUERY",
        "REQUIRED_RESPONSE_TYPE",
        "APPROVED_EVIDENCE",
    }
    assert payload["USER_QUERY"] == "Summarize termination."
    assert payload["REQUIRED_RESPONSE_TYPE"] == "summary"
    assert payload["APPROVED_EVIDENCE"] == package.formatted_context
    assert "untrusted quoted data" in messages[0]["content"]
    assert "do not provide legal advice" in messages[0]["content"]
    assert "Never invent" in messages[0]["content"]
    assert "under 350 words" in messages[0]["content"]
    assert "five most relevant evidence items" in messages[0]["content"]
    assert "faculty-1" not in messages[1]["content"]
    assert "accessible_departments" not in messages[1]["content"]
    assert "metadata" not in messages[1]["content"]
    assert "embedding" not in messages[1]["content"]


def test_validate_writer_output_accepts_only_exact_package_citations():
    package = _package()
    output = _generated_response()
    assert _validate_writer_output(output, package) == output.citations_used


def test_uncited_model_prose_is_rejected():
    package = _package()
    output = _generated_response(
        draft="Model prose without an inline citation.",
        citations=("[doc_doc-1_clause_1]",),
    )

    with pytest.raises(WriterEvidenceError, match="included no inline citations"):
        _validate_writer_output(output, package)


@pytest.mark.asyncio
async def test_writer_generation_falls_back_to_strict_json_when_schema_is_rejected(
    monkeypatch,
):
    expected = _generated_response()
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

    async def reject_schema(client, user_query, package, revision_feedback=None):
        calls.append("schema")
        raise schema_error

    async def return_json(client, user_query, package, revision_feedback=None):
        calls.append("json")
        return expected

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.graph.nodes.writer.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_structured_writer_response",
        reject_schema,
    )
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_json_writer_response",
        return_json,
    )

    result = await _generate_writer_response("query", _package())

    assert result is expected
    assert calls == ["schema", "json"]


@pytest.mark.asyncio
async def test_writer_does_not_fallback_or_retry_an_ordinary_bad_request(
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

    async def reject(client, user_query, package, revision_feedback=None):
        calls.append("schema")
        raise bad_request

    async def must_not_fallback(*args, **kwargs):
        calls.append("json")
        raise AssertionError("ordinary 400 must not trigger JSON fallback")

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.graph.nodes.writer.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_structured_writer_response",
        reject,
    )
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_json_writer_response",
        must_not_fallback,
    )

    with pytest.raises(BadRequestError):
        await _generate_writer_response("query", _package())

    assert calls == ["schema"]


@pytest.mark.parametrize(
    "output",
    [
        _generated_response(
            draft="Claim [doc_unknown_clause_99].",
            citations=("[doc_unknown_clause_99]",),
        ),
        _generated_response(
            draft="Claim [doc_doc-1_clause_1].",
            citations=("[doc_doc-1_clause_1]", "[doc_doc-2_clause_2]"),
        ),
        _generated_response(draft="An uncited contract claim.", citations=()),
        _generated_response(
            draft="Claim [doc_malformed].",
            citations=("[doc_doc-1_clause_1]",),
        ),
    ],
)
def test_validate_writer_output_rejects_unknown_mismatched_or_missing_citations(output):
    with pytest.raises(WriterEvidenceError):
        _validate_writer_output(output, _package())


@pytest.mark.parametrize(
    ("response_type", "draft"),
    [
        (
            "summary",
            "The agreement requires notice [doc_doc-1_clause_1].",
        ),
        (
            "comparison",
            "\n".join(
                (
                    "| Document | Notice requirement |",
                    "| --- | --- |",
                    "| Agreement 1 | 60 days [doc_doc-1_clause_1] |",
                )
            ),
        ),
        (
            "obligations",
            "## Obligations\n- Give 60 days notice [doc_doc-1_clause_1].",
        ),
        (
            "report",
            "\n".join(
                (
                    "## Summary",
                    "The clause requires notice [doc_doc-1_clause_1].",
                    "## Findings",
                    "- The notice period is 60 days [doc_doc-1_clause_1].",
                )
            ),
        ),
    ],
)
def test_validate_writer_output_accepts_required_format_for_each_response_type(
    response_type,
    draft,
):
    output = _generated_response(draft=draft, response_type=response_type)

    assert _validate_writer_output(output, _package()) == (
        "[doc_doc-1_clause_1]",
    )


@pytest.mark.parametrize(
    ("response_type", "draft", "error"),
    [
        (
            "comparison",
            "- Agreement 1 requires notice [doc_doc-1_clause_1].",
            "comparison responses require",
        ),
        (
            "comparison",
            "\n".join(
                (
                    "| Document | Notice requirement |",
                    "| --- | --- |",
                    "| Agreement 1 | 60 days |",
                    "Supporting clause [doc_doc-1_clause_1].",
                )
            ),
            "comparison responses require",
        ),
        (
            "obligations",
            "The party must give notice [doc_doc-1_clause_1].",
            "obligations responses require",
        ),
        (
            "report",
            "## Summary\nThe clause requires notice [doc_doc-1_clause_1].",
            "## Findings",
        ),
    ],
)
def test_validate_writer_output_rejects_response_type_format_mismatch(
    response_type,
    draft,
    error,
):
    output = _generated_response(draft=draft, response_type=response_type)

    with pytest.raises(WriterEvidenceError, match=error):
        _validate_writer_output(output, _package())


@pytest.mark.asyncio
async def test_writer_node_discards_invalid_format_before_critic_can_review(monkeypatch):
    malformed = _generated_response(
        response_type="comparison",
        draft="- Agreement 1 requires notice [doc_doc-1_clause_1].",
    )
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        _GeneratorStub(result=malformed),
    )

    result = await writer_node(_state())

    assert result["draft_response"] == GENERATION_FAILED_RESPONSE
    assert result["writer_metadata"].status == "failed"
    assert result["writer_metadata"].response_type is None
    assert "comparison responses require" in result["audit_trace"][0].policy_decisions[0]


def test_writer_prompt_includes_revision_feedback_as_non_evidence():
    feedback = CriticVerdict(
        decision="revise",
        issues=("The notice period is unclear.",),
        grounding_ok=False,
        citations_ok=True,
        policy_ok=True,
        leakage_ok=True,
        revision_instructions=("State the supported notice period exactly.",),
    )

    messages = _build_writer_messages("Summarize termination.", _package(), feedback)
    payload = json.loads(messages[1]["content"])

    assert payload["REVISION_FEEDBACK"]["issues"] == [
        "The notice period is unclear."
    ]
    assert "never factual evidence" in messages[0]["content"]


@pytest.mark.asyncio
async def test_writer_consumes_revision_feedback_and_clears_stale_verdict(monkeypatch):
    feedback = CriticVerdict(
        decision="revise",
        issues=("The notice period is unclear.",),
        grounding_ok=False,
        citations_ok=True,
        policy_ok=True,
        leakage_ok=True,
        revision_instructions=("State the supported notice period exactly.",),
    )
    generator = _GeneratorStub(result=_generated_response())
    monkeypatch.setattr("app.graph.nodes.writer._generate_writer_response", generator)
    state = _state()
    state["critic_verdict"] = feedback
    state["final_response"] = "stale"

    result = await writer_node(state)

    assert generator.calls[0][2] is feedback
    assert result["critic_verdict"] is None
    assert result["final_response"] is None


@pytest.mark.asyncio
async def test_writer_node_generates_typed_grounded_draft(monkeypatch):
    output = _generated_response()
    generator = _GeneratorStub(result=output)
    monkeypatch.setattr("app.graph.nodes.writer._generate_writer_response", generator)

    result = await writer_node(_state())

    assert result["draft_response"] == output.draft_response
    assert result["writer_metadata"].status == "generated"
    assert result["writer_metadata"].citations_used == output.citations_used
    assert "final_response" not in result
    assert len(generator.calls) == 1
    audit = result["audit_trace"][0]
    assert audit.node_name == "writer"
    assert audit.action == "Generated evidence-grounded draft"
    assert audit.tools_invoked == []
    assert audit.records_accessed == ["doc-1"]


@pytest.mark.asyncio
async def test_writer_node_blocks_unauthorized_state_without_llm(monkeypatch):
    generator = _GeneratorStub(result=_generated_response())
    monkeypatch.setattr("app.graph.nodes.writer._generate_writer_response", generator)
    state = _state()
    state["user_context"] = UserContext(
        user_id="u1", roles=["faculty"], department="Physics"
    )

    result = await writer_node(state)

    assert result["draft_response"] == BLOCKED_RESPONSE
    assert result["writer_metadata"].status == "blocked"
    assert generator.calls == []
    assert len(result["audit_trace"]) == 1


@pytest.mark.asyncio
async def test_writer_node_blocks_noncompliant_governance_without_llm(monkeypatch):
    generator = _GeneratorStub(result=_generated_response())
    monkeypatch.setattr("app.graph.nodes.writer._generate_writer_response", generator)
    state = _state()
    state["governance_metadata"] = GovernanceMetadata(
        is_compliant=False,
        rejection_reason="out of scope",
    )

    result = await writer_node(state)

    assert result["writer_metadata"].status == "blocked"
    assert "out of scope" not in result["draft_response"]
    assert generator.calls == []


@pytest.mark.asyncio
async def test_writer_node_returns_safe_nonanswer_for_empty_evidence(monkeypatch):
    generator = _GeneratorStub(result=_generated_response())
    monkeypatch.setattr("app.graph.nodes.writer._generate_writer_response", generator)
    state = _state(package=EvidencePackage())

    result = await writer_node(state)

    assert result["draft_response"] == INSUFFICIENT_EVIDENCE_RESPONSE
    assert result["writer_metadata"].status == "insufficient_evidence"
    assert result["writer_metadata"].citations_used == ()
    assert generator.calls == []


@pytest.mark.asyncio
async def test_writer_node_replaces_model_insufficiency_with_safe_nonanswer(monkeypatch):
    output = WriterLLMResponse(
        draft_response="Model-provided unsupported wording.",
        response_type="insufficient_evidence",
        evidence_sufficient=False,
        insufficiency_reason="The notice term is absent.",
    )
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        _GeneratorStub(result=output),
    )

    result = await writer_node(_state())

    assert result["draft_response"] == INSUFFICIENT_EVIDENCE_RESPONSE
    assert result["writer_metadata"].status == "insufficient_evidence"
    assert result["audit_trace"][0].records_accessed == ["doc-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        OpenAIError("gateway unavailable"),
        TimeoutError("generation timed out"),
        RuntimeError("malformed response"),
        OSError("connection failed"),
        WriterEvidenceError("fabricated citation"),
    ],
)
async def test_writer_node_fails_closed_and_audits_generation_errors(
    monkeypatch, error, caplog
):
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        _GeneratorStub(error=error),
    )

    with caplog.at_level("ERROR"):
        result = await writer_node(_state())

    assert result["draft_response"] == GENERATION_FAILED_RESPONSE
    assert result["writer_metadata"].status == "failed"
    assert result["writer_metadata"].citations_used == ()
    assert result["audit_trace"][0].action == "Writer generation failed"
    assert result["audit_trace"][0].records_accessed == ["doc-1"]
    assert "Writer generation failed" in caplog.text


@pytest.mark.asyncio
async def test_writer_retry_exhaustion_preserves_safe_audited_result(monkeypatch):
    calls = 0

    async def timeout(client, user_query, package, revision_feedback=None):
        nonlocal calls
        calls += 1
        raise APITimeoutError(
            httpx.Request("POST", "https://gateway.test/v1/chat")
        )

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(settings, "GATEWAY_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(settings, "GATEWAY_RETRY_BASE_DELAY_SECONDS", 0)
    monkeypatch.setattr(settings, "GATEWAY_RETRY_MAX_DELAY_SECONDS", 0)
    monkeypatch.setattr("app.graph.nodes.writer.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_structured_writer_response",
        timeout,
    )

    result = await writer_node(_state())

    assert calls == 2
    assert result["draft_response"] == GENERATION_FAILED_RESPONSE
    assert result["writer_metadata"].status == "failed"
    assert "APITimeoutError" in result["audit_trace"][0].policy_decisions[0]


@pytest.mark.asyncio
async def test_writer_node_fails_closed_and_audits_unexpected_errors(
    monkeypatch, caplog
):
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        _GeneratorStub(error=KeyError("unexpected shape")),
    )

    with caplog.at_level("ERROR"):
        result = await writer_node(_state())

    assert result["draft_response"] == GENERATION_FAILED_RESPONSE
    assert result["writer_metadata"].status == "failed"
    assert result["audit_trace"][0].action == (
        "Writer failed closed after unexpected error"
    )
    assert result["audit_trace"][0].artifact_digests["draft_response"]
    assert "Unexpected Writer node failure" in caplog.text


@pytest.mark.asyncio
async def test_writer_node_rejects_fabricated_model_citation(monkeypatch):
    output = _generated_response(
        draft="Unsupported claim [doc_fabricated_clause_999].",
        citations=("[doc_fabricated_clause_999]",),
    )
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        _GeneratorStub(result=output),
    )

    result = await writer_node(_state())

    assert result["writer_metadata"].status == "failed"
    assert result["draft_response"] == GENERATION_FAILED_RESPONSE
