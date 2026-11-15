import json
from datetime import datetime, timezone

import pytest
import httpx
from openai import (
    APITimeoutError,
    BadRequestError,
    LengthFinishReasonError,
    OpenAIError,
)
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from app.core.config import settings
from app.documents.models import UploadedDocumentChunkRecord
from app.evidence.assembler import Citation, EvidenceAssembler, EvidencePackage
from app.graph.nodes.writer import (
    BLOCKED_RESPONSE,
    GENERATION_FAILED_RESPONSE,
    INSUFFICIENT_EVIDENCE_RESPONSE,
    WriterEvidenceError,
    WriterFact,
    WriterComparisonRow,
    StructuredWriterLLMResponse,
    _render_structured_writer_output,
    _normalize_writer_citations,
    WriterLLMResponse,
    _build_writer_messages,
    _generate_writer_response,
    _validate_evidence_packages,
    _validate_structured_citations,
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


def test_summary_intent_takes_precedence_over_requested_obligation_field():
    query = (
        "Summarize this uploaded employment contract, including salary, working "
        "hours, probation, notice period, and confidentiality obligations."
    )

    messages = _build_writer_messages(query, _package())
    payload = json.loads(messages[1]["content"])

    assert payload["REQUIRED_RESPONSE_TYPE"] == "summary"


def test_structured_summary_is_rendered_deterministically_with_exact_citations():
    package = _package()
    citation_id = package.citations[0].citation_id
    structured = StructuredWriterLLMResponse(
        response_type="summary",
        summary_facts=(
            WriterFact(
                text="The agreement requires 60 days written notice.",
                citation_ids=(citation_id,),
            ),
        ),
        unsupported_items=("The effective date was not present in the excerpts.",),
        evidence_sufficient=True,
    )

    rendered = _render_structured_writer_output(structured, package)

    assert rendered.draft_response == (
        "## Summary\n\n"
        f"- The agreement requires 60 days written notice. {citation_id}\n\n"
        "## Not verified\n\n"
        "- The effective date was not present in the excerpts."
    )
    assert rendered.citations_used == (citation_id,)
    assert _validate_writer_output(rendered, package) == (citation_id,)


def test_structured_comparison_is_rendered_as_a_valid_markdown_table():
    package = _package()
    citation_id = package.citations[0].citation_id
    structured = StructuredWriterLLMResponse(
        response_type="comparison",
        comparison_rows=(
            WriterComparisonRow(
                subject="Agreement 1",
                finding="Termination requires 60 days notice.",
                citation_ids=(citation_id,),
            ),
        ),
        evidence_sufficient=True,
    )

    rendered = _render_structured_writer_output(structured, package)

    assert "| Item | Finding |" in rendered.draft_response
    assert citation_id in rendered.draft_response
    assert _validate_writer_output(rendered, package) == (citation_id,)


def test_structured_writer_rejects_facts_without_citations():
    with pytest.raises(ValidationError):
        StructuredWriterLLMResponse(
            response_type="summary",
            summary_facts=(
                WriterFact(
                    text="Unsupported claim.",
                    citation_ids=(),
                ),
            ),
            evidence_sufficient=True,
        )


def test_validate_writer_output_accepts_only_exact_package_citations():
    package = _package()
    output = _generated_response()
    assert _validate_writer_output(output, package) == output.citations_used


def test_writer_accepts_exact_user_upload_citation_and_rejects_mutation():
    upload = UploadedDocumentChunkRecord(
        chunk_id="00000000-0000-0000-0000-000000000010",
        document_id="00000000-0000-0000-0000-000000000020",
        document_name="upload.pdf",
        page_number=2,
        chunk_ordinal=0,
        chunk_text="The uploaded agreement renews annually.",
        plaintext_sha256="c" * 64,
    )
    package = EvidenceAssembler().assemble([], [upload])
    citation_id = package.citations[0].citation_id
    output = _generated_response(
        draft=f"The user-uploaded agreement renews annually {citation_id}.",
        citations=(citation_id,),
    )

    assert _validate_writer_output(output, package) == (citation_id,)
    altered = output.model_copy(
        update={
            "draft_response": output.draft_response.replace("chunk_0", "chunk_1"),
            "citations_used": (citation_id.replace("chunk_0", "chunk_1"),),
        }
    )
    with pytest.raises(WriterEvidenceError, match="unknown"):
        _validate_writer_output(altered, package)


def test_uncited_model_prose_is_rejected():
    package = _package()
    output = _generated_response(
        draft="Model prose without an inline citation.",
        citations=("[doc_doc-1_clause_1]",),
    )

    with pytest.raises(WriterEvidenceError, match="included no inline citations"):
        _validate_writer_output(output, package)


def test_summary_normalization_appends_only_declared_approved_citations():
    package = _package()
    output = _generated_response(
        draft="The agreement requires 60 days written notice.",
        citations=("[doc_doc-1_clause_1]",),
    )

    normalized = _normalize_writer_citations(output, package)

    assert normalized.draft_response.endswith(
        "Sources: [doc_doc-1_clause_1]"
    )
    assert _validate_writer_output(normalized, package) == (
        "[doc_doc-1_clause_1]",
    )


def test_summary_normalization_deduplicates_valid_declared_citations():
    package = _package()
    citation_id = package.citations[0].citation_id
    output = _generated_response(
        draft="The agreement requires notice.",
        citations=(citation_id, citation_id),
    )

    normalized = _normalize_writer_citations(output, package)

    assert normalized.citations_used == (citation_id,)
    assert normalized.draft_response.count(citation_id) == 1
    assert _validate_writer_output(normalized, package) == (citation_id,)


def test_summary_normalization_never_repairs_unknown_citations():
    package = _package()
    output = _generated_response(
        draft="Unsupported claim.",
        citations=("[doc_unknown_clause_999]",),
    )

    normalized = _normalize_writer_citations(output, package)

    assert normalized == output
    with pytest.raises(WriterEvidenceError, match="unknown"):
        _validate_writer_output(normalized, package)


def test_non_summary_normalization_does_not_bypass_format_contracts():
    package = _package()
    output = _generated_response(
        draft="Not a Markdown obligations list.",
        citations=("[doc_doc-1_clause_1]",),
        response_type="obligations",
    )

    normalized = _normalize_writer_citations(output, package)

    assert normalized == output
    with pytest.raises(WriterEvidenceError, match="no inline citations"):
        _validate_writer_output(normalized, package)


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
async def test_writer_recovers_once_from_length_limited_structured_revision(
    monkeypatch,
):
    expected = _generated_response()
    truncated = ChatCompletion.model_validate(
        {
            "id": "length-limited-writer-response",
            "choices": [
                {
                    "finish_reason": "length",
                    "index": 0,
                    "message": {"role": "assistant", "content": "{"},
                }
            ],
            "created": 0,
            "model": "test-writer",
            "object": "chat.completion",
        }
    )
    length_error = LengthFinishReasonError(completion=truncated)
    calls = []

    async def reach_limit(client, user_query, package, revision_feedback=None):
        calls.append("initial")
        raise length_error

    async def recover(client, user_query, package, revision_feedback=None):
        calls.append("recovery")
        return expected

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.graph.nodes.writer.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_structured_writer_response",
        reach_limit,
    )
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_length_recovery_writer_response",
        recover,
    )

    result = await _generate_writer_response("query", _package())

    assert result is expected
    assert calls == ["initial", "recovery"]


@pytest.mark.asyncio
async def test_writer_reconsiders_nonempty_uploaded_evidence_once(monkeypatch):
    upload = UploadedDocumentChunkRecord(
        chunk_id="00000000-0000-0000-0000-000000000010",
        document_id="00000000-0000-0000-0000-000000000020",
        document_name="employment.pdf",
        page_number=1,
        chunk_ordinal=0,
        chunk_text="The employee's salary is EUR 3,800 per month.",
        plaintext_sha256="c" * 64,
    )
    package = EvidenceAssembler().assemble([], [upload])
    citation_id = package.citations[0].citation_id
    insufficient = WriterLLMResponse(
        draft_response="The evidence is insufficient.",
        response_type="insufficient_evidence",
        citations_used=(),
        evidence_sufficient=False,
        insufficiency_reason="No approved contract evidence.",
    )
    recovered = _generated_response(
        draft=f"The salary is EUR 3,800 per month {citation_id}.",
        citations=(citation_id,),
    )
    calls = []

    async def first_attempt(client, user_query, package, revision_feedback=None):
        calls.append("initial")
        return insufficient

    async def recover(client, user_query, package, revision_feedback=None):
        calls.append("upload_recovery")
        return recovered

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.graph.nodes.writer.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_structured_writer_response",
        first_attempt,
    )
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_upload_evidence_recovery_response",
        recover,
    )

    result = await _generate_writer_response("Summarize the salary.", package)

    assert result is recovered
    assert calls == ["initial", "upload_recovery"]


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


@pytest.mark.asyncio
async def test_writer_repairs_invalid_uploaded_document_format_once(monkeypatch):
    upload = UploadedDocumentChunkRecord(
        chunk_id="00000000-0000-0000-0000-000000000010",
        document_id="00000000-0000-0000-0000-000000000020",
        document_name="employment.pdf",
        page_number=1,
        chunk_ordinal=0,
        chunk_text="The notice period is one month.",
        plaintext_sha256="c" * 64,
    )
    package = EvidenceAssembler().assemble([], [upload])
    citation_id = package.citations[0].citation_id
    malformed = _generated_response(
        draft="The notice period is one month [upload_unknown_page_1_chunk_0].",
        citations=("[upload_unknown_page_1_chunk_0]",),
    )
    recovered = _generated_response(
        draft=f"## Summary\n\nThe notice period is one month {citation_id}.",
        citations=(citation_id,),
    )
    recovery = _GeneratorStub(result=recovered)
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        _GeneratorStub(result=malformed),
    )
    monkeypatch.setattr("app.graph.nodes.writer._recover_writer_format", recovery)

    result = await writer_node(_state(package=package))

    assert result["draft_response"] == recovered.draft_response
    assert result["writer_metadata"].status == "generated"
    assert result["writer_metadata"].citations_used == (citation_id,)
    assert len(recovery.calls) == 1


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
async def test_writer_node_marks_application_rendered_claim_contract(monkeypatch):
    package = _package()
    citation_id = package.citations[0].citation_id
    output = StructuredWriterLLMResponse(
        response_type="summary",
        summary_facts=(
            WriterFact(
                text="The agreement requires 60 days written notice.",
                citation_ids=(citation_id,),
            ),
        ),
        evidence_sufficient=True,
    )
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        _GeneratorStub(result=output),
    )

    result = await writer_node(_state(package=package))

    assert result["writer_metadata"].render_contract_version == (
        "cora.writer-claims.v1"
    )
    assert result["writer_metadata"].citations_used == (citation_id,)
    assert result["draft_response"].startswith("## Summary\n\n-")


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


# ── Gateway citation-token encoding repair ──────────────────────────────────
# The configured ConfidentialMind gateway returns approved citation tokens
# without square brackets (and sometimes with CJK full-width brackets or
# escaped underscores) despite prompt rule 3. That formatting variance used to
# fail the strict membership check and surface GENERATION_FAILED_RESPONSE.


def test_structured_citations_repair_known_gateway_encodings():
    package = _package(_record(record_id=1, document_id="doc-1"))
    approved = package.citations[0].citation_id
    assert approved == "[doc_doc-1_clause_1]"
    allowed = {approved}

    bare = approved.strip("[]")
    full_width = f"【{bare}】"
    escaped = approved.replace("_", "\\_")

    for variant in (bare, full_width, escaped, f"  {bare}  "):
        assert _validate_structured_citations((variant,), allowed) == (approved,)


def test_structured_citations_still_reject_genuinely_unknown_ids():
    package = _package(_record(record_id=1, document_id="doc-1"))
    allowed = {package.citations[0].citation_id}

    # Normalization must never invent a citation that is not in the package.
    for unknown in ("doc_doc-9_clause_9", "[doc_doc-9_clause_9]", "fabricated"):
        with pytest.raises(WriterEvidenceError, match="unknown citation IDs"):
            _validate_structured_citations((unknown,), allowed)


# ── Schema-invalid structured response ──────────────────────────────────────
# The gateway sometimes returns a self-contradictory object (for example
# evidence_sufficient=false together with unsupported_items or facts). The
# SDK raises pydantic ValidationError from parse(), which previously escaped
# every recovery branch and failed the whole answer.


def _contradictory_schema_error() -> ValidationError:
    with pytest.raises(ValidationError) as info:
        StructuredWriterLLMResponse.model_validate(
            {
                "evidence_sufficient": False,
                "response_type": "insufficient_evidence",
                "insufficiency_reason": "No details related to the vendor.",
                "summary_facts": [
                    {"text": "A vendor fact.", "citation_ids": ["[doc_doc-1_clause_1]"]}
                ],
            }
        )
    return info.value


@pytest.mark.asyncio
async def test_writer_recovers_once_from_schema_invalid_structured_response(
    monkeypatch,
):
    expected = _generated_response()
    calls = []

    async def invalid(client, user_query, package, revision_feedback=None):
        calls.append("schema")
        raise _contradictory_schema_error()

    async def recovery(user_query, package, revision_feedback=None):
        calls.append("recovery")
        return expected

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.graph.nodes.writer.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_structured_writer_response", invalid
    )
    monkeypatch.setattr("app.graph.nodes.writer._recover_writer_format", recovery)

    result = await _generate_writer_response("query", _package())

    assert result is expected
    assert calls == ["schema", "recovery"]


@pytest.mark.asyncio
async def test_writer_schema_recovery_is_bounded(monkeypatch):
    calls = []

    async def invalid(client, user_query, package, revision_feedback=None):
        calls.append("schema")
        raise _contradictory_schema_error()

    async def still_invalid(user_query, package, revision_feedback=None):
        calls.append("recovery")
        raise _contradictory_schema_error()

    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.graph.nodes.writer.get_llm_client", lambda: object())
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_structured_writer_response", invalid
    )
    monkeypatch.setattr("app.graph.nodes.writer._recover_writer_format", still_invalid)

    with pytest.raises(ValidationError):
        await _generate_writer_response("query", _package())
    assert calls == ["schema", "recovery"]


def test_insufficient_answer_may_list_unverified_items_but_not_facts():
    # Prompt rule 11 asks for unsupported_items; the insufficient path always
    # renders the fixed INSUFFICIENT_EVIDENCE_RESPONSE, so listing them is safe.
    allowed = StructuredWriterLLMResponse.model_validate(
        {
            "evidence_sufficient": False,
            "response_type": "insufficient_evidence",
            "insufficiency_reason": "No escrow language in the excerpts.",
            "unsupported_items": ["Contracts with source code escrow provisions"],
        }
    )
    assert allowed.unsupported_items

    with pytest.raises(ValidationError, match="cannot contain generated facts"):
        StructuredWriterLLMResponse.model_validate(
            {
                "evidence_sufficient": False,
                "response_type": "insufficient_evidence",
                "insufficiency_reason": "No escrow language in the excerpts.",
                "summary_facts": [
                    {"text": "A fact.", "citation_ids": ["[doc_doc-1_clause_1]"]}
                ],
            }
        )


# ── Prose-output citation encodings ─────────────────────────────────────────
# The JSON-fallback / format-recovery path returns prose plus citations_used.
# The gateway drops brackets there too ("doc_x_clause_1"), which previously
# failed validation and surfaced GENERATION_FAILED_RESPONSE.


def test_prose_output_with_bare_citation_ids_is_repaired_and_validates():
    package = _package(_record(record_id=1, document_id="doc-1"))
    approved = package.citations[0].citation_id
    bare = approved[1:-1]
    output = _generated_response(
        draft=f"The agreement requires 60 days written notice {bare}.",
        citations=(bare,),
        response_type="obligations",
    )

    repaired = _normalize_writer_citations(output, package)

    assert repaired.citations_used == (approved,)
    assert approved in repaired.draft_response
    assert f"[{approved}]" not in repaired.draft_response


def test_prose_output_repairs_full_width_and_escaped_inline_ids():
    package = _package(_record(record_id=1, document_id="doc-1"))
    approved = package.citations[0].citation_id
    inner = approved[1:-1]
    output = _generated_response(
        draft=f"First \u3010{inner}\u3011. Second [{inner.replace('_', chr(92) + '_')}].",
        citations=(approved,),
    )

    repaired = _normalize_writer_citations(output, package)

    assert repaired.draft_response.count(approved) == 2


def test_prose_output_never_invents_unknown_citations():
    package = _package(_record(record_id=1, document_id="doc-1"))
    output = _generated_response(
        draft="Fabricated support doc_doc-9_clause_9.",
        citations=("doc_doc-9_clause_9",),
        response_type="obligations",
    )

    repaired = _normalize_writer_citations(output, package)

    assert repaired.citations_used == ("doc_doc-9_clause_9",)
    with pytest.raises(WriterEvidenceError, match="unknown citation IDs"):
        _validate_writer_output(repaired, package)


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_insufficiency_reason_does_not_invalidate_a_supported_answer(blank):
    # The gateway sent insufficiency_reason="" with a valid answer; strict
    # validation turned it into "temporarily unavailable".
    structured = StructuredWriterLLMResponse.model_validate_json(
        json.dumps(
            {
                "response_type": "summary",
                "summary_facts": [
                    {"text": "Notice is 30 days.", "citation_ids": ["[doc_d_clause_1]"]}
                ],
                "evidence_sufficient": True,
                "insufficiency_reason": blank,
            }
        )
    )
    assert structured.insufficiency_reason is None
    prose = WriterLLMResponse(
        draft_response="Notice is 30 days [doc_d_clause_1].",
        response_type="summary",
        citations_used=("[doc_d_clause_1]",),
        evidence_sufficient=True,
        insufficiency_reason=blank,
    )
    assert prose.insufficiency_reason is None


def test_real_insufficiency_reason_with_a_supported_answer_is_still_rejected():
    with pytest.raises(ValidationError):
        WriterLLMResponse(
            draft_response="Notice is 30 days [doc_d_clause_1].",
            response_type="summary",
            citations_used=("[doc_d_clause_1]",),
            evidence_sufficient=True,
            insufficiency_reason="Evidence does not cover this.",
        )


@pytest.mark.asyncio
async def test_structured_answer_citing_a_bare_document_id_gets_one_recovery(monkeypatch):
    # The gateway cited "doc_<id>" without its clause; that failed before the
    # recovery step and a supported answer was published as "unavailable".
    package = _package()
    citation_id = package.citations[0].citation_id
    document_only = citation_id.split("_clause_")[0].lstrip("[")
    invalid = StructuredWriterLLMResponse(
        response_type="summary",
        summary_facts=(WriterFact(text="Notice is 60 days.", citation_ids=(document_only,)),),
        evidence_sufficient=True,
    )
    recovered = StructuredWriterLLMResponse(
        response_type="summary",
        summary_facts=(WriterFact(text="Notice is 60 days.", citation_ids=(citation_id,)),),
        evidence_sufficient=True,
    )
    recovery = _GeneratorStub(result=recovered)
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response", _GeneratorStub(result=invalid)
    )
    monkeypatch.setattr("app.graph.nodes.writer._recover_writer_format", recovery)

    result = await writer_node(_state(package=package))

    assert result["writer_metadata"].status == "generated"
    assert result["writer_metadata"].citations_used == (citation_id,)
    assert len(recovery.calls) == 1


@pytest.mark.asyncio
async def test_bare_document_id_recovery_is_bounded(monkeypatch):
    package = _package()
    document_only = package.citations[0].citation_id.split("_clause_")[0].lstrip("[")
    invalid = StructuredWriterLLMResponse(
        response_type="summary",
        summary_facts=(WriterFact(text="Notice is 60 days.", citation_ids=(document_only,)),),
        evidence_sufficient=True,
    )
    recovery = _GeneratorStub(result=invalid)
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response", _GeneratorStub(result=invalid)
    )
    monkeypatch.setattr("app.graph.nodes.writer._recover_writer_format", recovery)

    result = await writer_node(_state(package=package))

    assert result["writer_metadata"].status != "generated"
    assert len(recovery.calls) == 1


def test_html_entities_from_the_model_are_decoded_for_users():
    # The gateway wrote quotes as "&#34;"; users saw `(&#34;CUTANEA&#34;)`.
    fact = WriterFact(text='Cutanea Life Sciences, Inc. (&#34;CUTANEA&#34;) &amp; Ferrer', citation_ids=("[doc_d_clause_1]",))
    assert fact.text == 'Cutanea Life Sciences, Inc. ("CUTANEA") & Ferrer'
    row = WriterComparisonRow(subject="A &#39;B&#39;", finding="x &lt; y", citation_ids=("[doc_d_clause_1]",))
    assert (row.subject, row.finding) == ("A 'B'", "x < y")
    prose = WriterLLMResponse(
        draft_response="Party (&#34;Oxbow&#34;) [doc_d_clause_1].",
        response_type="summary",
        citations_used=("[doc_d_clause_1]",),
        evidence_sufficient=True,
    )
    assert prose.draft_response == 'Party ("Oxbow") [doc_d_clause_1].'


def _vivint_package() -> EvidencePackage:
    return _package(
        _record(record_id=1, document_id="viv", text="NON-COMPETITION AGREEMENT AMENDMENT NO. 1"),
        _record(record_id=1_000_001, document_id="viv",
                text="This Amendment amends the Non-Competition Agreement dated September 30, 2014."),
        _record(record_id=1_000_002, document_id="viv", text="Notices shall be sent to the addresses above."),
        _record(record_id=7, document_id="other", text="An unrelated agreement dated September 30, 2014."),
    )


def _render_summary(text: str, citation_ids: tuple[str, ...], package: EvidencePackage) -> tuple[str, ...]:
    structured = StructuredWriterLLMResponse(
        response_type="summary",
        summary_facts=(WriterFact(text=text, citation_ids=citation_ids),),
        evidence_sufficient=True,
    )
    return _render_structured_writer_output(structured, package).citations_used


def test_a_date_cited_to_the_wrong_excerpt_gets_its_real_source_added():
    # Seen in pre-production testing: the date came from a full-text passage
    # but was cited only to the "Document Name" clause.
    cited = _render_summary(
        "It amends the Non-Competition Agreement dated September 30, 2014.",
        ("[doc_viv_clause_1]",),
        _vivint_package(),
    )
    assert cited == ("[doc_viv_clause_1]", "[doc_viv_clause_1000001]")


def test_supporting_citation_is_only_added_from_the_same_contract_and_when_unambiguous():
    package = _vivint_package()
    # Already supported: unchanged.
    assert _render_summary(
        "Dated September 30, 2014.", ("[doc_viv_clause_1000001]",), package
    ) == ("[doc_viv_clause_1000001]",)
    # The number exists only in another contract: never borrowed across contracts.
    assert _render_summary(
        "It has a 90 day term.", ("[doc_viv_clause_1]",), package
    ) == ("[doc_viv_clause_1]",)
    # Spelled-out or absent numbers: left exactly as written, never blocked.
    assert _render_summary(
        "Notice lasts five (5) days.", ("[doc_viv_clause_1000002]",), package
    ) == ("[doc_viv_clause_1000002]",)


@pytest.mark.asyncio
async def test_retrieval_outage_is_reported_as_temporary_not_as_no_match():
    # With the contract database unreachable, users were told "I couldn't
    # find matching contract information" - an outage posing as an answer.
    state = _state(package=_package())
    state["retrieval_failed"] = True

    result = await writer_node(state)

    assert result["draft_response"] == GENERATION_FAILED_RESPONSE
    assert result["writer_metadata"].status == "failed"


def test_citations_repeated_inside_fact_text_are_removed_only_when_listed():
    # Gemma4 wrote "...three months' notice [doc_x_clause_1]." and also listed
    # the ID; the listed token is dropped, an unlisted one is still rejected.
    fact = WriterFact(text="Notice is three months [doc_x_clause_1].", citation_ids=("[doc_x_clause_1]",))
    assert fact.text == "Notice is three months."
    row = WriterComparisonRow(subject="A [doc_x_clause_1]", finding="60 days [doc_x_clause_1]", citation_ids=("[doc_x_clause_1]",))
    assert (row.subject, row.finding) == ("A", "60 days")
    with pytest.raises(ValidationError, match="must not embed citation tokens"):
        WriterFact(text="Notice is 60 days [doc_other_clause_9].", citation_ids=("[doc_x_clause_1]",))


def test_direct_answer_and_match_count_lead_the_rendered_answer():
    from app.graph.nodes.writer import _structured_claims
    from app.graph.state import ClauseMatchCount

    package = _package(_record(), _record(record_id=2, document_id="doc-2"))
    first, second = (c.citation_id for c in package.citations)
    structured = StructuredWriterLLMResponse(
        response_type="summary",
        direct_answer=WriterFact(
            text="Both agreements require written notice before termination.",
            citation_ids=(first, second),
        ),
        summary_facts=(
            WriterFact(text="Agreement 1 requires 60 days written notice.", citation_ids=(first,)),
            WriterFact(text="Agreement 2 requires 60 days written notice.", citation_ids=(second,)),
        ),
        evidence_sufficient=True,
    )

    count = ClauseMatchCount(clause_types=("Termination",), documents=7)

    listed = _render_structured_writer_output(structured, package, count)
    single = _render_structured_writer_output(structured, package)

    # A list leads with the count line and no generated sentence.
    lines = listed.draft_response.split("\n\n")
    assert lines[0] == (
        "**7 contracts** in the database contain a Termination clause; "
        "2 of them are summarised below."
    )
    assert lines[1] == "## Summary"
    assert len(_structured_claims(structured, package, count)) == 2
    # Otherwise the cited direct answer leads, and is reviewed like any fact.
    assert single.draft_response.startswith("Both agreements require written notice")
    claims = _structured_claims(structured, package)
    assert claims[0].text.startswith("Both agreements")
    assert len(claims) == 3
    for rendered in (listed, single):
        assert _validate_writer_output(rendered, package) == rendered.citations_used


def test_count_line_and_cited_lead_are_accepted_before_a_comparison_table():
    from app.graph.state import ClauseMatchCount

    package = _package()
    citation_id = package.citations[0].citation_id
    structured = StructuredWriterLLMResponse(
        response_type="comparison",
        direct_answer=WriterFact(text="Termination requires notice.", citation_ids=(citation_id,)),
        comparison_rows=(
            WriterComparisonRow(
                subject="Agreement 1", finding="60 days written notice.", citation_ids=(citation_id,)
            ),
        ),
        evidence_sufficient=True,
    )

    rendered = _render_structured_writer_output(
        structured, package, ClauseMatchCount(clause_types=("Termination",), documents=1)
    )

    assert rendered.draft_response.startswith("**1 contract** in the database contains a Termination clause.")
    assert "Termination requires notice." not in rendered.draft_response
    single = _render_structured_writer_output(structured, package)
    assert single.draft_response.startswith("Termination requires notice.")
    assert _validate_writer_output(single, package) == (citation_id,)
    assert _validate_writer_output(rendered, package) == (citation_id,)


def test_uncited_text_before_a_comparison_table_is_rejected():
    package = _package()
    citation_id = package.citations[0].citation_id
    output = _generated_response(
        draft=(
            "Here is everything you need to know.\n\n"
            "| Item | Finding |\n| --- | --- |\n"
            f"| Agreement 1 | 60 days written notice. {citation_id} |"
        ),
        citations=(citation_id,),
        response_type="comparison",
    )

    with pytest.raises(WriterEvidenceError, match="cited direct answer"):
        _validate_writer_output(output, package)


def test_insufficient_evidence_cannot_carry_a_direct_answer():
    with pytest.raises(ValidationError):
        StructuredWriterLLMResponse(
            response_type="insufficient_evidence",
            direct_answer=WriterFact(text="Something.", citation_ids=("[doc_x_clause_1]",)),
            evidence_sufficient=False,
            insufficiency_reason="nothing relevant",
        )


def test_prompt_requires_substantive_facts_and_leaves_the_total_to_the_application():
    messages = _build_writer_messages("Which contracts have a non-compete clause?", _package())

    prompt = messages[0]["content"]
    assert "Never write a fact that only says a contract contains" in prompt
    assert "up to ten contracts (not five)" in prompt
    assert "Never state how many contracts match in total" in prompt
    assert "never only the name of the clause type" in prompt
    assert 'Never generalise it to "each party"' in prompt


def _revision_flagging(claim_index: int, support: str = "partially_supported"):
    from app.graph.state import ClaimVerdict, CriticVerdict

    return CriticVerdict(
        decision="revise",
        issues=(f"Claim {claim_index + 1} {support}",),
        revision_instructions=("Cite only what the excerpts say.",),
        policy_ok=True,
        leakage_ok=True,
        citations_ok=True,
        claim_verdicts=(ClaimVerdict(claim_index=claim_index, support=support),),
    )


def _overview_with_direct_answer(package):
    first, second = (c.citation_id for c in package.citations)
    return StructuredWriterLLMResponse(
        response_type="summary",
        direct_answer=WriterFact(
            text="Both agreements are governed by New York law and cap liability.",
            citation_ids=(first,),
        ),
        summary_facts=(
            WriterFact(text="Agreement 1 requires 60 days written notice.", citation_ids=(first,)),
            WriterFact(text="Agreement 2 requires 60 days written notice.", citation_ids=(second,)),
        ),
        evidence_sufficient=True,
    )


def test_revision_drops_a_direct_answer_the_critic_flagged():
    from app.graph.nodes.writer import _drop_flagged_direct_answer, _structured_claims

    package = _package(_record(), _record(record_id=2, document_id="doc-2"))
    draft = _overview_with_direct_answer(package)

    revised = _drop_flagged_direct_answer(draft, _revision_flagging(0), None)

    assert revised.direct_answer is None
    assert revised.summary_facts == draft.summary_facts
    claims = _structured_claims(revised, package)
    assert [c.text for c in claims] == [f.text for f in draft.summary_facts]
    rendered = _render_structured_writer_output(revised, package)
    assert _validate_writer_output(rendered, package) == rendered.citations_used


def test_revision_keeps_the_direct_answer_when_only_other_claims_were_flagged():
    from app.graph.nodes.writer import _drop_flagged_direct_answer
    from app.graph.state import ClauseMatchCount

    package = _package(_record(), _record(record_id=2, document_id="doc-2"))
    draft = _overview_with_direct_answer(package)

    assert _drop_flagged_direct_answer(draft, _revision_flagging(1, "unsupported"), None) is draft
    assert _drop_flagged_direct_answer(draft, _revision_flagging(0, "supported"), None) is draft
    assert _drop_flagged_direct_answer(draft, None, None) is draft
    # With a count line, claim 0 is a fact, not the (unrendered) direct answer.
    count = ClauseMatchCount(clause_types=("Termination",), documents=7)
    assert _drop_flagged_direct_answer(draft, _revision_flagging(0), count) is draft


def test_prompt_limits_the_direct_answer_to_its_own_citations():
    prompt = _build_writer_messages("Tell me about IBM contracts.", _package())[0]["content"]

    assert "never combine facts from excerpts it does not cite" in prompt
    assert "only names the agreements found and their parties" in prompt
