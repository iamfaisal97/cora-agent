from datetime import date, datetime, timezone

import pytest
import asyncpg
from openai import OpenAIError
from pydantic import ValidationError
from uuid import UUID, uuid4

from app.documents.models import UploadedDocumentContext
from app.graph.state import (
    AccessScope,
    GovernanceMetadata,
    RetrievalConstraints,
    UserContext,
)
from app.retrieval.models import (
    ContractClauseRecord,
    GovernedRetrievalRequest,
    RetrievalToolInput,
)
import app.retrieval.node as retrieval_node_module
from app.retrieval.node import _deduplicate, _request_from_state, retrieval_node


@pytest.fixture(autouse=True)
def _stub_match_count(monkeypatch):
    """Unit tests never reach PostgreSQL for the presentation-only count."""
    calls = []

    async def fake_count(request):
        calls.append(request)
        return 42

    monkeypatch.setattr(retrieval_node_module, "count_matching_documents", fake_count)
    return calls


def _make_record(record_id=1, document_id="doc-1"):
    return ContractClauseRecord(
        id=record_id,
        document_id=document_id,
        filename="contract.pdf",
        document_name="Master Agreement",
        clause_type="termination",
        clause_text="Termination requires 60 days notice.",
        answer_label="Yes",
        source_row=2,
        source_column="Termination-Answer",
        metadata={"dataset": "CUAD"},
        created_at=datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc),
    )


scoped_user = UserContext(
    user_id="f1",
    roles=["faculty"],
    department="Physics",
    is_authorized=True,
    access_scope=AccessScope(
        accessible_departments=["Physics"], max_sensitivity="internal"
    ),
)


class _SearchStub:
    def __init__(self, records):
        self.records = records
        self.calls = []

    async def __call__(self, request):
        self.calls.append(request)
        return list(self.records)


class _FailingSearchStub:
    def __init__(self, error):
        self.error = error
        self.calls = []

    async def __call__(self, request):
        self.calls.append(request)
        raise self.error


def _validation_error() -> ValidationError:
    try:
        RetrievalToolInput(query="")
    except ValidationError as exc:
        return exc
    raise AssertionError("invalid retrieval input unexpectedly validated")


def _make_state(selected_tools=None, governance=None, include_governance=True):
    state = {
        "trace_id": "trace-1",
        "user_query": "when does contract X expire?",
        "user_context": scoped_user,
        "retrieval_constraints": RetrievalConstraints(
            departments=["Physics"],
            clause_types=["termination"],
            selected_tools=selected_tools or [],
        ),
        "audit_trace": [],
    }
    if include_governance:
        state["governance_metadata"] = governance or GovernanceMetadata(
            is_compliant=True
        )
    return state


def _patch_searches(monkeypatch, structured_records=None, semantic_records=None):
    structured = _SearchStub(structured_records or [])
    semantic = _SearchStub(semantic_records or [])
    monkeypatch.setattr("app.retrieval.node.structured_search", structured)
    monkeypatch.setattr("app.retrieval.node.semantic_search", semantic)
    return structured, semantic


def test_request_from_state_maps_scope_and_constraints():
    state = _make_state(selected_tools=["search_contracts"])
    request = _request_from_state(state)
    assert isinstance(request, GovernedRetrievalRequest)
    assert request.query == "when does contract X expire?"
    assert request.clause_types == ["termination"]
    assert request.allowed_departments == ["Physics"]
    assert request.max_sensitivity == "internal"
    assert request.limit == 10


def test_request_from_state_handles_missing_scope_and_constraints():
    plain_user = UserContext(user_id="u1", roles=["faculty"], department="Physics")
    state = {"user_query": "q", "user_context": plain_user}
    with pytest.raises(RuntimeError, match="Governance-resolved access scope"):
        _request_from_state(state)


def test_request_from_state_uses_governance_narrowed_departments():
    user = UserContext(
        user_id="rs1",
        roles=["research_services"],
        department="Research",
        is_authorized=True,
        access_scope=AccessScope(
            accessible_departments=["Research", "Legal", "Finance", "Procurement"],
            max_sensitivity="confidential",
        ),
    )
    state = {
        "user_query": "show Finance contracts",
        "user_context": user,
        "retrieval_constraints": RetrievalConstraints(departments=["Finance"]),
    }

    request = _request_from_state(state)

    assert request.allowed_departments == ["Finance"]
    assert request.max_sensitivity == "confidential"


def test_deduplicate_keeps_first_occurrence_by_id():
    first = _make_record(record_id=1, document_id="doc-first")
    second = _make_record(record_id=2, document_id="doc-2")
    duplicate = _make_record(record_id=1, document_id="doc-duplicate")
    third = _make_record(record_id=3, document_id="doc-3")
    result = _deduplicate([first, second, duplicate, third])
    assert [record.id for record in result] == [1, 2, 3]
    assert result[0].document_id == "doc-first"


@pytest.mark.asyncio
async def test_retrieval_node_skips_when_governance_not_evaluated(monkeypatch):
    structured, semantic = _patch_searches(monkeypatch)
    state = _make_state(include_governance=False)
    result = await retrieval_node(state)
    assert result["retrieved_clauses"] == []
    assert structured.calls == []
    assert semantic.calls == []
    audit = result["audit_trace"][0]
    assert audit.node_name == "retrieval"
    assert "skipped" in audit.action
    assert "not evaluated" in audit.action


@pytest.mark.asyncio
async def test_retrieval_node_skips_when_governance_rejects(monkeypatch):
    structured, semantic = _patch_searches(monkeypatch)
    state = _make_state(
        governance=GovernanceMetadata(
            is_compliant=False, rejection_reason="Critical-risk request rejected"
        )
    )
    result = await retrieval_node(state)
    assert result["retrieved_clauses"] == []
    assert structured.calls == []
    assert semantic.calls == []
    audit = result["audit_trace"][0]
    assert "skipped" in audit.action
    assert "Critical-risk request rejected" in audit.action


@pytest.mark.asyncio
async def test_retrieval_node_skips_when_user_is_not_authorized(monkeypatch):
    structured, semantic = _patch_searches(monkeypatch)
    state = _make_state(selected_tools=["search_contracts"])
    state["user_context"] = UserContext(
        user_id="u1", roles=["faculty"], department="Physics"
    )

    result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert structured.calls == []
    assert semantic.calls == []
    assert "missing authorization" in result["audit_trace"][0].action


@pytest.mark.asyncio
async def test_retrieval_node_passes_vendor_and_expiry_constraints_to_search(monkeypatch):
    structured, semantic = _patch_searches(monkeypatch)
    state = _make_state(selected_tools=["search_contracts"])
    state["retrieval_constraints"] = RetrievalConstraints(
        departments=["Physics"],
        vendors=["Nokia"],
        expiring_before="2026-12-31",
        selected_tools=["search_contracts"],
    )

    result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert len(structured.calls) == 1
    assert semantic.calls == []
    request = structured.calls[0]
    assert request.vendors == ["Nokia"]
    assert request.expiring_before == date(2026, 12, 31)
    audit = result["audit_trace"][0]
    assert "Applied vendor filter: ['Nokia']" in audit.policy_decisions
    assert "Applied expiration cutoff: 2026-12-31" in audit.policy_decisions


@pytest.mark.asyncio
async def test_retrieval_node_rejects_unknown_tools_before_dispatch(monkeypatch):
    structured, semantic = _patch_searches(monkeypatch)
    state = _make_state(selected_tools=["unknown_database_agent"])

    result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert structured.calls == []
    assert semantic.calls == []
    audit = result["audit_trace"][0]
    assert audit.action == "Retrieval failed"
    assert "unknown_database_agent" in audit.policy_decisions[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("departments", [[], ["*", "Finance"]])
async def test_retrieval_node_rejects_invalid_governed_scope_before_dispatch(
    monkeypatch, departments
):
    structured, semantic = _patch_searches(monkeypatch)
    state = _make_state(selected_tools=["search_contracts"])
    state["retrieval_constraints"] = RetrievalConstraints(
        departments=departments,
        selected_tools=["search_contracts"],
    )

    result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert structured.calls == []
    assert semantic.calls == []
    assert result["audit_trace"][0].action == "Retrieval failed"
    assert "ValidationError" in result["audit_trace"][0].policy_decisions[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selected_tools", "target", "error"),
    [
        (["search_contracts"], "structured_search", RuntimeError("database unavailable")),
        (["semantic_clause_search"], "semantic_search", OSError("embedding gateway unavailable")),
        (["search_contracts"], "structured_search", asyncpg.PostgresError("query failed")),
        (["semantic_clause_search"], "semantic_search", OpenAIError("gateway failed")),
        (["hybrid_clause_search"], "hybrid_search", TimeoutError("search timed out")),
        (["search_contracts"], "structured_search", _validation_error()),
    ],
)
async def test_retrieval_node_logs_and_audits_search_failures(
    monkeypatch, selected_tools, target, error, caplog
):
    failing = _FailingSearchStub(error)
    monkeypatch.setattr(f"app.retrieval.node.{target}", failing)
    state = _make_state(selected_tools=selected_tools)

    with caplog.at_level("ERROR"):
        result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert len(failing.calls) == 1
    audit = result["audit_trace"][0]
    assert audit.action == "Retrieval failed"
    assert audit.tools_invoked == selected_tools
    assert audit.policy_decisions == [f"{type(error).__name__}: {error}"]
    assert "Governed retrieval failed" in caplog.text


@pytest.mark.asyncio
async def test_retrieval_node_compliant_no_tools_invokes_nothing(monkeypatch):
    structured, semantic = _patch_searches(monkeypatch)
    state = _make_state(selected_tools=[])
    result = await retrieval_node(state)
    assert result["retrieved_clauses"] == []
    assert structured.calls == []
    assert semantic.calls == []
    audit = result["audit_trace"][0]
    assert audit.action == "Retrieval failed"
    assert audit.tools_invoked == []
    assert "selected_tools cannot be empty" in audit.policy_decisions[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformed_state",
    [
        {},
        {"user_context": {"is_authorized": True}},
    ],
)
async def test_retrieval_node_fails_closed_on_malformed_state(
    monkeypatch, malformed_state
):
    structured, semantic = _patch_searches(monkeypatch)

    result = await retrieval_node(malformed_state)

    assert result["retrieved_clauses"] == []
    assert structured.calls == []
    assert semantic.calls == []
    assert result["audit_trace"][0].action == "Retrieval failed closed"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [KeyError("unexpected"), TypeError("bad result")])
async def test_retrieval_node_fails_closed_on_unexpected_dispatch_error(
    monkeypatch, error
):
    failing = _FailingSearchStub(error)
    monkeypatch.setattr("app.retrieval.node.structured_search", failing)
    state = _make_state(selected_tools=["search_contracts"])

    result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert len(failing.calls) == 1
    assert result["audit_trace"][0].action == "Retrieval failed closed"
    assert type(error).__name__ in result["audit_trace"][0].policy_decisions[0]


@pytest.mark.asyncio
async def test_retrieval_node_runs_structured_for_search_contracts(monkeypatch):
    records = [_make_record(1, "doc-1"), _make_record(2, "doc-2")]
    structured, semantic = _patch_searches(monkeypatch, structured_records=records)
    state = _make_state(selected_tools=["search_contracts"])
    result = await retrieval_node(state)
    assert len(structured.calls) == 1
    assert semantic.calls == []
    assert len(result["retrieved_clauses"]) == 2
    audit = result["audit_trace"][0]
    assert audit.node_name == "retrieval"
    assert audit.tools_invoked == ["search_contracts"]
    assert audit.records_accessed == ["doc-1", "doc-2"]
    assert audit.policy_decisions


@pytest.mark.asyncio
async def test_retrieval_node_runs_semantic_for_semantic_clause_search(monkeypatch):
    records = [_make_record(1, "doc-1")]
    structured, semantic = _patch_searches(monkeypatch, semantic_records=records)
    state = _make_state(selected_tools=["semantic_clause_search"])
    result = await retrieval_node(state)
    assert structured.calls == []
    assert len(semantic.calls) == 1
    assert len(result["retrieved_clauses"]) == 1
    audit = result["audit_trace"][0]
    assert audit.tools_invoked == ["semantic_clause_search"]
    assert audit.records_accessed == ["doc-1"]


@pytest.mark.asyncio
async def test_retrieval_node_dedupes_across_both_tools(monkeypatch):
    structured, semantic = _patch_searches(
        monkeypatch,
        structured_records=[_make_record(1, "doc-1"), _make_record(2, "doc-2")],
        semantic_records=[_make_record(2, "doc-2"), _make_record(3, "doc-3")],
    )
    state = _make_state(selected_tools=["search_contracts", "semantic_clause_search"])
    result = await retrieval_node(state)
    assert len(structured.calls) == 1
    assert len(semantic.calls) == 1
    ids = [clause.id for clause in result["retrieved_clauses"]]
    assert ids == [1, 2, 3]
    audit = result["audit_trace"][0]
    assert audit.tools_invoked == ["search_contracts", "semantic_clause_search"]
    assert audit.records_accessed == ["doc-1", "doc-2", "doc-3"]


@pytest.mark.asyncio
async def test_retrieval_node_runs_hybrid_search(monkeypatch):
    hybrid = _SearchStub([_make_record(2, "doc-2"), _make_record(1, "doc-1")])
    monkeypatch.setattr("app.retrieval.node.hybrid_search", hybrid)
    structured, semantic = _patch_searches(monkeypatch)
    state = _make_state(selected_tools=["hybrid_clause_search"])

    result = await retrieval_node(state)

    assert structured.calls == []
    assert semantic.calls == []
    assert len(hybrid.calls) == 1
    assert [clause.id for clause in result["retrieved_clauses"]] == [2, 1]
    assert result["audit_trace"][0].tools_invoked == ["hybrid_clause_search"]


@pytest.mark.asyncio
async def test_retrieval_node_request_carries_governance_scope(monkeypatch):
    structured, _ = _patch_searches(monkeypatch)
    state = _make_state(selected_tools=["search_contracts"])
    await retrieval_node(state)
    request = structured.calls[0]
    assert request.allowed_departments == ["Physics"]
    assert request.max_sensitivity == "internal"
    assert request.query == "when does contract X expire?"


@pytest.mark.asyncio
async def test_retrieval_node_output_uses_typed_retrieved_clause_models(monkeypatch):
    _patch_searches(monkeypatch, structured_records=[_make_record(1, "doc-1")])
    state = _make_state(selected_tools=["search_contracts"])
    result = await retrieval_node(state)
    clause = result["retrieved_clauses"][0]
    assert isinstance(clause, ContractClauseRecord)
    serialized = clause.model_dump(mode="json")
    assert isinstance(serialized["created_at"], str)
    assert serialized["created_at"].startswith("2026-01-15T12:00:00")
    assert "embedding" not in serialized


@pytest.mark.asyncio
async def test_uploaded_document_retrieval_runs_only_after_governance_approval(
    monkeypatch,
):
    upload_calls = []

    async def upload_search(context, query):
        upload_calls.append((context, query))
        return []

    monkeypatch.setattr("app.retrieval.node.hybrid_document_search", upload_search)
    _patch_searches(monkeypatch)
    trace_id = uuid4()
    owner_id = uuid4()
    upload = UploadedDocumentContext(
        document_id=uuid4(),
        owner_user_id=owner_id,
        thread_id=uuid4(),
        trace_id=trace_id,
        sanitized_filename="upload.pdf",
        content_sha256="a" * 64,
    )
    rejected = _make_state(
        selected_tools=["search_contracts"],
        governance=GovernanceMetadata(
            is_compliant=False,
            rejection_reason="Rejected",
        ),
    )
    rejected["uploaded_document"] = upload

    rejected_result = await retrieval_node(rejected)

    assert rejected_result["retrieved_upload_chunks"] == []
    assert upload_calls == []

    approved = _make_state(selected_tools=["search_contracts"])
    approved["trace_id"] = str(trace_id)
    approved["user_context"] = scoped_user.model_copy(
        update={"user_id": str(owner_id)}
    )
    approved["uploaded_document"] = upload
    approved_result = await retrieval_node(approved)

    assert approved_result["retrieved_upload_chunks"] == []
    assert upload_calls == [(upload, approved["user_query"])]


@pytest.mark.asyncio
async def test_uploaded_document_retrieval_rejects_cross_trace_context(monkeypatch):
    upload_search = _SearchStub([])
    monkeypatch.setattr("app.retrieval.node.hybrid_document_search", upload_search)
    _patch_searches(monkeypatch)
    state = _make_state(selected_tools=["search_contracts"])
    state["trace_id"] = str(uuid4())
    state["user_context"] = scoped_user.model_copy(
        update={"user_id": str(uuid4())}
    )
    state["uploaded_document"] = UploadedDocumentContext(
        document_id=uuid4(),
        owner_user_id=UUID(state["user_context"].user_id),
        thread_id=uuid4(),
        trace_id=uuid4(),
        sanitized_filename="upload.pdf",
        content_sha256="a" * 64,
    )

    result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert result["retrieved_upload_chunks"] == []
    assert upload_search.calls == []
    assert "trace binding" in result["audit_trace"][0].policy_decisions[0]


# ── PDF-only questions skip the contract database ───────────────────────────

def _pdf_only_state(owner_id, trace_id):
    state = _make_state(selected_tools=["search_contracts"])
    state["trace_id"] = str(trace_id)
    state["user_context"] = scoped_user.model_copy(update={"user_id": str(owner_id)})
    state["retrieval_constraints"] = state["retrieval_constraints"].model_copy(
        update={"search_institutional_contracts": False}
    )
    return state


@pytest.mark.asyncio
async def test_pdf_only_question_skips_contract_database(monkeypatch):
    upload_calls = []

    async def upload_search(context, query):
        upload_calls.append(query)
        return []

    monkeypatch.setattr("app.retrieval.node.hybrid_document_search", upload_search)
    structured, _ = _patch_searches(
        monkeypatch, structured_records=[_make_record(1, "doc-1")]
    )
    owner_id, trace_id = uuid4(), uuid4()
    state = _pdf_only_state(owner_id, trace_id)
    state["uploaded_document"] = UploadedDocumentContext(
        document_id=uuid4(), owner_user_id=owner_id, thread_id=uuid4(),
        trace_id=trace_id, sanitized_filename="upload.pdf", content_sha256="a" * 64,
    )

    result = await retrieval_node(state)

    assert structured.calls == []
    assert result["retrieved_clauses"] == []
    assert len(upload_calls) == 1
    assert result["audit_trace"][0].tools_invoked == []


@pytest.mark.asyncio
async def test_pdf_only_flag_is_ignored_without_an_attached_document(monkeypatch):
    structured, _ = _patch_searches(
        monkeypatch, structured_records=[_make_record(1, "doc-1")]
    )
    state = _pdf_only_state(uuid4(), uuid4())

    result = await retrieval_node(state)

    assert len(structured.calls) == 1
    assert len(result["retrieved_clauses"]) == 1


@pytest.mark.asyncio
async def test_pinned_follow_up_retries_without_a_vendor_name_that_matched_nothing(
    monkeypatch,
):
    # "Which of these expire before 2010?" named the previous contracts by
    # full legal name; one spelling difference emptied an otherwise pinned
    # search. The retry stays inside the previous answer's documents.
    calls = []
    record = _make_record(record_id=5, document_id="doc-pinned")

    async def structured(request):
        calls.append(request)
        return [] if request.vendors else [record]

    monkeypatch.setattr("app.retrieval.node.structured_search", structured)
    state = _make_state(selected_tools=["search_contracts"])
    state["retrieval_constraints"] = RetrievalConstraints(
        departments=["Physics"],
        vendors=["Hoffmann‑La Roche Ltd"],
        document_ids=["doc-pinned"],
        selected_tools=["search_contracts"],
    )

    result = await retrieval_node(state)

    assert [r.id for r in result["retrieved_clauses"]] == [5]
    assert [c.vendors for c in calls] == [["Hoffmann‑La Roche Ltd"], []]
    assert all(c.document_ids == ["doc-pinned"] for c in calls)
    assert any("retried within those documents" in d for d in result["audit_trace"][0].policy_decisions)


@pytest.mark.asyncio
async def test_unpinned_vendor_search_is_never_relaxed(monkeypatch):
    # Without pinned documents, dropping the name would return unrelated
    # contracts for a company that is simply not in the database.
    structured, _ = _patch_searches(monkeypatch)
    state = _make_state(selected_tools=["search_contracts"])
    state["retrieval_constraints"] = RetrievalConstraints(
        departments=["Physics"],
        vendors=["Nokia"],
        selected_tools=["search_contracts"],
    )

    result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert len(structured.calls) == 1


@pytest.mark.asyncio
async def test_database_outage_is_flagged_as_failure_not_as_no_results(monkeypatch):
    async def outage(_request):
        raise OSError("connection refused")

    monkeypatch.setattr("app.retrieval.node.structured_search", outage)
    state = _make_state(selected_tools=["search_contracts"])

    result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert result["retrieval_failed"] is True


@pytest.mark.asyncio
async def test_successful_search_with_no_matches_is_not_a_failure(monkeypatch):
    _patch_searches(monkeypatch)
    state = _make_state(selected_tools=["search_contracts"])

    result = await retrieval_node(state)

    assert result["retrieved_clauses"] == []
    assert result["retrieval_failed"] is False


@pytest.mark.asyncio
async def test_corpus_wide_category_question_records_the_governed_match_count(monkeypatch, _stub_match_count):
    _patch_searches(monkeypatch, structured_records=[_make_record()])
    state = _make_state(selected_tools=["search_contracts"])

    result = await retrieval_node(state)

    assert result["clause_match_count"].documents == 42
    assert result["clause_match_count"].clause_types == ("termination",)
    assert _stub_match_count[0].allowed_departments == ["Physics"]
    assert any("Counted 42 contract(s)" in d for d in result["audit_trace"][0].policy_decisions)


@pytest.mark.asyncio
async def test_named_contract_question_is_not_counted(monkeypatch, _stub_match_count):
    _patch_searches(monkeypatch, structured_records=[_make_record()])
    state = _make_state(selected_tools=["search_contracts"])
    state["retrieval_constraints"] = state["retrieval_constraints"].model_copy(
        update={"vendors": ["Newegg"]}
    )

    result = await retrieval_node(state)

    assert result["clause_match_count"] is None
    assert _stub_match_count == []


@pytest.mark.asyncio
async def test_failed_count_never_fails_retrieval(monkeypatch):
    async def broken_count(request):
        raise asyncpg.PostgresError("count unavailable")

    monkeypatch.setattr(retrieval_node_module, "count_matching_documents", broken_count)
    _patch_searches(monkeypatch, structured_records=[_make_record()])

    result = await retrieval_node(_make_state(selected_tools=["search_contracts"]))

    assert result["retrieval_failed"] is False
    assert result["clause_match_count"] is None
    assert [record.id for record in result["retrieved_clauses"]] == [1]
