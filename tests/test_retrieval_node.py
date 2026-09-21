from datetime import date, datetime, timezone

import pytest
import asyncpg
from openai import OpenAIError
from pydantic import ValidationError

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
from app.retrieval.node import _deduplicate, _request_from_state, retrieval_node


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
