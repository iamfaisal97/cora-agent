from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.retrieval.models import (
    ContractClauseEmbeddingRecord,
    ContractClauseRecord,
    GovernedRetrievalRequest,
)
from app.retrieval.tools import (
    PUBLIC_RETRIEVAL_TOOL_BY_NAME,
    PUBLIC_RETRIEVAL_TOOLS,
    _serialize,
    hybrid_clause_search,
    search_contracts,
    semantic_clause_search,
)
from app.retrieval.node import _RETRIEVAL_DISPATCH
from app.retrieval.registry import (
    STRATEGY_TO_TOOLS,
    SUPPORTED_RETRIEVAL_TOOLS,
)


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


def _make_embedding_record():
    return ContractClauseEmbeddingRecord(
        id=1,
        document_id="doc-1",
        filename="contract.pdf",
        document_name="Master Agreement",
        clause_type="termination",
        clause_text="Termination requires 60 days notice.",
        answer_label="Yes",
        source_row=2,
        source_column="Termination-Answer",
        metadata={"dataset": "CUAD"},
        created_at=datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc),
        embedding=[0.1] * 1024,
    )


class _SearchStub:
    def __init__(self, records):
        self.records = records
        self.calls = []

    async def __call__(self, request):
        self.calls.append(request)
        return list(self.records)


def _scope(
    departments: list[str] | None = None,
    sensitivity: str = "internal",
) -> dict:
    return {
        "allowed_departments": departments or ["Physics"],
        "max_sensitivity": sensitivity,
    }


@pytest.mark.asyncio
async def test_search_contracts_builds_request_and_serializes(monkeypatch):
    record = _make_record(1, "doc-1")
    stub = _SearchStub([record])
    monkeypatch.setattr("app.retrieval.tools.structured_search", stub)
    result = await search_contracts.ainvoke(
        {
            "request": {
                "query": "structured contract metadata search",
                "clause_types": ["termination"],
                "document_ids": ["doc-1"],
                "filenames": ["contract.pdf"],
                "metadata_filters": {"dataset": "CUAD"},
                "limit": 5,
            },
            "governed_scope": _scope(),
        }
    )
    request = stub.calls[0]
    assert isinstance(request, GovernedRetrievalRequest)
    assert request.query == "structured contract metadata search"
    assert request.clause_types == ["termination"]
    assert request.document_ids == ["doc-1"]
    assert request.filenames == ["contract.pdf"]
    assert request.metadata_filters == {"dataset": "CUAD"}
    assert request.allowed_departments == ["Physics"]
    assert request.max_sensitivity == "internal"
    assert request.limit == 5
    assert result == [record.model_dump(mode="json", exclude={"embedding"})]


@pytest.mark.asyncio
async def test_search_contracts_defaults(monkeypatch):
    stub = _SearchStub([])
    monkeypatch.setattr("app.retrieval.tools.structured_search", stub)
    result = await search_contracts.ainvoke(
        {"request": {"query": "q"}, "governed_scope": _scope()}
    )
    assert result == []
    request = stub.calls[0]
    assert request.clause_types == []
    assert request.document_ids == []
    assert request.filenames == []
    assert request.metadata_filters == {}
    assert request.limit == 10


@pytest.mark.asyncio
async def test_semantic_clause_search_passes_query_through(monkeypatch):
    record = _make_record(2, "doc-2")
    stub = _SearchStub([record])
    monkeypatch.setattr("app.retrieval.tools.semantic_search", stub)
    result = await semantic_clause_search.ainvoke(
        {
            "request": {
                "query": "what are the confidentiality obligations?",
            },
            "governed_scope": _scope(),
        }
    )
    request = stub.calls[0]
    assert request.query == "what are the confidentiality obligations?"
    assert request.clause_types == []
    assert request.limit == 10
    assert result[0]["document_id"] == "doc-2"


@pytest.mark.asyncio
async def test_hybrid_clause_search_passes_governed_request_through(monkeypatch):
    record = _make_record(3, "doc-3")
    stub = _SearchStub([record])
    monkeypatch.setattr("app.retrieval.tools.hybrid_search", stub)

    result = await hybrid_clause_search.ainvoke(
        {
            "request": {
                "query": "Nokia termination clauses",
                "vendors": ["Nokia"],
            },
            "governed_scope": _scope(),
        }
    )

    assert stub.calls[0].vendors == ["Nokia"]
    assert result[0]["document_id"] == "doc-3"


@pytest.mark.asyncio
async def test_tool_output_is_json_safe_dicts(monkeypatch):
    stub = _SearchStub([_make_record(1, "doc-1")])
    monkeypatch.setattr("app.retrieval.tools.structured_search", stub)
    result = await search_contracts.ainvoke(
        {"request": {"query": "q"}, "governed_scope": _scope()}
    )
    assert isinstance(result, list)
    assert isinstance(result[0], dict)
    assert isinstance(result[0]["created_at"], str)
    assert result[0]["created_at"].startswith("2026-01-15T12:00:00")


def test_serialize_strips_embedding_field():
    record = _make_embedding_record()
    serialized = _serialize([record])
    assert "embedding" not in serialized[0]
    assert serialized[0]["id"] == 1
    assert serialized[0]["document_id"] == "doc-1"


@pytest.mark.asyncio
async def test_tools_are_read_only(monkeypatch):
    structured = _SearchStub([])
    semantic = _SearchStub([])
    hybrid = _SearchStub([])
    monkeypatch.setattr("app.retrieval.tools.structured_search", structured)
    monkeypatch.setattr("app.retrieval.tools.semantic_search", semantic)
    monkeypatch.setattr("app.retrieval.tools.hybrid_search", hybrid)

    request = {"query": "termination clauses"}
    governed_scope = _scope()
    await search_contracts.ainvoke(
        {"request": request, "governed_scope": governed_scope}
    )
    assert len(structured.calls) == 1
    assert semantic.calls == []

    await semantic_clause_search.ainvoke(
        {"request": request, "governed_scope": governed_scope}
    )
    assert len(structured.calls) == 1
    assert len(semantic.calls) == 1

    await hybrid_clause_search.ainvoke(
        {"request": request, "governed_scope": governed_scope}
    )
    assert len(hybrid.calls) == 1


@pytest.mark.asyncio
async def test_tools_reject_calls_without_injected_governance_scope(monkeypatch):
    structured = _SearchStub([])
    semantic = _SearchStub([])
    hybrid = _SearchStub([])
    monkeypatch.setattr("app.retrieval.tools.structured_search", structured)
    monkeypatch.setattr("app.retrieval.tools.semantic_search", semantic)
    monkeypatch.setattr("app.retrieval.tools.hybrid_search", hybrid)

    with pytest.raises(ValidationError):
        await search_contracts.ainvoke({"request": {"query": "q"}})
    with pytest.raises(ValidationError):
        await semantic_clause_search.ainvoke({"request": {"query": "q"}})
    with pytest.raises(ValidationError):
        await hybrid_clause_search.ainvoke({"request": {"query": "q"}})

    assert structured.calls == []
    assert semantic.calls == []
    assert hybrid.calls == []


@pytest.mark.parametrize(
    "retrieval_tool",
    PUBLIC_RETRIEVAL_TOOLS,
)
def test_agent_visible_tool_schema_excludes_governance_scope(retrieval_tool):
    schema = retrieval_tool.tool_call_schema.model_json_schema()
    serialized = str(schema)
    assert "governed_scope" not in serialized
    assert "allowed_departments" not in serialized
    assert "max_sensitivity" not in serialized


@pytest.mark.asyncio
async def test_tool_input_cannot_override_injected_scope(monkeypatch):
    structured = _SearchStub([])
    monkeypatch.setattr("app.retrieval.tools.structured_search", structured)

    with pytest.raises(ValidationError):
        await search_contracts.ainvoke(
            {
                "request": {
                    "query": "q",
                    "allowed_departments": ["*"],
                    "max_sensitivity": "restricted",
                },
                "governed_scope": _scope(),
            }
        )

    assert structured.calls == []


def test_registry_planner_mapping_dispatch_and_wrappers_are_synchronized():
    planned = {
        tool_name
        for tool_names in STRATEGY_TO_TOOLS.values()
        for tool_name in tool_names
    }
    wrapper_names = {retrieval_tool.name for retrieval_tool in PUBLIC_RETRIEVAL_TOOLS}

    assert planned == SUPPORTED_RETRIEVAL_TOOLS
    assert wrapper_names == SUPPORTED_RETRIEVAL_TOOLS
    assert set(PUBLIC_RETRIEVAL_TOOL_BY_NAME) == SUPPORTED_RETRIEVAL_TOOLS
    assert set(_RETRIEVAL_DISPATCH) == SUPPORTED_RETRIEVAL_TOOLS
    with pytest.raises(TypeError):
        PUBLIC_RETRIEVAL_TOOL_BY_NAME["unsafe_tool"] = search_contracts


def test_out_of_layer_capabilities_are_not_public_retrieval_tools():
    assert {
        "get_contract_details",
        "extract_obligations",
        "export_audit_bundle",
    }.isdisjoint(SUPPORTED_RETRIEVAL_TOOLS)

    search_schema = search_contracts.tool_call_schema.model_json_schema()
    assert "document_ids" in str(search_schema)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retrieval_tool", "search_target"),
    [
        (search_contracts, "app.retrieval.tools.structured_search"),
        (semantic_clause_search, "app.retrieval.tools.semantic_search"),
        (hybrid_clause_search, "app.retrieval.tools.hybrid_search"),
    ],
)
async def test_public_retrieval_tools_return_clause_data_without_interpretation(
    monkeypatch,
    retrieval_tool,
    search_target,
):
    record = _make_record()
    stub = _SearchStub([record])
    monkeypatch.setattr(search_target, stub)

    result = await retrieval_tool.ainvoke(
        {"request": {"query": "q"}, "governed_scope": _scope()}
    )

    assert set(result[0]) == set(ContractClauseRecord.model_fields)
    assert {"embedding", "summary", "interpretation", "reasoning"}.isdisjoint(
        result[0]
    )
