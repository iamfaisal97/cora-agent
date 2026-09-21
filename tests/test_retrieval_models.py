from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from app.retrieval.models import (
    ContractClauseEmbeddingRecord,
    ContractClauseRecord,
    GovernedRetrievalRequest,
    GovernedRetrievalScope,
    RetrievalToolInput,
)


def _record_kwargs(**overrides):
    kwargs = {
        "id": 1,
        "document_id": "doc-1",
        "filename": "contract.pdf",
        "document_name": "Master Agreement",
        "clause_type": "termination",
        "clause_text": "Termination requires 60 days notice.",
        "answer_label": "Yes",
        "source_row": 2,
        "source_column": "Termination-Answer",
        "metadata": {"dataset": "CUAD"},
        "created_at": datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc),
    }
    kwargs.update(overrides)
    return kwargs


def test_retrieval_tool_input_rejects_empty_query():
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="")
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="   ")


def test_retrieval_tool_input_limit_bounds():
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", limit=0)
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", limit=51)
    assert RetrievalToolInput(query="q", limit=1).limit == 1
    assert RetrievalToolInput(query="q", limit=50).limit == 50
    assert RetrievalToolInput(query="q").limit == 10


def test_retrieval_models_enforce_collection_caps():
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", clause_types=[f"c{i}" for i in range(21)])
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", document_ids=[f"d{i}" for i in range(101)])
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", filenames=[f"f{i}" for i in range(101)])
    with pytest.raises(ValidationError):
        GovernedRetrievalScope(
            allowed_departments=[f"Dept{i}" for i in range(51)],
            max_sensitivity="internal",
        )
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", vendors=[f"Vendor{i}" for i in range(21)])
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", metadata_filters={f"k{i}": "v" for i in range(11)})


def test_retrieval_tool_input_forbids_scope_and_other_extra_fields():
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", allowed_departments=["*"])
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", max_sensitivity="restricted")
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", unexpected="nope")


def test_retrieval_models_strip_and_deduplicate_list_values():
    public_input = RetrievalToolInput(
        query="  termination clauses  ",
        clause_types=["termination", "", "termination", "renewal"],
        document_ids=["doc-1", "", "doc-1"],
        filenames=["a.pdf", ""],
        vendors=["Nokia", "", "Nokia", "Acme"],
    )
    governed = GovernedRetrievalRequest(
        **public_input.model_dump(),
        allowed_departments=["Physics", "Physics", ""],
        max_sensitivity="internal",
    )
    assert public_input.query == "termination clauses"
    assert public_input.clause_types == ["termination", "renewal"]
    assert public_input.document_ids == ["doc-1"]
    assert public_input.filenames == ["a.pdf"]
    assert public_input.vendors == ["Nokia", "Acme"]
    assert governed.allowed_departments == ["Physics"]


def test_retrieval_tool_input_rejects_empty_metadata_filter_key_or_value():
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", metadata_filters={"": "value"})
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", metadata_filters={"dataset": ""})


def test_governed_retrieval_request_accepts_valid_full_payload():
    request = GovernedRetrievalRequest(
        query="termination clauses",
        clause_types=["termination"],
        document_ids=["doc-1"],
        filenames=["contract.pdf"],
        metadata_filters={"dataset": "CUAD"},
        allowed_departments=["Physics"],
        vendors=["Nokia"],
        expiring_before="2026-12-31",
        max_sensitivity="internal",
        limit=20,
    )
    assert request.clause_types == ["termination"]
    assert request.max_sensitivity == "internal"
    assert request.vendors == ["Nokia"]
    assert request.expiring_before == date(2026, 12, 31)


def test_governed_retrieval_request_requires_scope():
    with pytest.raises(ValidationError):
        GovernedRetrievalRequest(query="q")


@pytest.mark.parametrize("model", [GovernedRetrievalScope, GovernedRetrievalRequest])
@pytest.mark.parametrize("departments", [[], [""], ["*", "Finance"]])
def test_governed_retrieval_models_reject_empty_or_mixed_scope(
    model, departments
):
    values = {
        "allowed_departments": departments,
        "max_sensitivity": "internal",
    }
    if model is GovernedRetrievalRequest:
        values["query"] = "q"

    with pytest.raises(ValidationError):
        model(**values)


@pytest.mark.parametrize("model", [GovernedRetrievalScope, GovernedRetrievalRequest])
def test_governed_retrieval_models_accept_explicit_unrestricted_scope(model):
    values = {
        "allowed_departments": ["*"],
        "max_sensitivity": "restricted",
    }
    if model is GovernedRetrievalRequest:
        values["query"] = "q"

    assert model(**values).allowed_departments == ["*"]


def test_expiring_before_rejects_non_iso_dates():
    with pytest.raises(ValidationError):
        RetrievalToolInput(query="q", expiring_before="31/12/2026")


def test_clause_record_requires_all_fields_and_forbids_extra():
    missing = _record_kwargs()
    missing.pop("clause_text")
    with pytest.raises(ValidationError):
        ContractClauseRecord(**missing)
    with pytest.raises(ValidationError):
        ContractClauseRecord(**_record_kwargs(unexpected="nope"))
    with pytest.raises(ValidationError):
        ContractClauseRecord(**_record_kwargs(embedding=[0.1] * 1024))


def test_clause_record_distance_defaults_none():
    record = ContractClauseRecord(**_record_kwargs())
    assert record.distance is None


def test_clause_record_json_dump_serializes_datetime():
    record = ContractClauseRecord(**_record_kwargs())
    data = record.model_dump(mode="json")
    assert isinstance(data["created_at"], str)
    assert data["created_at"].startswith("2026-01-15T12:00:00")


def test_embedding_record_requires_exactly_1024_dims():
    valid = ContractClauseEmbeddingRecord(**_record_kwargs(), embedding=[0.1] * 1024)
    assert len(valid.embedding) == 1024
    with pytest.raises(ValidationError):
        ContractClauseEmbeddingRecord(**_record_kwargs(), embedding=[0.1] * 1023)
    with pytest.raises(ValidationError):
        ContractClauseEmbeddingRecord(**_record_kwargs(), embedding=[0.1] * 1025)
