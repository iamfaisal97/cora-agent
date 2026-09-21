from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.evidence.assembler import Citation, EvidenceAssembler, EvidencePackage
from app.graph.state import EvidencePackage as StateEvidencePackage
from app.retrieval.models import ContractClauseRecord


def _make_record(
    *,
    record_id: int = 1,
    document_id: str = "document-abc",
    document_name: str | None = "Master Services Agreement",
    clause_type: str = "Termination",
    clause_text: str = "Termination requires 60 days notice.",
) -> ContractClauseRecord:
    return ContractClauseRecord(
        id=record_id,
        document_id=document_id,
        filename="contract.pdf",
        document_name=document_name,
        clause_type=clause_type,
        clause_text=clause_text,
        answer_label="Yes",
        source_row=2,
        source_column="Termination-Answer",
        metadata={"dataset": "CUAD", "internal_only": "do not expose"},
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        distance=0.12,
    )


def test_assemble_creates_deterministic_citation_and_context():
    package = EvidenceAssembler().assemble([_make_record()])

    assert len(package.citations) == 1
    assert package.citations[0].citation_id == "[doc_document-abc_clause_1]"
    assert package.formatted_context == (
        "[doc_document-abc_clause_1]\n"
        "Clause Type: Termination\n"
        "Document: Master Services Agreement\n"
        "Clause Text:\n"
        "Termination requires 60 days notice."
    )


def test_assemble_deduplicates_identical_clause_records():
    record = _make_record()

    package = EvidenceAssembler().assemble([record, record])

    assert len(package.citations) == 1


def test_assemble_preserves_first_retrieval_order():
    package = EvidenceAssembler().assemble(
        [
            _make_record(record_id=2, document_id="second"),
            _make_record(record_id=1, document_id="first"),
        ]
    )

    assert [citation.clause_id for citation in package.citations] == [2, 1]


def test_assemble_rejects_conflicting_records_with_same_id():
    with pytest.raises(ValueError, match="Conflicting retrieval records"):
        EvidenceAssembler().assemble(
            [
                _make_record(record_id=1, clause_text="First text."),
                _make_record(record_id=1, clause_text="Different text."),
            ]
        )


def test_assemble_uses_unknown_document_when_name_is_missing():
    package = EvidenceAssembler().assemble([_make_record(document_name=None)])

    assert "Document: Unknown document" in package.formatted_context


def test_assemble_returns_empty_package_for_no_retrieval_results():
    package = EvidenceAssembler().assemble([])

    assert package.citations == ()
    assert package.formatted_context == ""


def test_context_excludes_raw_database_fields():
    package = EvidenceAssembler().assemble([_make_record()])

    assert "dataset" not in package.formatted_context
    assert "internal_only" not in package.formatted_context
    assert "created_at" not in package.formatted_context
    assert "embedding" not in package.formatted_context
    assert "distance" not in package.formatted_context


def test_models_are_frozen_and_forbid_extra_fields():
    citation = EvidenceAssembler().assemble([_make_record()]).citations[0]

    with pytest.raises(ValidationError):
        citation.citation_id = "[changed]"
    with pytest.raises(ValidationError):
        Citation(
            citation_id="[doc_document-abc_clause_1]",
            clause_id=1,
            document_id="document-abc",
            clause_type="Termination",
            clause_text="Text",
            unexpected="value",
        )


def test_citation_collection_is_deeply_immutable():
    package = EvidenceAssembler().assemble([_make_record()])

    with pytest.raises(AttributeError):
        package.citations.append(package.citations[0])
    with pytest.raises(ValidationError):
        package.citations = ()


def test_state_uses_the_canonical_evidence_package_model():
    assert StateEvidencePackage is EvidencePackage
