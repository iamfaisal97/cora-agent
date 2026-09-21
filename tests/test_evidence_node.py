import asyncio
from datetime import datetime, timezone

import pytest

from app.graph.nodes.evidence import evidence_node
from app.retrieval.models import ContractClauseRecord


def _make_clause(
    *, clause_id: int = 1, clause_text: str = "Termination requires notice."
) -> ContractClauseRecord:
    return ContractClauseRecord(
        id=clause_id,
        document_id="doc-1",
        filename="contract.pdf",
        document_name="Master Agreement",
        clause_type="termination",
        clause_text=clause_text,
        answer_label="Yes",
        source_row=2,
        source_column="Termination-Answer",
        metadata={"dataset": "CUAD"},
        created_at=datetime(2026, 1, 15, tzinfo=timezone.utc),
    )


@pytest.mark.asyncio
async def test_evidence_node_assembles_the_writer_facing_package():
    result = await evidence_node({"retrieved_clauses": [_make_clause()]})

    package = result["evidence_packages"][0]
    assert package.citations[0].citation_id == "[doc_doc-1_clause_1]"
    assert "Termination requires notice." in package.formatted_context
    assert result["audit_trace"][0].node_name == "evidence"


@pytest.mark.asyncio
async def test_evidence_node_fails_closed_for_conflicting_clause_ids(caplog):
    with caplog.at_level("ERROR"):
        result = await evidence_node(
            {
                "retrieved_clauses": [
                    _make_clause(clause_text="First text."),
                    _make_clause(clause_text="Conflicting text."),
                ]
            }
        )

    assert result["evidence_packages"] == []
    audit = result["audit_trace"][0]
    assert audit.action == "Evidence assembly failed"
    assert audit.policy_decisions[0].startswith("ValueError:")
    assert "Evidence assembly failed" in caplog.text


@pytest.mark.asyncio
async def test_evidence_node_rejects_corrupt_clauses_and_clears_stale_packages():
    result = await evidence_node(
        {
            "retrieved_clauses": [{"id": 1, "clause_text": "incomplete"}],
            "evidence_packages": ["stale-package"],
        }
    )

    assert result["evidence_packages"] == []
    assert result["audit_trace"][0].action == "Evidence assembly failed"


@pytest.mark.asyncio
async def test_evidence_node_audits_unexpected_exception_and_clears_stale_packages(
    monkeypatch,
):
    def fail(self, records):
        raise TypeError("unexpected assembly failure")

    monkeypatch.setattr("app.graph.nodes.evidence.EvidenceAssembler.assemble", fail)
    result = await evidence_node(
        {
            "retrieved_clauses": [_make_clause()],
            "evidence_packages": ["stale-package"],
        }
    )

    assert result["evidence_packages"] == []
    assert "TypeError" in result["audit_trace"][0].policy_decisions[0]


@pytest.mark.asyncio
async def test_evidence_node_does_not_swallow_cancellation(monkeypatch):
    def cancel(self, records):
        raise asyncio.CancelledError

    monkeypatch.setattr("app.graph.nodes.evidence.EvidenceAssembler.assemble", cancel)

    with pytest.raises(asyncio.CancelledError):
        await evidence_node({"retrieved_clauses": [_make_clause()]})
