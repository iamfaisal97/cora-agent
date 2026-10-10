from datetime import datetime, timezone

import pytest

from app.retrieval.hybrid import _rrf_scores, hybrid_search
from app.retrieval.models import ContractClauseRecord, GovernedRetrievalRequest


def _make_record(record_id: int) -> ContractClauseRecord:
    return ContractClauseRecord(
        id=record_id,
        document_id=f"doc-{record_id}",
        filename="contract.pdf",
        document_name="Master Agreement",
        clause_type="termination",
        clause_text=f"Clause {record_id}",
        answer_label="Yes",
        source_row=2,
        source_column="Termination-Answer",
        metadata={"dataset": "CUAD"},
        created_at=datetime(2026, 1, 15, tzinfo=timezone.utc),
    )


class _SearchStub:
    def __init__(self, records):
        self.records = records
        self.calls = []
        self.tables = []

    async def __call__(self, request, *, table="contract_clauses", any_term=False):
        self.calls.append(request)
        self.tables.append(table)
        return self.records


def _request(**overrides) -> GovernedRetrievalRequest:
    values = {
        "query": "termination",
        "allowed_departments": ["Physics"],
        "max_sensitivity": "internal",
    }
    values.update(overrides)
    return GovernedRetrievalRequest(**values)


def test_rrf_scores_match_the_explicit_reciprocal_rank_formula():
    lexical = [_make_record(1), _make_record(2), _make_record(3)]
    semantic = [_make_record(2), _make_record(4), _make_record(1)]

    scores = _rrf_scores(lexical, semantic)

    assert scores[1] == pytest.approx(1 / (60 + 1) + 1 / (60 + 3))
    assert scores[2] == pytest.approx(1 / (60 + 2) + 1 / (60 + 1))
    assert scores[3] == pytest.approx(1 / (60 + 3))
    assert scores[4] == pytest.approx(1 / (60 + 2))
    assert scores[2] > scores[1] > scores[4]


@pytest.mark.asyncio
async def test_hybrid_search_fuses_rankings_deduplicates_and_enforces_limit(monkeypatch):
    lexical = _SearchStub([_make_record(1), _make_record(2), _make_record(3)])
    semantic = _SearchStub([_make_record(2), _make_record(4), _make_record(1)])
    monkeypatch.setattr("app.retrieval.hybrid.lexical_search", lexical)
    monkeypatch.setattr("app.retrieval.hybrid.semantic_search", semantic)

    request = _request(limit=3)
    records = await hybrid_search(request)

    assert [record.id for record in records] == [2, 1, 4]
    assert lexical.calls == [request]
    assert semantic.calls == [request]


@pytest.mark.asyncio
async def test_hybrid_search_uses_stable_clause_id_tie_breaking(monkeypatch):
    monkeypatch.setattr(
        "app.retrieval.hybrid.lexical_search", _SearchStub([_make_record(2)])
    )
    monkeypatch.setattr(
        "app.retrieval.hybrid.semantic_search", _SearchStub([_make_record(1)])
    )

    records = await hybrid_search(_request())

    assert [record.id for record in records] == [1, 2]
