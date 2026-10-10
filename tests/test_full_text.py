"""Full-contract passages: loading helpers, governed search, and when it runs."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import asyncpg
import pytest

from app.core.config import settings
from app.graph.nodes.planner import QueryAnalysis, planner_node
from app.graph.state import AccessScope, GovernanceMetadata, RetrievalConstraints, UserContext
from app.retrieval import passages as passages_module
from app.retrieval.models import ContractClauseRecord, GovernedRetrievalRequest
from app.retrieval.node import retrieval_node
from app.retrieval.structured import _table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ingest_full_text  # noqa: E402


# ── Loading helpers ────────────────────────────────────────────────────────────

def test_csv_and_text_names_match_despite_punctuation_and_accents():
    key = ingest_full_text._match_key
    assert key("MOELIS&CO_03_24_2014-EX-10.19-STRATEGIC ALLIANCE AGREEMENT.PDF") == key(
        "MOELIS_CO_03_24_2014-EX-10.19-STRATEGIC ALLIANCE AGREEMENT.txt"
    )
    assert key("ELECTRAMECCANICA VEHICLES CORP. - Manufacturing Agreement .PDF") == key(
        "ELECTRAMECCANICA VEHICLES CORP. - Manufacturing Agreement.txt"
    )
    # Composed vs decomposed É (the LECLANCHÉ contract).
    assert key("LECLANCHÉ S.A. - AGREEMENT.PDF") == key("LECLANCHÉ S.A. - AGREEMENT.txt")


def test_text_files_map_one_to_one_onto_csv_contract_ids(tmp_path):
    (tmp_path / "Alpha_Co - SUPPLY AGREEMENT.txt").write_text("x", encoding="utf-8")
    csv_path = tmp_path / "master.csv"
    csv_path.write_text("Filename\nAlpha&Co - SUPPLY AGREEMENT.PDF\n", encoding="utf-8")

    mapping = ingest_full_text.map_text_files(csv_path, tmp_path)

    (document_id, (filename, path)), = mapping.items()
    assert document_id == ingest_full_text.ingest._document_id(filename)
    assert path.name == "Alpha_Co - SUPPLY AGREEMENT.txt"

    csv_path.write_text("Filename\nMissing Contract.PDF\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="exactly one full text"):
        ingest_full_text.map_text_files(csv_path, tmp_path)


def test_contract_ids_use_the_same_whitespace_cleaning_as_the_clause_ingest(tmp_path):
    # The ADMA contract's CSV name has a double and a trailing space; the
    # clause rows hash the collapsed name, so the passages must too.
    raw = "ADMA BioManufacturing, LLC -  Amendment #3 to Manufacturing Agreement .PDF"
    (tmp_path / "ADMA BioManufacturing, LLC -  Amendment #3 to Manufacturing Agreement.txt").write_text("x")
    csv_path = tmp_path / "master.csv"
    csv_path.write_text(f'Filename\n"{raw}"\n', encoding="utf-8")

    (document_id, (filename, _path)), = ingest_full_text.map_text_files(csv_path, tmp_path).items()

    assert filename == "ADMA BioManufacturing, LLC - Amendment #3 to Manufacturing Agreement .PDF"
    assert document_id == ingest_full_text.ingest._document_id(filename)


def test_passages_are_bounded_overlapping_and_cover_the_whole_text():
    paragraph = " ".join(f"Sentence {i} sets out an obligation of the parties." for i in range(12))
    text = "\n\n".join([paragraph] * 8) + "\n\nPAYMENT. Invoices are payable within 30 days."

    passages = ingest_full_text.split_passages(text, size=600, overlap=100)

    assert len(passages) > 3
    assert all(len(p.text) <= 600 + 100 for p in passages)
    assert [p.ordinal for p in passages] == list(range(len(passages)))
    # Consecutive passages overlap, so a sentence at a boundary is found whole.
    assert all(b.char_start < a.char_end for a, b in zip(passages, passages[1:]))
    assert passages[0].char_start == 0
    assert passages[-1].char_end == len(text)
    assert "Invoices are payable within 30 days." in passages[-1].text


def test_an_unbroken_run_of_text_is_still_split():
    passages = ingest_full_text.split_passages("word " * 1_000, size=500, overlap=50)
    assert len(passages) > 5
    assert max(len(p.text) for p in passages) <= 550


# ── Governed passage search ────────────────────────────────────────────────────

def _request(**overrides) -> GovernedRetrievalRequest:
    values = {
        "query": "What are the payment terms in the Oxbow agreement?",
        "clause_types": ["Governing Law"],
        "vendors": ["Oxbow"],
        "document_ids": ["doc-1"],
        "allowed_departments": ["*"],
        "max_sensitivity": "restricted",
        "limit": 10,
    }
    values.update(overrides)
    return GovernedRetrievalRequest(**values)


@pytest.mark.asyncio
async def test_passage_search_keeps_every_filter_except_the_clause_category(monkeypatch):
    calls = []

    async def fake_hybrid(request, *, table, any_term):
        calls.append((request, table, any_term))
        return []

    monkeypatch.setattr(passages_module, "hybrid_search", fake_hybrid)

    await passages_module.full_text_search(_request())

    (request, table, any_term), = calls
    assert table == "contract_passages"
    assert any_term is True
    # The company filter already restricts the search; its name must not
    # pull the ranking towards the passages that merely name the parties.
    assert request.query == "What are the payment terms in the ?"
    assert request.clause_types == []
    assert request.vendors == ["Oxbow"]
    assert request.document_ids == ["doc-1"]
    assert request.allowed_departments == ["*"]
    assert request.limit == settings.FULL_TEXT_PASSAGE_LIMIT


@pytest.mark.asyncio
async def test_topic_phrases_containing_boilerplate_words_survive():
    request = _request(query="Does the Tribune agreement contain an entire-agreement clause?", vendors=["Tribune"])
    assert passages_module._topic_query(request) == "the an entire-agreement ?"


@pytest.mark.asyncio
async def test_missing_passage_table_degrades_to_clauses_only(monkeypatch):
    async def missing(request, *, table, any_term):
        raise asyncpg.UndefinedTableError("relation does not exist")

    monkeypatch.setattr(passages_module, "hybrid_search", missing)

    assert await passages_module.full_text_search(_request()) == []


def test_only_the_two_contract_tables_can_be_searched():
    assert _table("contract_passages") == "contract_passages"
    with pytest.raises(ValueError):
        _table("cora_app.users")


# ── Planner: when full text is searched ────────────────────────────────────────

_user = UserContext(user_id="u1", roles=["legal"], department="Legal")


@pytest.mark.parametrize(
    ("question", "clause_types", "expected"),
    [
        ("What are the payment terms?", [], True),  # no CUAD category
        ("Tell me about the Oxbow agreement.", ["Parties"], True),  # general summary
        ("What is the governing law of the contract?", ["Governing Law"], False),
        ("Which contracts contain Liquidated Damages clauses?", ["Liquidated Damages"], False),
        # "termination" maps onto three CUAD categories but names none of them;
        # breach-and-cure terms live only in the full text.
        (
            "Which contracts allow termination for material breach with a cure period?",
            ["Termination For Convenience"],
            True,
        ),
    ],
)
@pytest.mark.asyncio
async def test_planner_searches_full_text_unless_a_labelled_category_is_named(
    monkeypatch, question, clause_types, expected
):
    async def analysis(_query):
        return QueryAnalysis(intent="lookup", retrieval_strategy="rag", clause_types=clause_types)

    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)
    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", analysis)

    result = await planner_node({"user_query": question, "user_context": _user, "audit_trace": []})

    assert result["retrieval_constraints"].search_full_text is expected


# ── Retrieval node: labelled clauses first, passages beside or instead ─────────

def _record(record_id: int, clause_type: str) -> ContractClauseRecord:
    return ContractClauseRecord(
        id=record_id,
        document_id="doc-1",
        filename="a.pdf",
        document_name="Supply Agreement",
        clause_type=clause_type,
        clause_text="text",
        answer_label=None,
        source_row=1,
        source_column="c",
        metadata={},
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def _state(*, search_full_text: bool, upload=None) -> dict:
    user = UserContext(
        user_id="u1",
        roles=["legal"],
        department="Legal",
        is_authorized=True,
        access_scope=AccessScope(allowed_departments=["*"], max_sensitivity="restricted"),
    )
    return {
        "trace_id": "00000000-0000-0000-0000-000000000001",
        "user_query": "q",
        "user_context": user,
        "governance_metadata": GovernanceMetadata(is_compliant=True),
        "uploaded_document": upload,
        "retrieval_constraints": RetrievalConstraints(
            departments=["*"],
            selected_tools=["search_contracts"],
            search_full_text=search_full_text,
            search_institutional_contracts=True,
        ),
    }


def _patch(monkeypatch, clauses, passages):
    passage_calls = []

    async def structured(_request):
        return clauses

    async def full_text(request):
        passage_calls.append(request)
        return passages

    monkeypatch.setattr("app.retrieval.node.structured_search", structured)
    monkeypatch.setattr("app.retrieval.node.full_text_search", full_text)
    return passage_calls


@pytest.mark.asyncio
async def test_unlabelled_topic_interleaves_clauses_and_passages(monkeypatch):
    calls = _patch(
        monkeypatch,
        [_record(7, "Parties"), _record(8, "Cap On Liability"), _record(9, "Insurance")],
        [_record(1_000_001, "Full Contract Text"), _record(1_000_002, "Full Contract Text")],
    )

    result = await retrieval_node(_state(search_full_text=True))

    # On-topic passages are not buried behind loosely related clauses.
    assert [r.id for r in result["retrieved_clauses"]] == [7, 1_000_001, 8, 1_000_002, 9]
    assert len(calls) == 1
    audit = result["audit_trace"][0]
    assert audit.tools_invoked == ["search_contracts", "full_text_search"]
    assert any("not about a labelled clause category" in d for d in audit.policy_decisions)


@pytest.mark.asyncio
async def test_labelled_category_with_matches_uses_clauses_only(monkeypatch):
    calls = _patch(monkeypatch, [_record(7, "Governing Law")], [_record(1_000_001, "Full Contract Text")])

    result = await retrieval_node(_state(search_full_text=False))

    assert [r.id for r in result["retrieved_clauses"]] == [7]
    assert calls == []


@pytest.mark.asyncio
async def test_labelled_category_without_matches_falls_back_to_full_text(monkeypatch):
    # e.g. "Does it include a Minimum Commitment clause?" when CUAD labelled none.
    calls = _patch(monkeypatch, [], [_record(1_000_002, "Full Contract Text")])

    result = await retrieval_node(_state(search_full_text=False))

    assert [r.id for r in result["retrieved_clauses"]] == [1_000_002]
    assert len(calls) == 1
    assert any("no labelled clause matched" in d for d in result["audit_trace"][0].policy_decisions)
