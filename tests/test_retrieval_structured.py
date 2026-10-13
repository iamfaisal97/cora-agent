import re
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone

import pytest

from app.core.config import settings
from app.core.database import DatabasePool
from app.retrieval.models import GovernedRetrievalRequest
from app.retrieval.structured import (
    _record_from_row,
    build_where_clause,
    lexical_search,
    structured_search,
)


def _make_row(row_id=1, document_id="doc-1", **overrides):
    row = {
        "id": row_id,
        "document_id": document_id,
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
    row.update(overrides)
    return row


class _FakeConnection:
    def __init__(self, rows):
        self._rows = rows
        self.queries = []

    async def fetch(self, query, *params):
        self.queries.append((query, params))
        return self._rows


class _FakePool:
    def __init__(self, rows):
        self._connection = _FakeConnection(rows)

    @asynccontextmanager
    async def connection(self):
        yield self._connection


def _assert_read_only(query):
    assert "SELECT" in query.upper()
    assert not re.search(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE)\b", query.upper()
    )


def _request(**overrides) -> GovernedRetrievalRequest:
    values = {
        "query": "q",
        "allowed_departments": ["*"],
        "max_sensitivity": "restricted",
    }
    values.update(overrides)
    return GovernedRetrievalRequest(**values)


def test_where_clause_always_enforces_sensitivity():
    where_clause, parameters = build_where_clause(_request())
    assert "CASE metadata ->> 'sensitivity'" in where_clause
    assert where_clause.endswith("BETWEEN 0 AND $1")
    assert parameters == [3]


def test_where_clause_clause_types_any_predicate():
    request = _request(clause_types=["termination", "renewal"])
    where_clause, parameters = build_where_clause(request)
    assert "clause_type = ANY($1::text[])" in where_clause
    assert where_clause.endswith("BETWEEN 0 AND $2")
    assert parameters == [["termination", "renewal"], 3]


def test_where_clause_document_ids_and_filenames_predicates():
    request = _request(
        document_ids=["doc-1", "doc-2"],
        filenames=["contract.pdf"],
    )
    where_clause, parameters = build_where_clause(request)
    assert "document_id = ANY($1::text[])" in where_clause
    assert "filename = ANY($2::text[])" in where_clause
    assert where_clause.endswith("BETWEEN 0 AND $3")
    assert parameters == [["doc-1", "doc-2"], ["contract.pdf"], 3]


def test_where_clause_metadata_filters_jsonb_containment():
    request = _request(metadata_filters={"dataset": "CUAD"})
    where_clause, parameters = build_where_clause(request)
    assert "metadata @> $1::jsonb" in where_clause
    assert parameters == [{"dataset": "CUAD"}, 3]


def test_where_clause_vendors_uses_parameterized_parties_ilike():
    request = _request(vendors=["Nokia", "Acme"])
    where_clause, parameters = build_where_clause(request)
    assert "ILIKE '%' || requested_vendor.vendor || '%'" in where_clause
    assert "ESCAPE E'\\\\'" in where_clause
    assert "unnest($1::text[])" in where_clause
    assert parameters == [["Nokia", "Acme"], 3]


def test_where_clause_escapes_vendor_like_metacharacters():
    _, parameters = build_where_clause(_request(vendors=[r"ACME%_\Holdings"]))
    assert parameters[0] == [r"ACME\%\_\\Holdings"]


def test_where_clause_applies_validated_expiration_date():
    where_clause, parameters = build_where_clause(
        _request(expiring_before="2026-12-31")
    )
    assert "NULLIF(metadata ->> 'expiration_date', '')::date <= $1::date" in where_clause
    assert parameters == [date(2026, 12, 31), 3]


def test_where_clause_star_departments_skip_predicate():
    star_only = _request(allowed_departments=["*"])
    where_clause, parameters = build_where_clause(star_only)
    assert "department" not in where_clause
    assert parameters == [3]



@pytest.mark.parametrize("departments", [[], ["*", "Finance"]])
def test_where_clause_defensively_rejects_invalid_governed_scope(departments):
    request = GovernedRetrievalRequest.model_construct(
        query="q",
        allowed_departments=departments,
        max_sensitivity="restricted",
        clause_types=[],
        document_ids=[],
        filenames=[],
        metadata_filters={},
        vendors=None,
        expiring_before=None,
        limit=10,
    )

    with pytest.raises(RuntimeError):
        build_where_clause(request)


def test_where_clause_departments_without_star_add_predicate():
    request = _request(allowed_departments=["Physics", "Research"])
    where_clause, parameters = build_where_clause(request)
    assert "metadata ->> 'department' = ANY($1::text[])" in where_clause
    assert parameters == [["Physics", "Research"], 3]


def test_where_clause_max_sensitivity_uses_rank():
    request = _request(max_sensitivity="confidential")
    where_clause, parameters = build_where_clause(request)
    assert "CASE metadata ->> 'sensitivity'" in where_clause
    assert "ELSE -1" in where_clause
    assert where_clause.endswith("BETWEEN 0 AND $1")
    assert parameters == [2]

    public = _request(max_sensitivity="public")
    _, parameters = build_where_clause(public)
    assert parameters == [0]


def test_where_clause_combined_filters_increment_param_indexes():
    request = _request(
        clause_types=["termination"],
        document_ids=["doc-1"],
        allowed_departments=["Physics"],
        max_sensitivity="internal",
    )
    where_clause, parameters = build_where_clause(request)
    assert "clause_type = ANY($1::text[])" in where_clause
    assert "document_id = ANY($2::text[])" in where_clause
    assert "metadata ->> 'department' = ANY($3::text[])" in where_clause
    assert "BETWEEN 0 AND $4" in where_clause
    assert parameters == [["termination"], ["doc-1"], ["Physics"], 1]


def test_where_clause_start_index_offsets_numbering():
    request = _request(clause_types=["termination"])
    where_clause, parameters = build_where_clause(request, start_index=2)
    assert "clause_type = ANY($2::text[])" in where_clause
    assert where_clause.endswith("BETWEEN 0 AND $3")
    assert parameters == [["termination"], 3]


def test_record_from_row_without_distance():
    record = _record_from_row(_make_row())
    assert isinstance(record.id, int)
    assert record.document_id == "doc-1"
    assert record.clause_type == "termination"
    assert record.distance is None


def test_record_from_row_with_distance():
    explicit = _record_from_row(_make_row(), distance=0.25)
    assert explicit.distance == 0.25

    row_with_distance = _make_row(distance=0.5)
    from_row = _record_from_row(row_with_distance)
    assert from_row.distance == 0.5


@pytest.mark.asyncio
async def test_structured_search_maps_rows_and_binds_limit(monkeypatch):
    fake_pool = _FakePool([_make_row(), _make_row(row_id=2, document_id="doc-2")])
    monkeypatch.setattr("app.retrieval.structured.database_pool", fake_pool)
    request = _request(
        query="structured search", clause_types=["termination"], limit=7
    )
    records = await structured_search(request)
    assert [record.id for record in records] == [1, 2]
    assert records[0].distance is None
    query, params = fake_pool._connection.queries[0]
    assert (
        "ORDER BY document_id, CASE clause_type WHEN 'Parties' THEN 0 "
        "WHEN 'Document Name' THEN 1 ELSE 2 END, clause_type, id"
    ) in query
    assert params == (["termination"], 3, 7)


@pytest.mark.asyncio
async def test_structured_search_sql_is_read_only_select(monkeypatch):
    fake_pool = _FakePool([])
    monkeypatch.setattr("app.retrieval.structured.database_pool", fake_pool)
    request = _request(clause_types=["termination"])
    await structured_search(request)
    query, _ = fake_pool._connection.queries[0]
    _assert_read_only(query)


@pytest.mark.asyncio
async def test_lexical_search_applies_governed_filters_and_ranks_with_tsvector(monkeypatch):
    fake_pool = _FakePool([_make_row()])
    monkeypatch.setattr("app.retrieval.structured.database_pool", fake_pool)
    request = _request(
        query="termination notice",
        vendors=["Nokia"],
        allowed_departments=["Physics"],
        max_sensitivity="internal",
        limit=7,
    )

    records = await lexical_search(request)

    assert [record.id for record in records] == [1]
    query, params = fake_pool._connection.queries[0]
    assert "search_vector @@ websearch_to_tsquery('english', $1)" in query
    assert "ts_rank(search_vector, websearch_to_tsquery('english', $1)) DESC" in query
    assert "metadata ->> 'department' = ANY($3::text[])" in query
    assert params == ("termination notice", ["Nokia"], ["Physics"], 1, 7)
    _assert_read_only(query)


@pytest.mark.asyncio
async def test_db_pool_refuses_non_readonly_mode(monkeypatch):
    monkeypatch.setattr(settings, "DATABASE_READONLY", False)
    pool = DatabasePool()
    with pytest.raises(RuntimeError, match="DATABASE_READONLY=true"):
        await pool.connect()


@pytest.mark.asyncio
async def test_corpus_wide_category_search_returns_one_clause_per_contract(monkeypatch):
    fake_pool = _FakePool([_make_row()])
    monkeypatch.setattr("app.retrieval.structured.database_pool", fake_pool)

    await structured_search(_request(clause_types=["Non-Compete"], limit=10))
    await structured_search(_request(clause_types=["Non-Compete"], vendors=["Newegg"], limit=10))

    corpus_query, _ = fake_pool._connection.queries[0]
    named_query, _ = fake_pool._connection.queries[1]
    assert "SELECT DISTINCT ON (document_id)" in corpus_query
    assert "DISTINCT ON" not in named_query  # a named contract keeps all its clauses


@pytest.mark.asyncio
async def test_match_count_uses_the_same_governed_filters(monkeypatch):
    from app.retrieval.structured import count_matching_documents

    class _CountConnection:
        def __init__(self):
            self.queries = []

        async def fetchval(self, query, *params):
            self.queries.append((query, params))
            return 119

    connection = _CountConnection()

    class _Pool:
        @asynccontextmanager
        async def connection(self):
            yield connection

    monkeypatch.setattr("app.retrieval.structured.database_pool", _Pool())
    request = _request(clause_types=["Non-Compete"], allowed_departments=["Physics"], max_sensitivity="internal")

    assert await count_matching_documents(request) == 119
    query, params = connection.queries[0]
    _assert_read_only(query)
    where_clause, where_params = build_where_clause(request)
    assert "count(DISTINCT document_id)" in query
    assert where_clause in query
    assert list(params) == where_params  # department and sensitivity scope included
