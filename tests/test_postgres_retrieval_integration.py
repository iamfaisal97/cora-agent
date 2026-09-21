"""Opt-in verification of the live read-only PostgreSQL retrieval store."""

from __future__ import annotations

import os

import pytest

from app.core.database import database_pool
from app.retrieval.models import GovernedRetrievalRequest
from app.retrieval.structured import lexical_search, structured_search


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_POSTGRES_INTEGRATION") != "1",
        reason="set RUN_POSTGRES_INTEGRATION=1 to test the live retrieval database",
    ),
]

_REQUIRED_COLUMNS = {
    "id",
    "document_id",
    "filename",
    "document_name",
    "clause_type",
    "clause_text",
    "answer_label",
    "source_row",
    "source_column",
    "metadata",
    "created_at",
    "embedding",
    "search_vector",
}
_SENSITIVITY_RANK = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "restricted": 3,
}


def _assert_governed_records(records, *, department, max_sensitivity):
    assert records, "expected at least one governed live-database result"
    for record in records:
        assert record.metadata.get("department") == department
        sensitivity = record.metadata.get("sensitivity")
        assert sensitivity in _SENSITIVITY_RANK
        assert _SENSITIVITY_RANK[sensitivity] <= _SENSITIVITY_RANK[max_sensitivity]


@pytest.mark.asyncio
async def test_live_database_schema_privileges_and_governed_sql_fts():
    try:
        async with database_pool.connection() as connection:
            default_read_only = await connection.fetchval(
                "SELECT current_setting('default_transaction_read_only')"
            )
            transaction_read_only = await connection.fetchval(
                "SELECT current_setting('transaction_read_only')"
            )
            assert default_read_only == "on", "session default is not read-only"
            assert transaction_read_only == "on", "transaction is not read-only"

            mutation_privileges = await connection.fetchval(
                """
                SELECT COALESCE(array_agg(privilege ORDER BY privilege), ARRAY[]::text[])
                FROM unnest(
                    ARRAY['DELETE', 'INSERT', 'REFERENCES', 'TRIGGER', 'TRUNCATE', 'UPDATE']
                ) AS requested(privilege)
                WHERE has_table_privilege(current_user, 'contract_clauses', privilege)
                """
            )
            assert mutation_privileges == [], (
                "runtime role has forbidden mutation privileges: "
                f"{mutation_privileges}"
            )

            extension_exists = await connection.fetchval(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
            )
            assert extension_exists is True, "pgvector extension is missing"

            columns = {
                row["column_name"]
                for row in await connection.fetch(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'contract_clauses'
                    """
                )
            }
            missing_columns = sorted(_REQUIRED_COLUMNS - columns)
            assert not missing_columns, f"required columns are missing: {missing_columns}"

            embedding_type = await connection.fetchval(
                """
                SELECT format_type(attribute.atttypid, attribute.atttypmod)
                FROM pg_attribute AS attribute
                WHERE attribute.attrelid = 'contract_clauses'::regclass
                  AND attribute.attname = 'embedding'
                  AND NOT attribute.attisdropped
                """
            )
            assert embedding_type == "vector(1024)", (
                "embedding must be vector(1024), received " f"{embedding_type!r}"
            )

            gin_index_exists = await connection.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM pg_indexes
                    WHERE schemaname = current_schema()
                      AND tablename = 'contract_clauses'
                      AND indexdef ILIKE '%USING gin%'
                      AND indexdef ILIKE '%search_vector%'
                )
                """
            )
            assert gin_index_exists is True, "search_vector GIN index is missing"

            search_trigger_exists = await connection.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM pg_trigger AS trigger
                    WHERE trigger.tgrelid = 'contract_clauses'::regclass
                      AND NOT trigger.tgisinternal
                      AND trigger.tgenabled <> 'D'
                      AND pg_get_triggerdef(trigger.oid) ILIKE '%search_vector%'
                )
                """
            )
            assert search_trigger_exists is True, (
                "enabled search_vector update trigger is missing"
            )

            sample = await connection.fetchrow(
                """
                SELECT clause.document_id,
                       clause.clause_type,
                       clause.metadata ->> 'department' AS department,
                       clause.metadata ->> 'sensitivity' AS sensitivity,
                       lexeme
                FROM contract_clauses AS clause
                CROSS JOIN LATERAL unnest(
                    tsvector_to_array(clause.search_vector)
                ) AS words(lexeme)
                WHERE clause.embedding IS NOT NULL
                  AND clause.search_vector IS NOT NULL
                  AND clause.metadata ->> 'department' <> ''
                  AND clause.metadata ->> 'sensitivity'
                      IN ('public', 'internal', 'confidential', 'restricted')
                ORDER BY clause.id, length(lexeme) DESC
                LIMIT 1
                """
            )
            assert sample is not None, (
                "no row has embedding, search_vector, department, and sensitivity metadata"
            )

        request = GovernedRetrievalRequest(
            query=sample["lexeme"],
            document_ids=[sample["document_id"]],
            clause_types=[sample["clause_type"]],
            allowed_departments=[sample["department"]],
            max_sensitivity=sample["sensitivity"],
            limit=10,
        )
        structured_records = await structured_search(request)
        lexical_records = await lexical_search(request)

        _assert_governed_records(
            structured_records,
            department=sample["department"],
            max_sensitivity=sample["sensitivity"],
        )
        _assert_governed_records(
            lexical_records,
            department=sample["department"],
            max_sensitivity=sample["sensitivity"],
        )
    finally:
        await database_pool.close()
