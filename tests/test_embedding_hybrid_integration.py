"""Opt-in semantic and hybrid retrieval check using the embedding gateway."""

from __future__ import annotations

import os

import pytest

from app.core.config import settings
from app.core.database import database_pool
from app.retrieval.hybrid import hybrid_search
from app.retrieval.models import GovernedRetrievalRequest
from app.retrieval.semantic import embed_query, semantic_search


pytestmark = [
    pytest.mark.gateway_integration,
    pytest.mark.skipif(
        os.getenv("RUN_EMBEDDING_HYBRID_INTEGRATION") != "1",
        reason=(
            "set RUN_EMBEDDING_HYBRID_INTEGRATION=1 to test live semantic/hybrid "
            "retrieval"
        ),
    ),
]

_SENSITIVITY_RANK = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "restricted": 3,
}


def _assert_governed(records, department, max_sensitivity):
    assert records, "expected the live semantic/hybrid search to return rows"
    for record in records:
        assert record.metadata.get("department") == department
        sensitivity = record.metadata.get("sensitivity")
        assert sensitivity in _SENSITIVITY_RANK
        assert _SENSITIVITY_RANK[sensitivity] <= _SENSITIVITY_RANK[max_sensitivity]


@pytest.mark.asyncio
async def test_live_embedding_gateway_semantic_and_hybrid_retrieval():
    assert settings.EMBEDDING_API_KEY, "EMBEDDING_API_KEY is required"
    assert settings.EMBEDDING_BASE_URL, "EMBEDDING_BASE_URL is required"
    try:
        async with database_pool.connection() as connection:
            sample = await connection.fetchrow(
                """
                SELECT clause.document_id,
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
            assert sample is not None, "no governed row is available for live retrieval"

        vector = await embed_query(sample["lexeme"])
        assert len(vector) == 1024

        request = GovernedRetrievalRequest(
            query=sample["lexeme"],
            document_ids=[sample["document_id"]],
            allowed_departments=[sample["department"]],
            max_sensitivity=sample["sensitivity"],
            limit=10,
        )
        semantic_records = await semantic_search(request)
        hybrid_records = await hybrid_search(request)

        _assert_governed(
            semantic_records,
            sample["department"],
            sample["sensitivity"],
        )
        _assert_governed(
            hybrid_records,
            sample["department"],
            sample["sensitivity"],
        )
    finally:
        await database_pool.close()
