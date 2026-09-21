"""Embedding-backed semantic search over ``contract_clauses.embedding``."""

from __future__ import annotations

from functools import lru_cache

from pgvector import Vector

from app.core.config import settings
from app.core.database import database_pool
from app.core.gateway import retry_gateway_call
from app.observability.tracing import initialize_tracing, observed_operation
from app.retrieval.models import ContractClauseRecord, GovernedRetrievalRequest
from app.retrieval.structured import _BASE_COLUMNS, _record_from_row, build_where_clause
from app.retrieval.telemetry import (
    retrieval_failure_metadata,
    retrieval_input_metadata,
    retrieval_result_metadata,
)
from langfuse.openai import AsyncOpenAI


@lru_cache
def get_embedding_client() -> AsyncOpenAI:
    """Return the configured OpenAI-compatible embedding client."""
    if not settings.EMBEDDING_API_KEY or not settings.EMBEDDING_BASE_URL:
        raise RuntimeError("EMBEDDING_API_KEY and EMBEDDING_BASE_URL must be configured")
    initialize_tracing()
    return AsyncOpenAI(
        api_key=settings.EMBEDDING_API_KEY,
        base_url=settings.EMBEDDING_BASE_URL,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_retries=0,
    )


async def embed_query(query: str) -> list[float]:
    """Embed a query and reject gateway responses with the wrong dimension."""
    client = get_embedding_client()
    response = await retry_gateway_call(
        lambda: client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=query,
            name="embed-retrieval-query",
            metadata={"cora_component": "retrieval"},
        ),
        operation_name="Query embedding",
        telemetry_component="retrieval",
    )
    if len(response.data) != 1:
        raise RuntimeError("Embedding gateway returned an unexpected number of vectors")
    vector = response.data[0].embedding
    if len(vector) != settings.EMBEDDING_DIMENSIONS:
        raise RuntimeError(
            f"Expected {settings.EMBEDDING_DIMENSIONS}-dimensional query vector; "
            f"received {len(vector)}"
        )
    return vector


async def semantic_search(
    request: GovernedRetrievalRequest,
) -> list[ContractClauseRecord]:
    """Return authorized clauses ordered by cosine distance (lower is better)."""
    with observed_operation(
        "query-semantic-contracts",
        "retriever",
        input_metadata=retrieval_input_metadata(request, strategy="rag"),
    ) as observation:
        try:
            vector = await embed_query(request.query)
            where_clause, parameters = build_where_clause(request, start_index=2)
            limit_index = len(parameters) + 2
            query = f"""
                SELECT {_BASE_COLUMNS}, embedding <=> $1 AS distance
                FROM contract_clauses
                WHERE {where_clause}
                ORDER BY embedding <=> $1 ASC, id ASC
                LIMIT ${limit_index}
            """
            async with database_pool.connection() as connection:
                rows = await connection.fetch(
                    query, Vector(vector), *parameters, request.limit
                )
            records = [_record_from_row(row) for row in rows]
        except Exception as exc:
            observation.update(
                retrieval_failure_metadata(exc, strategy="rag"),
                level="ERROR",
                status_code="retrieval_failed",
            )
            raise
        observation.update(retrieval_result_metadata(records, strategy="rag"))
        return records
