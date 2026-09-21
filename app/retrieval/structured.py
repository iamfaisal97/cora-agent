"""Parameterized structured retrieval over ``contract_clauses``."""

from __future__ import annotations

from typing import Any

import asyncpg

from app.core.database import database_pool
from app.core.types import SensitivityLevel
from app.observability.tracing import observed_operation
from app.retrieval.models import ContractClauseRecord, GovernedRetrievalRequest
from app.retrieval.telemetry import (
    retrieval_failure_metadata,
    retrieval_input_metadata,
    retrieval_result_metadata,
)


_SENSITIVITY_RANK: dict[SensitivityLevel, int] = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "restricted": 3,
}

_BASE_COLUMNS = """
    id, document_id, filename, document_name, clause_type, clause_text,
    answer_label, source_row, source_column, metadata, created_at
"""


def _escape_like_pattern(value: str) -> str:
    """Escape PostgreSQL LIKE metacharacters for literal substring matching."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def build_where_clause(
    request: GovernedRetrievalRequest, start_index: int = 1
) -> tuple[str, list[Any]]:
    """Build parameterized predicates shared by structured and vector search.

    All values are passed as asyncpg bind parameters; dynamic SQL consists only
    of fixed, reviewed SQL fragments.
    """
    predicates: list[str] = []
    parameters: list[Any] = []

    def add(value: Any, predicate: str) -> None:
        parameters.append(value)
        predicates.append(predicate.format(index=start_index + len(parameters) - 1))

    if request.clause_types:
        add(request.clause_types, "clause_type = ANY(${index}::text[])")
    if request.document_ids:
        add(request.document_ids, "document_id = ANY(${index}::text[])")
    if request.filenames:
        add(request.filenames, "filename = ANY(${index}::text[])")
    if request.metadata_filters:
        add(request.metadata_filters, "metadata @> ${index}::jsonb")
    if request.vendors:
        add(
            [_escape_like_pattern(vendor) for vendor in request.vendors],
            """EXISTS (
                SELECT 1
                FROM unnest(${index}::text[]) AS requested_vendor(vendor)
                WHERE metadata ->> 'parties'
                    ILIKE '%' || requested_vendor.vendor || '%' ESCAPE E'\\\\'
            )""",
        )
    if request.expiring_before is not None:
        add(
            request.expiring_before,
            "NULLIF(metadata ->> 'expiration_date', '')::date <= ${index}::date",
        )

    # Defend even against unvalidated/model_construct inputs at the SQL boundary.
    if not request.allowed_departments:
        raise RuntimeError(
            "Governance-resolved department scope cannot be empty"
        )
    if "*" in request.allowed_departments and request.allowed_departments != ["*"]:
        raise RuntimeError("Unrestricted scope cannot be mixed with departments")

    # Rows without governed department/sensitivity metadata are excluded rather
    # than silently widening the caller's effective scope.
    if request.allowed_departments != ["*"]:
        add(request.allowed_departments, "metadata ->> 'department' = ANY(${index}::text[])")
    add(
        _SENSITIVITY_RANK[request.max_sensitivity],
        """CASE metadata ->> 'sensitivity'
            WHEN 'public' THEN 0
            WHEN 'internal' THEN 1
            WHEN 'confidential' THEN 2
            WHEN 'restricted' THEN 3
            ELSE -1
        END BETWEEN 0 AND ${index}""",
    )

    return (" AND ".join(predicates) if predicates else "TRUE", parameters)


def _record_from_row(row: asyncpg.Record, *, distance: float | None = None) -> ContractClauseRecord:
    values = dict(row)
    values["distance"] = distance if distance is not None else values.pop("distance", None)
    return ContractClauseRecord.model_validate(values)


async def structured_search(
    request: GovernedRetrievalRequest,
) -> list[ContractClauseRecord]:
    """Filter clause records by exact table fields and JSONB metadata."""
    with observed_operation(
        "query-structured-contracts",
        "retriever",
        input_metadata=retrieval_input_metadata(request, strategy="sql"),
    ) as observation:
        try:
            where_clause, parameters = build_where_clause(request)
            limit_index = len(parameters) + 1
            query = f"""
                SELECT {_BASE_COLUMNS}
                FROM contract_clauses
                WHERE {where_clause}
                ORDER BY document_id, clause_type, id
                LIMIT ${limit_index}
            """
            async with database_pool.connection() as connection:
                rows = await connection.fetch(query, *parameters, request.limit)
            records = [_record_from_row(row) for row in rows]
        except Exception as exc:
            observation.update(
                retrieval_failure_metadata(exc, strategy="sql"),
                level="ERROR",
                status_code="retrieval_failed",
            )
            raise
        observation.update(retrieval_result_metadata(records, strategy="sql"))
        return records


async def lexical_search(
    request: GovernedRetrievalRequest,
) -> list[ContractClauseRecord]:
    """Return governed clauses ranked by PostgreSQL full-text relevance."""
    with observed_operation(
        "query-lexical-contracts",
        "retriever",
        input_metadata=retrieval_input_metadata(request, strategy="hybrid"),
    ) as observation:
        try:
            where_clause, parameters = build_where_clause(request, start_index=2)
            limit_index = len(parameters) + 2
            query = f"""
                SELECT {_BASE_COLUMNS}
                FROM contract_clauses
                WHERE ({where_clause})
                  AND search_vector @@ websearch_to_tsquery('english', $1)
                ORDER BY ts_rank(search_vector, websearch_to_tsquery('english', $1)) DESC, id ASC
                LIMIT ${limit_index}
            """
            async with database_pool.connection() as connection:
                rows = await connection.fetch(
                    query, request.query, *parameters, request.limit
                )
            records = [_record_from_row(row) for row in rows]
        except Exception as exc:
            observation.update(
                retrieval_failure_metadata(exc, strategy="hybrid"),
                level="ERROR",
                status_code="retrieval_failed",
            )
            raise
        observation.update(retrieval_result_metadata(records, strategy="hybrid"))
        return records
