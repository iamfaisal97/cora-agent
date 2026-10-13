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


# Tables retrieval may read. Both share one column layout, so the governed
# WHERE clause applies identically; the name is never taken from input.
CLAUSE_TABLE = "contract_clauses"
PASSAGE_TABLE = "contract_passages"
_SEARCHABLE_TABLES = frozenset({CLAUSE_TABLE, PASSAGE_TABLE})


def _table(name: str) -> str:
    if name not in _SEARCHABLE_TABLES:
        raise ValueError(f"Unsupported retrieval table: {name!r}")
    return name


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


# Within each document, return the clauses that identify it (who the parties
# are and what the agreement is) before the alphabetical remainder. Without this,
# a result limit cuts "Parties" off behind clauses such as "Anti-Assignment", and
# the Writer correctly refuses to attribute a contract to a vendor it cannot see
# named in the evidence.
_IDENTITY_FIRST_ORDER = (
    "CASE clause_type WHEN 'Parties' THEN 0 WHEN 'Document Name' THEN 1 ELSE 2 END"
)


def is_corpus_wide_category_request(request: GovernedRetrievalRequest) -> bool:
    """A clause-category question across all contracts, not about named ones."""
    return bool(request.clause_types) and not (
        request.document_ids or request.vendors or request.filenames
    )


async def count_matching_documents(request: GovernedRetrievalRequest) -> int:
    """Count distinct contracts matching the request under its governed scope."""
    where_clause, parameters = build_where_clause(request)
    query = f"""
        SELECT count(DISTINCT document_id)
        FROM contract_clauses
        WHERE {where_clause}
    """
    async with database_pool.connection() as connection:
        return int(await connection.fetchval(query, *parameters))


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
            # A category question across the corpus gets one clause from each
            # of `limit` different contracts, so the answer can give that many
            # examples instead of several excerpts of the first few contracts.
            distinct = (
                "DISTINCT ON (document_id) "
                if is_corpus_wide_category_request(request)
                else ""
            )
            query = f"""
                SELECT {distinct}{_BASE_COLUMNS}
                FROM contract_clauses
                WHERE {where_clause}
                ORDER BY document_id, {_IDENTITY_FIRST_ORDER}, clause_type, id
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
    *,
    table: str = CLAUSE_TABLE,
    any_term: bool = False,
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
            # Default: every query term must appear (precise for short clause
            # rows). any_term: a passage matching some terms qualifies and
            # ranks by how many and how rare, since a whole question's words
            # ("how must notices be given") never all occur in one passage.
            # Prefix matching (':*') also tolerates the OCR typos and word
            # variants in scanned filings ("SEVERABILITV"). NULLIF keeps a
            # stopword-only question from forming an invalid query.
            tsquery = (
                "to_tsquery('english', NULLIF(replace("
                "plainto_tsquery('english', $1)::text, ' & ', ':* | '), '') || ':*')"
                if any_term
                else "websearch_to_tsquery('english', $1)"
            )
            query = f"""
                SELECT {_BASE_COLUMNS}
                FROM {_table(table)}
                WHERE ({where_clause})
                  AND search_vector @@ {tsquery}
                ORDER BY ts_rank(search_vector, {tsquery}) DESC, id ASC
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
