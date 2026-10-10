"""Owner- and trace-bound hybrid retrieval over ephemeral uploaded documents."""

from __future__ import annotations

import asyncio
from uuid import UUID

from pgvector import Vector

from app.application.database import application_database_pool
from app.core.config import settings
from app.documents.models import UploadedDocumentChunkRecord, UploadedDocumentContext
from app.observability.tracing import observed_operation, trace_metadata
from app.retrieval.semantic import embed_query


_RRF_K = 60
_COLUMNS = """
    c.chunk_id, c.document_id, d.sanitized_filename AS document_name,
    c.page_number, c.chunk_ordinal, c.section_heading, c.chunk_text,
    c.plaintext_sha256
"""


def _record(row) -> UploadedDocumentChunkRecord:
    return UploadedDocumentChunkRecord(**dict(row))


async def lexical_document_search(
    context: UploadedDocumentContext,
    query: str,
) -> list[UploadedDocumentChunkRecord]:
    sql = f"""
        SELECT {_COLUMNS}
        FROM cora_app.uploaded_document_chunks c
        JOIN cora_app.uploaded_documents d ON d.document_id=c.document_id
        WHERE d.document_id=$1 AND d.owner_user_id=$2
          AND d.thread_id=$3 AND d.status='claimed'
          AND d.claimed_trace_id=$4 AND d.expires_at>now()
          AND c.search_vector @@ websearch_to_tsquery('english', $5)
        ORDER BY ts_rank(c.search_vector, websearch_to_tsquery('english', $5)) DESC,
                 c.page_number, c.chunk_ordinal
        LIMIT $6
    """
    async with application_database_pool.connection() as connection:
        rows = await connection.fetch(
            sql,
            context.document_id,
            context.owner_user_id,
            context.thread_id,
            context.trace_id,
            query,
            settings.APP_UPLOAD_RETRIEVAL_LIMIT,
        )
    return [_record(row) for row in rows]


async def semantic_document_search(
    context: UploadedDocumentContext,
    query: str,
) -> list[UploadedDocumentChunkRecord]:
    vector = await embed_query(query)
    # Restrict to this document's chunks before ranking: ordering the whole
    # chunk table by distance can use the approximate HNSW index, which
    # filters its ~40 nearest chunks (from every user's uploads) afterwards
    # and so returns none of this document once enough uploads exist.
    sql = f"""
        WITH candidates AS MATERIALIZED (
            SELECT {_COLUMNS}, c.embedding <=> $5 AS distance
            FROM cora_app.uploaded_document_chunks c
            JOIN cora_app.uploaded_documents d ON d.document_id=c.document_id
            WHERE d.document_id=$1 AND d.owner_user_id=$2
              AND d.thread_id=$3 AND d.status='claimed'
              AND d.claimed_trace_id=$4 AND d.expires_at>now()
        )
        SELECT chunk_id, document_id, document_name, page_number, chunk_ordinal,
               section_heading, chunk_text, plaintext_sha256
        FROM candidates
        ORDER BY distance, page_number, chunk_ordinal
        LIMIT $6
    """
    async with application_database_pool.connection() as connection:
        rows = await connection.fetch(
            sql,
            context.document_id,
            context.owner_user_id,
            context.thread_id,
            context.trace_id,
            Vector(vector),
            settings.APP_UPLOAD_RETRIEVAL_LIMIT,
        )
    return [_record(row) for row in rows]


def fuse_document_results(
    *ranked_sets: list[UploadedDocumentChunkRecord],
    limit: int,
) -> list[UploadedDocumentChunkRecord]:
    scores: dict[UUID, float] = {}
    first_rank: dict[UUID, int] = {}
    records: dict[UUID, UploadedDocumentChunkRecord] = {}
    for ranked in ranked_sets:
        for rank, record in enumerate(ranked, start=1):
            scores[record.chunk_id] = scores.get(record.chunk_id, 0.0) + 1 / (
                _RRF_K + rank
            )
            first_rank[record.chunk_id] = min(
                first_rank.get(record.chunk_id, rank), rank
            )
            records.setdefault(record.chunk_id, record)
    ranked_ids = sorted(
        records,
        key=lambda item: (-scores[item], first_rank[item], str(item)),
    )
    return [records[item] for item in ranked_ids[:limit]]


async def hybrid_document_search(
    context: UploadedDocumentContext,
    query: str,
) -> list[UploadedDocumentChunkRecord]:
    with observed_operation(
        "retrieve-uploaded-document",
        "retriever",
        input_metadata=trace_metadata(
            "document",
            retrieval_strategy="hybrid",
            request_limit=settings.APP_UPLOAD_RETRIEVAL_LIMIT,
        ),
    ) as observation:
        lexical, semantic = await asyncio.gather(
            lexical_document_search(context, query),
            semantic_document_search(context, query),
        )
        records = fuse_document_results(
            lexical,
            semantic,
            limit=settings.APP_UPLOAD_RETRIEVAL_LIMIT,
        )
        observation.update(
            trace_metadata(
                "document",
                outcome="success",
                retrieval_strategy="hybrid",
                lexical_candidate_count=len(lexical),
                semantic_candidate_count=len(semantic),
                result_count=len(records),
            )
        )
        return records
