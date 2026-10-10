"""Governed hybrid retrieval using lexical and semantic Reciprocal Rank Fusion."""

from __future__ import annotations

import asyncio

from app.observability.tracing import observed_operation, trace_metadata
from app.retrieval.models import ContractClauseRecord, GovernedRetrievalRequest
from app.retrieval.semantic import semantic_search
from app.retrieval.structured import CLAUSE_TABLE, lexical_search
from app.retrieval.telemetry import retrieval_result_metadata


_RRF_K = 60


def _rrf_scores(
    *ranked_result_sets: list[ContractClauseRecord],
) -> dict[int, float]:
    """Calculate one RRF score per clause ID from one-based result ranks."""
    scores: dict[int, float] = {}
    for ranked_records in ranked_result_sets:
        for rank, record in enumerate(ranked_records, start=1):
            scores[record.id] = scores.get(record.id, 0.0) + 1 / (_RRF_K + rank)
    return scores


async def hybrid_search(
    request: GovernedRetrievalRequest,
    *,
    table: str = CLAUSE_TABLE,
    any_term: bool = False,
) -> list[ContractClauseRecord]:
    """Fuse governed lexical and semantic rankings using Reciprocal Rank Fusion."""
    lexical_records, semantic_records = await asyncio.gather(
        lexical_search(request, table=table, any_term=any_term),
        semantic_search(request, table=table),
    )

    overlap_count = len(
        {record.id for record in lexical_records}
        & {record.id for record in semantic_records}
    )
    with observed_operation(
        "fuse-hybrid-ranks",
        "span",
        input_metadata=trace_metadata(
            "retrieval",
            retrieval_strategy="hybrid",
            lexical_candidate_count=len(lexical_records),
            semantic_candidate_count=len(semantic_records),
            overlap_count=overlap_count,
            request_limit=request.limit,
        ),
    ) as observation:
        scores = _rrf_scores(lexical_records, semantic_records)
        first_rank: dict[int, int] = {}
        records_by_id: dict[int, ContractClauseRecord] = {}

        for ranked_records in (lexical_records, semantic_records):
            for rank, record in enumerate(ranked_records, start=1):
                first_rank[record.id] = min(first_rank.get(record.id, rank), rank)
                records_by_id.setdefault(record.id, record)

        ranked_ids = sorted(
            records_by_id,
            key=lambda record_id: (-scores[record_id], first_rank[record_id], record_id),
        )
        records = [
            records_by_id[record_id] for record_id in ranked_ids[: request.limit]
        ]
        output = retrieval_result_metadata(
            records,
            strategy="hybrid",
            candidate_count=len(lexical_records) + len(semantic_records),
            deduplicated_count=(
                len(lexical_records) + len(semantic_records) - len(records_by_id)
            ),
        ).model_copy(
            update={
                "lexical_candidate_count": len(lexical_records),
                "semantic_candidate_count": len(semantic_records),
                "overlap_count": overlap_count,
            }
        )
        observation.update(output)
        return records
