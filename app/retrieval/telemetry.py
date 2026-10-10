"""Content-free telemetry builders shared by governed retrieval operations."""

from __future__ import annotations

from app.observability.models import RetrievalStrategy, TraceMetadata
from app.observability.tracing import telemetry_identifier
from app.retrieval.models import ContractClauseRecord, GovernedRetrievalRequest


def retrieval_input_metadata(
    request: GovernedRetrievalRequest,
    *,
    strategy: RetrievalStrategy,
    selected_tools: tuple[str, ...] = (),
) -> TraceMetadata:
    """Describe a governed request using filter presence and counts only."""
    return TraceMetadata(
        component="retrieval",
        retrieval_strategy=strategy,
        selected_tools=selected_tools,
        unrestricted_scope=request.allowed_departments == ["*"],
        sensitivity_ceiling=request.max_sensitivity,
        department_scope_count=len(request.allowed_departments),
        department_filter_applied=request.allowed_departments != ["*"],
        sensitivity_filter_applied=True,
        vendor_filter_applied=bool(request.vendors),
        expiration_filter_applied=request.expiring_before is not None,
        clause_type_filter_applied=bool(request.clause_types),
        document_filter_applied=bool(request.document_ids),
        metadata_filter_applied=bool(request.metadata_filters),
        filename_filter_applied=bool(request.filenames),
        request_limit=request.limit,
    )


def retrieval_result_metadata(
    records: list[ContractClauseRecord],
    *,
    strategy: RetrievalStrategy,
    candidate_count: int | None = None,
    deduplicated_count: int | None = None,
) -> TraceMetadata:
    """Describe returned rows without exporting database identifiers or content."""
    return TraceMetadata(
        component="retrieval",
        outcome="success",
        retrieval_strategy=strategy,
        candidate_count=candidate_count,
        result_count=len(records),
        deduplicated_count=deduplicated_count,
        unique_document_count=len({record.document_id for record in records}),
        record_hmacs=tuple(
            telemetry_identifier(
                "record",
                {"clause_id": record.id, "document_id": record.document_id},
            )
            for record in records
        ),
    )


def retrieval_failure_metadata(
    exc: BaseException,
    *,
    strategy: RetrievalStrategy,
) -> TraceMetadata:
    """Describe retrieval failure without exporting exception messages."""
    return TraceMetadata(
        component="retrieval",
        outcome="failed",
        failure_code="retrieval_failed",
        error_type=type(exc).__name__,
        retrieval_strategy=strategy,
        result_count=0,
    )


def retrieval_request_view(request: GovernedRetrievalRequest) -> dict[str, object]:
    """Readable filters for content-capture tracing (never exported redacted)."""
    return {
        "query": request.query,
        "clause_types": list(request.clause_types),
        "vendors": list(request.vendors),
        "document_ids": list(request.document_ids),
        "expiring_before": str(request.expiring_before) if request.expiring_before else None,
        "limit": request.limit,
    }
