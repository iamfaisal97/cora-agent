"""LangGraph node that converts governed retrieval rows into evidence packages."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.evidence.assembler import EvidenceAssembler
from app.graph.state import AuditRecord, GraphState
from app.observability.models import TraceMetadata
from app.observability.tracing import (
    annotate_current_observation,
    observed_operation,
    telemetry_identifier,
)
from app.retrieval.models import ContractClauseRecord
from app.documents.models import UploadedDocumentChunkRecord


logger = logging.getLogger(__name__)


def _contract_records(
    retrieved_clauses: list[ContractClauseRecord],
) -> list[ContractClauseRecord]:
    """Defensively validate graph input against the canonical clause contract."""
    return [
        clause
        if isinstance(clause, ContractClauseRecord)
        else ContractClauseRecord.model_validate(clause)
        for clause in retrieved_clauses
    ]


async def evidence_node(state: GraphState) -> dict:
    """Assemble the sole Writer-facing evidence package for this request."""
    retrieved_clauses = state.get("retrieved_clauses")
    retrieved_upload_chunks = state.get("retrieved_upload_chunks", [])
    input_count = (
        len(retrieved_clauses) if isinstance(retrieved_clauses, list) else 0
    ) + (
        len(retrieved_upload_chunks)
        if isinstance(retrieved_upload_chunks, list)
        else 0
    )
    with observed_operation(
        "assemble-evidence",
        "chain",
        input_metadata=TraceMetadata(
            component="evidence",
            input_record_count=input_count,
        ),
    ) as observation:
        try:
            if not isinstance(retrieved_clauses, list):
                raise TypeError("retrieved_clauses must be a list")
            if not isinstance(retrieved_upload_chunks, list):
                raise TypeError("retrieved_upload_chunks must be a list")
            records = _contract_records(retrieved_clauses)
            upload_records = [
                item
                if isinstance(item, UploadedDocumentChunkRecord)
                else UploadedDocumentChunkRecord.model_validate(item)
                for item in retrieved_upload_chunks
            ]
            assembler = EvidenceAssembler()
            package = (
                assembler.assemble(records, upload_records)
                if upload_records
                else assembler.assemble(records)
            )
        except Exception as exc:
            logger.exception("Evidence assembly failed")
            failure = TraceMetadata(
                component="evidence",
                outcome="failed",
                failure_code="evidence_invalid",
                error_type=type(exc).__name__,
                input_record_count=input_count,
                result_count=0,
                citation_count=0,
            )
            observation.update(
                failure, level="ERROR", status_code="evidence_invalid"
            )
            annotate_current_observation(
                failure, level="ERROR", status_code="evidence_invalid"
            )
            return {
                "evidence_packages": [],
                "audit_trace": [
                    AuditRecord(
                        node_name="evidence",
                        action="Evidence assembly failed",
                        policy_decisions=[f"{type(exc).__name__}: {exc}"],
                        timestamp=datetime.now(timezone.utc).isoformat(),
                    )
                ],
            }

        citation_count = len(package.citations)
        metadata = TraceMetadata(
            component="evidence",
            outcome="success",
            input_record_count=input_count,
            result_count=1,
            deduplicated_count=input_count - citation_count,
            citation_count=citation_count,
            unique_document_count=len(
                {citation.document_id for citation in package.citations}
            ),
            evidence_character_count=len(package.formatted_context),
            record_hmacs=tuple(
                telemetry_identifier(
                    "record",
                    {
                        "citation_id": citation.citation_id,
                        "document_id": citation.document_id,
                    },
                )
                for citation in package.citations
            ),
        )
        observation.update(metadata)
        annotate_current_observation(metadata)

        return {
            "evidence_packages": [package],
            "audit_trace": [
                AuditRecord(
                    node_name="evidence",
                    action=f"Assembled evidence package with {len(package.citations)} citation(s)",
                    records_accessed=[
                        citation.document_id for citation in package.citations
                    ],
                    policy_decisions=[
                        "Formatted only approved contract and owner-bound upload fields for the Writer evidence boundary."
                    ],
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            ],
        }
