"""Governance-first authenticated chat endpoint."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import ValidationError

from app.api.models import ChatCitationReference, ChatOutcome, ChatRequest, ChatResponse
from app.auth.dependencies import get_authenticated_user
from app.evidence.assembler import EvidencePackage
from app.graph.state import (
    AuditRecord,
    CriticVerdict,
    GovernanceMetadata,
    HumanReviewRequest,
    UserContext,
    WriterMetadata,
)
from app.graph.workflow import invoke_workflow


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["chat"])


def _outcome(result: Mapping[str, object]) -> ChatOutcome:
    governance = GovernanceMetadata.model_validate(result.get("governance_metadata"))
    if not governance.is_compliant:
        return "governance_denied"
    if result.get("human_review_request") is not None:
        HumanReviewRequest.model_validate(result["human_review_request"])
        return "human_review"
    writer = WriterMetadata.model_validate(result.get("writer_metadata"))
    if writer.status == "insufficient_evidence":
        return "insufficient_evidence"
    verdict = CriticVerdict.model_validate(result.get("critic_verdict"))
    if verdict.decision != "approve":
        return "blocked"
    return "completed"


def _citation_references(
    result: Mapping[str, object],
) -> tuple[ChatCitationReference, ...]:
    packages = result.get("evidence_packages", [])
    if not isinstance(packages, list):
        raise ValueError("workflow evidence package collection is malformed")
    references: dict[str, ChatCitationReference] = {}
    for raw_package in packages:
        package = EvidencePackage.model_validate(raw_package)
        for citation in package.citations:
            references[citation.citation_id] = ChatCitationReference(
                citation_id=citation.citation_id,
                document_id=citation.document_id,
                document_name=citation.document_name,
                clause_type=citation.clause_type,
            )
    return tuple(references.values())


def _chat_response(result: Mapping[str, object], trace_id: str) -> ChatResponse:
    final_response = result.get("final_response")
    if not isinstance(final_response, str) or not final_response.strip():
        raise ValueError("workflow did not produce a publication-safe final response")

    governance = GovernanceMetadata.model_validate(result.get("governance_metadata"))
    raw_audit = result.get("audit_trace", [])
    raw_records = result.get("retrieved_clauses", [])
    if not isinstance(raw_audit, list) or not isinstance(raw_records, list):
        raise ValueError("workflow transparency collections are malformed")
    audit = tuple(AuditRecord.model_validate(record) for record in raw_audit)
    tools = tuple(
        dict.fromkeys(tool for record in audit for tool in record.tools_invoked)
    )
    outcome = _outcome(result)
    publication_approved = outcome == "completed"

    return ChatResponse(
        message=final_response.strip(),
        trace_id=trace_id,
        outcome=outcome,
        policy_compliant=governance.is_compliant,
        policy_source=governance.policy_source,
        retrieval_tools=tools,
        retrieved_record_count=len(raw_records) if publication_approved else 0,
        audit_event_count=len(audit),
        citations=_citation_references(result) if publication_approved else (),
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    user_context: UserContext = Depends(get_authenticated_user),
) -> ChatResponse:
    """Invoke CORA through its canonical audited workflow boundary."""
    trace_id = str(uuid4())
    initial_state = {
        "trace_id": trace_id,
        "user_query": request.message,
        "user_context": user_context,
        "revision_count": 0,
        "evidence_packages": [],
        "audit_trace": [],
    }
    try:
        result = await invoke_workflow(initial_state)
        return _chat_response(result, trace_id)
    except asyncio.CancelledError:
        raise
    except (ValidationError, ValueError, RuntimeError, OSError) as exc:
        logger.exception("CORA workflow failed closed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CORA could not produce a verified response.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected CORA workflow failure")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CORA could not produce a verified response.",
        ) from exc
