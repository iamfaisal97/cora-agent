"""Terminal placeholder for requests requiring external human review."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import ValidationError

from app.core.integrity import artifact_digest, review_content_digest
from app.graph.state import AuditRecord, CriticVerdict, GraphState, HumanReviewRequest
from app.observability.tracing import (
    annotate_current_observation,
    telemetry_identifier,
    trace_event,
    trace_metadata,
)


HUMAN_REVIEW_RESPONSE = (
    "This request could not be safely completed automatically and requires human review."
)


async def human_review_node(state: GraphState) -> dict:
    """Hide the draft and emit an immutable pending-review handoff."""
    try:
        verdict = CriticVerdict.model_validate(state.get("critic_verdict"))
        issues = tuple(verdict.issues) or (
            "Critic routing state requires manual verification.",
        )
    except (ValidationError, AttributeError, TypeError):
        verdict = None
        issues = ("Critic verdict is missing, malformed, or unsealed.",)
    reason = "Automated verification could not safely complete the request."
    trace_id = str(state.get("trace_id") or "trace-unavailable")
    try:
        content_digest = review_content_digest(state)
    except (TypeError, ValueError):
        content_digest = None
    review_key = artifact_digest(
        {
            "trace_id": trace_id,
            "reason": reason,
            "issues": issues,
            "reviewed_content_digest": content_digest,
        }
    )
    request = HumanReviewRequest(
        review_id=f"review_{review_key[:16]}",
        trace_id=trace_id,
        reason=reason,
        issues=issues,
        reviewed_content_digest=content_digest,
        requested_at=datetime.now(timezone.utc),
    )
    metadata = trace_metadata(
        "human_review",
        outcome="escalated",
        failure_code="human_review_required",
        critic_decision=verdict.decision if verdict is not None else None,
        issue_count=len(issues),
        human_review_status=request.status,
        artifact_hmac=telemetry_identifier("artifact", request.review_id),
    )
    trace_event("escalate-human-review", metadata)
    annotate_current_observation(
        metadata,
        level="WARNING",
        status_code="human_review_required",
    )
    return {
        "draft_response": None,
        "final_response": HUMAN_REVIEW_RESPONSE,
        "human_review_request": request,
        "audit_trace": [
            AuditRecord(
                node_name="human_review",
                action="Escalated request for human review",
                tools_invoked=[],
                records_accessed=[],
                policy_decisions=list(issues),
                artifact_digests={
                    "human_review_request": artifact_digest(request),
                    "final_response": artifact_digest(HUMAN_REVIEW_RESPONSE),
                },
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        ],
    }
