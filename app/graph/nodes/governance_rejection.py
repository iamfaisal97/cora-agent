"""Deterministic terminal response for requests rejected before retrieval."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import ValidationError

from app.graph.state import (
    AuditRecord,
    GovernanceMetadata,
    GraphState,
    PlanningMetadata,
    UserContext,
)
from app.observability.tracing import annotate_current_observation, trace_metadata


GOVERNANCE_REJECTION_RESPONSE = (
    "Your request could not be processed because authorization or governance "
    "requirements were not satisfied."
)
# A Planner failure is a service fault, not a policy decision: telling the user
# their access was refused would be wrong, and a retry usually succeeds.
PLANNING_FAILED_RESPONSE = (
    "The contract answer service is temporarily unavailable. Please try again."
)


def _planning_failed(state: GraphState) -> bool:
    try:
        planning = PlanningMetadata.model_validate(state.get("planning_metadata"))
    except (ValidationError, AttributeError, TypeError):
        return False
    return planning.status == "failed"


def _rejection_reasons(state: GraphState) -> list[str]:
    """Describe failed prerequisites for the internal audit trace only."""
    reasons: list[str] = []

    def add_reason(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    try:
        user_context = UserContext.model_validate(state.get("user_context"))
    except (ValidationError, AttributeError, TypeError):
        user_context = None
    try:
        governance = GovernanceMetadata.model_validate(
            state.get("governance_metadata")
        )
    except (ValidationError, AttributeError, TypeError):
        governance = None

    try:
        planning = PlanningMetadata.model_validate(state.get("planning_metadata"))
    except (ValidationError, AttributeError, TypeError):
        planning = None

    if planning is None:
        add_reason("Planning outcome is missing or invalid.")
    elif planning.status == "failed":
        add_reason(planning.failure_reason or "Planning failed.")

    if user_context is None:
        add_reason("User context is missing or invalid.")
    elif not user_context.is_authorized:
        add_reason("User authorization was not verified.")
    if (
        user_context is not None
        and user_context.is_authorized
        and user_context.access_scope is None
    ):
        reasons.append("Governance-resolved access scope is missing.")
    if governance is None:
        reasons.append("Governance evaluation is missing.")
    elif not governance.is_compliant:
        add_reason(
            governance.rejection_reason
            or "Governance marked the request non-compliant."
        )

    return reasons or ["Governance routing prerequisites were not satisfied."]


async def governance_rejection_node(state: GraphState) -> dict:
    """Terminate safely without retrieval, evidence assembly, or generation."""
    metadata = trace_metadata(
        "governance",
        outcome="rejected",
        failure_code=(
            "authorization_missing"
            if not getattr(state.get("user_context"), "is_authorized", False)
            else "governance_rejected"
        ),
        authorized=getattr(state.get("user_context"), "is_authorized", None),
        governance_compliant=False,
        result_count=0,
    )
    annotate_current_observation(
        metadata,
        level="WARNING",
        status_code=metadata.failure_code,
    )
    return {
        "retrieved_clauses": [],
        "evidence_packages": [],
        "draft_response": None,
        "writer_metadata": None,
        "critic_verdict": None,
        "final_response": (
            PLANNING_FAILED_RESPONSE
            if _planning_failed(state)
            else GOVERNANCE_REJECTION_RESPONSE
        ),
        "audit_trace": [
            AuditRecord(
                node_name="governance_rejection",
                action="Request terminated before retrieval",
                tools_invoked=[],
                records_accessed=[],
                policy_decisions=_rejection_reasons(state),
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        ],
    }
