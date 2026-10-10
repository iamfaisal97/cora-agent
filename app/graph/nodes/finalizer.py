"""Deterministic publication boundary for Critic-approved or blocked output."""

from __future__ import annotations

import hmac
import logging
from datetime import datetime, timezone

from pydantic import ValidationError

from app.core.config import settings
from app.core.integrity import artifact_digest, review_mac
from app.graph.state import (
    AuditRecord,
    CriticVerdict,
    GovernanceMetadata,
    GraphState,
    UserContext,
)
from app.observability.tracing import (
    annotate_current_observation,
    observed_operation,
    telemetry_identifier,
    trace_metadata,
)


CRITIC_BLOCKED_RESPONSE = (
    "I couldn’t safely complete this contract request. Please try again or contact "
    "support if the problem continues."
)
logger = logging.getLogger(__name__)


def _validate_publication(state: GraphState) -> tuple[CriticVerdict | None, list[str]]:
    """Return the validated verdict and every reason publication must be denied."""
    failures: list[str] = []

    try:
        user_context = UserContext.model_validate(state.get("user_context"))
    except ValidationError:
        user_context = None
        failures.append("user_context is missing or invalid")
    if user_context is not None and (
        not user_context.is_authorized or user_context.access_scope is None
    ):
        failures.append("authorization or Governance-resolved access scope is missing")

    try:
        governance = GovernanceMetadata.model_validate(
            state.get("governance_metadata")
        )
    except ValidationError:
        governance = None
        failures.append("governance approval is missing or invalid")
    if governance is not None and not governance.is_compliant:
        failures.append("governance decision is non-compliant")

    try:
        verdict = CriticVerdict.model_validate(state.get("critic_verdict"))
    except ValidationError:
        verdict = None
        failures.append("critic verdict is missing, malformed, or unsealed")
    if verdict is not None and verdict.decision != "approve":
        failures.append(f"critic decision is {verdict.decision}")

    draft = state.get("draft_response")
    if not isinstance(draft, str) or not draft.strip():
        failures.append("draft response is missing or invalid")

    if verdict is not None and verdict.decision == "approve":
        expected = review_mac(state)
        if verdict.review_key_id != settings.INTEGRITY_HMAC_KEY_ID:
            failures.append("review key identifier is not currently trusted")
        if not hmac.compare_digest(verdict.review_mac or "", expected):
            failures.append("review MAC does not match current governed state")

    return verdict, failures


async def finalizer_node(state: GraphState) -> dict:
    """Publish only an approved draft; replace every other outcome safely."""
    with observed_operation(
        "verify-publication-integrity",
        "guardrail",
        input_metadata=trace_metadata(
            "finalizer",
            critic_decision=getattr(state.get("critic_verdict"), "decision", None),
            review_key_id=getattr(state.get("critic_verdict"), "review_key_id", None),
        ),
    ) as observation:
        try:
            verdict, failures = _validate_publication(state)
            error_type = None
        except Exception as exc:
            logger.exception("Finalizer validation failed")
            verdict = None
            failures = [f"{type(exc).__name__}: {exc}"]
            error_type = type(exc).__name__

        approved = not failures
        final_response = (
            state["draft_response"] if approved else CRITIC_BLOCKED_RESPONSE
        )
        review_key_match = (
            verdict is not None
            and verdict.review_key_id == settings.INTEGRITY_HMAC_KEY_ID
        )
        review_mac_valid = (
            verdict is not None
            and verdict.decision == "approve"
            and not any("review MAC" in failure for failure in failures)
        )
        metadata = trace_metadata(
            "finalizer",
            outcome="success" if approved else "blocked",
            failure_code=None if approved else "integrity_validation_failed",
            error_type=error_type,
            critic_decision=verdict.decision if verdict is not None else None,
            review_key_id=verdict.review_key_id if verdict is not None else None,
            review_key_match=review_key_match,
            review_mac_valid=review_mac_valid,
            publication_approved=approved,
            response_character_count=len(final_response),
            artifact_hmac=telemetry_identifier("artifact", final_response),
        )
        level = None if approved else "ERROR"
        status = None if approved else "integrity_validation_failed"
        observation.update(metadata, level=level, status_code=status)
        annotate_current_observation(metadata, level=level, status_code=status)
        return {
            "draft_response": state["draft_response"] if approved else None,
            "final_response": final_response,
            "audit_trace": [
                AuditRecord(
                    node_name="finalizer",
                    action=(
                        "Published Critic-approved response"
                        if approved
                        else "Blocked unapproved response"
                    ),
                    tools_invoked=[],
                    records_accessed=[],
                    policy_decisions=[
                        f"critic_decision={verdict.decision if verdict else 'missing_or_invalid'}",
                        *(verdict.issues if verdict is not None else ()),
                        *failures,
                    ],
                    artifact_digests={
                        "final_response": artifact_digest(final_response),
                    },
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            ],
        }
