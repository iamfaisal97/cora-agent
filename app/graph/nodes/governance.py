"""
Governance Node — Layer 4 of the CORA Contract DB Agent (LangGraph).

Runs after the Planner, before Retrieval. Enforces access scope on the planner's
proposed RetrievalConstraints via the policy engine, populates the user's resolved
access_scope, records the decision, and emits an AuditRecord.

Governance-first invariant: no retrieval may run until this node marks the request
compliant. This node itself accesses no institutional data.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from pydantic import TypeAdapter

from app.core.types import RiskLevel
from app.governance.policy_engine import enforce_access_scope
from app.graph.state import (
    AuditRecord,
    GovernanceMetadata,
    GraphState,
    RetrievalConstraints,
    UserContext,
)
from app.observability.tracing import (
    annotate_current_observation,
    observed_operation,
    trace_metadata,
)
from app.policies.runtime import load_effective_policy


_RISK_ADAPTER = TypeAdapter(RiskLevel)
logger = logging.getLogger(__name__)


async def _governance_node_impl(state: GraphState) -> dict:
    user_context = UserContext.model_validate(state.get("user_context"))
    risk_level = _RISK_ADAPTER.validate_python(state.get("risk_level"))
    proposed = RetrievalConstraints.model_validate(
        state.get("retrieval_constraints")
    )

    if not user_context.is_authorized:
        updated_user = user_context.model_copy(update={"access_scope": None})
        narrowed = proposed.model_copy(deep=True, update={"departments": []})
        reason = "User authorization was not verified."
        gm = GovernanceMetadata(
            policy_decisions_made=[reason],
            is_compliant=False,
            rejection_reason=reason,
        )
    else:
        effective_policy = await load_effective_policy()
        updated_user, narrowed, gm = enforce_access_scope(
            user_context,
            risk_level,
            proposed,
            effective_policy.rules,
        )
        gm = gm.model_copy(
            update={
                "policy_source": effective_policy.source,
                "policy_activation_id": effective_policy.activation_id,
                "policy_digest": effective_policy.policy_digest,
                "policy_key_id": effective_policy.key_id,
                "policy_decisions_made": [
                    *gm.policy_decisions_made,
                    f"policy_source={effective_policy.source}",
                    f"policy_digest={effective_policy.policy_digest}",
                ],
            }
        )

    action = (
        "Access scope enforced: compliant"
        if gm.is_compliant
        else f"Access scope enforced: REJECTED ({gm.rejection_reason})"
    )
    audit_entry = AuditRecord(
        node_name="governance",
        action=action,
        tools_invoked=[],
        records_accessed=[],
        policy_decisions=gm.policy_decisions_made,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    return {
        "user_context": updated_user,
        "retrieval_constraints": narrowed,
        "governance_metadata": gm,
        "audit_trace": [audit_entry],
    }


async def governance_node(state: GraphState) -> dict:
    """Enforce policy or return a non-compliant, audited failure state."""
    with observed_operation(
        "enforce-governance-policy",
        "guardrail",
        input_metadata=trace_metadata(
            "governance",
            risk_level=state.get("risk_level"),
            authorized=getattr(state.get("user_context"), "is_authorized", None),
        ),
    ) as observation:
        try:
            result = await _governance_node_impl(state)
        except Exception as exc:
            logger.exception("Governance enforcement failed")
            reason = f"{type(exc).__name__}: {exc}"
            try:
                user_context = UserContext.model_validate(state.get("user_context"))
                updated_user = user_context.model_copy(update={"access_scope": None})
            except Exception:
                updated_user = None

            result = {
                "retrieval_constraints": RetrievalConstraints(),
                "governance_metadata": GovernanceMetadata(
                    policy_decisions_made=[reason],
                    is_compliant=False,
                    rejection_reason="Governance input validation or enforcement failed.",
                ),
                "audit_trace": [
                    AuditRecord(
                        node_name="governance",
                        action="Access scope enforcement failed closed",
                        tools_invoked=[],
                        records_accessed=[],
                        policy_decisions=[reason],
                        timestamp=datetime.now(timezone.utc).isoformat(),
                    )
                ],
            }
            if updated_user is not None:
                result["user_context"] = updated_user
            failure = trace_metadata(
                "governance",
                outcome="failed",
                failure_code="governance_failed",
                error_type=type(exc).__name__,
                authorized=(updated_user.is_authorized if updated_user else None),
                governance_compliant=False,
                risk_level=state.get("risk_level"),
            )
            observation.update(
                failure, level="ERROR", status_code="governance_failed"
            )
            annotate_current_observation(
                failure, level="ERROR", status_code="governance_failed"
            )
            return result

        user_context = result["user_context"]
        governance = result["governance_metadata"]
        scope = user_context.access_scope
        compliant = governance.is_compliant
        failure_code = (
            None
            if compliant
            else (
                "authorization_missing"
                if not user_context.is_authorized
                else "governance_rejected"
            )
        )
        metadata = trace_metadata(
            "governance",
            outcome="success" if compliant else "rejected",
            failure_code=failure_code,
            authorized=user_context.is_authorized,
            governance_compliant=compliant,
            risk_level=state.get("risk_level"),
            unrestricted_scope=(
                scope.accessible_departments == ["*"] if scope is not None else None
            ),
            department_scope_count=(
                len(scope.accessible_departments) if scope is not None else 0
            ),
            sensitivity_ceiling=(scope.max_sensitivity if scope is not None else None),
        )
        level = None if compliant else "WARNING"
        status = None if compliant else failure_code
        observation.update(metadata, level=level, status_code=status)
        annotate_current_observation(metadata, level=level, status_code=status)
        return result
