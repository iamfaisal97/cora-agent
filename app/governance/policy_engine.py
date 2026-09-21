"""
Governance Policy Engine — Layer 4 access-scope enforcement (policy-as-code).

Runs AFTER the Planner (which only *proposes* constraints) and BEFORE any
retrieval. Resolves the user's allowed scope from a verified immutable policy,
then narrows or rejects the proposed RetrievalConstraints. YAML is retained only
as an explicitly configured development/recovery bootstrap.

Enforcement rules:
  • Empty proposed departments are NOT treated as "all" — they are replaced with
    the user's allowed departments (closes the empty=all bypass).
  • Out-of-scope departments are dropped (narrowed) for Low/Medium/High risk,
    with the removal recorded in the audit trail.
  • On Critical risk, any out-of-scope request is HARD-REJECTED (no retrieval).

This module contains no LLM calls and touches no institutional data.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import yaml

from app.core.config import settings
from app.core.types import SensitivityLevel
from app.graph.state import (
    AccessScope,
    GovernanceMetadata,
    RetrievalConstraints,
    RiskLevel,
    UserContext,
)
from app.policies.models import PolicyRules, RolePolicyRule

# Sentinel stored in AccessScope.accessible_departments to mean "all departments"
# (no schema change to AccessScope — represented within its List[str] field).
ALL_DEPARTMENTS = "*"

# Restrictiveness order for picking the most permissive cap across roles.
_SENSITIVITY_ORDER: Tuple[SensitivityLevel, ...] = (
    "public",
    "internal",
    "confidential",
    "restricted",
)
_AUTHORIZATION_FAILURE = "User authorization was not verified."


@lru_cache
def load_policies() -> dict:
    """Load the development/recovery bootstrap policy from YAML."""
    with open(settings.POLICY_CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _sensitivity_rank(level: str) -> int:
    try:
        return _SENSITIVITY_ORDER.index(level)  # type: ignore[arg-type]
    except ValueError:
        return 0  # unknown → least permissive


def policy_rules_from_mapping(policies: dict) -> PolicyRules:
    """Strictly validate legacy YAML before it can influence Governance."""
    role_table = policies.get("roles", {})
    default_policy = policies.get(
        "default", {"department_scope": "own", "max_sensitivity": "public"}
    )
    return PolicyRules(
        roles={name: RolePolicyRule.model_validate(value) for name, value in role_table.items()},
        default=RolePolicyRule.model_validate(default_policy),
    )


def resolve_access_scope(
    user_context: UserContext,
    policy_rules: PolicyRules | None = None,
) -> AccessScope:
    """
    Compute the effective AccessScope for a user.

    The effective scope is always derived from verified roles and policy. Any
    caller-populated ``access_scope`` is ignored because Governance is the sole
    authority for department reach and sensitivity caps.
    """
    if not user_context.is_authorized:
        raise PermissionError(_AUTHORIZATION_FAILURE)

    rules = policy_rules or policy_rules_from_mapping(load_policies())
    role_table = rules.roles
    default_policy = rules.default

    accessible: list[str] = []
    max_sensitivity: SensitivityLevel = "public"
    grants_all = False

    matched_any = False
    for role in user_context.roles:
        policy = role_table.get(role)
        if policy is None:
            continue
        matched_any = True
        scope = policy.department_scope

        if scope == "all":
            grants_all = True
        elif scope == "broad":
            accessible.extend(policy.accessible_departments)
        else:  # "own"
            accessible.append(user_context.department)

        cap = policy.max_sensitivity
        if _sensitivity_rank(cap) > _sensitivity_rank(max_sensitivity):
            max_sensitivity = cap  # type: ignore[assignment]

    if not matched_any:
        scope = default_policy.department_scope
        if scope == "all":
            grants_all = True
        elif scope == "broad":
            accessible.extend(default_policy.accessible_departments)
        else:
            accessible.append(user_context.department)
        max_sensitivity = default_policy.max_sensitivity

    if grants_all:
        return AccessScope(accessible_departments=[ALL_DEPARTMENTS], max_sensitivity=max_sensitivity)

    # De-duplicate while preserving order.
    deduped = list(dict.fromkeys(accessible))
    return AccessScope(accessible_departments=deduped, max_sensitivity=max_sensitivity)


def enforce_access_scope(
    user_context: UserContext,
    risk_level: RiskLevel,
    proposed: RetrievalConstraints,
    policy_rules: PolicyRules | None = None,
) -> Tuple[UserContext, RetrievalConstraints, GovernanceMetadata]:
    """
    Enforce access scope on the planner's proposed constraints.

    Returns (updated_user_context, narrowed_constraints, governance_metadata).
    The returned user_context carries the resolved access_scope so downstream
    retrieval can read the sensitivity cap.
    """
    if not user_context.is_authorized:
        updated_user = user_context.model_copy(update={"access_scope": None})
        narrowed = proposed.model_copy(deep=True, update={"departments": []})
        governance = GovernanceMetadata(
            policy_decisions_made=[_AUTHORIZATION_FAILURE],
            is_compliant=False,
            rejection_reason=_AUTHORIZATION_FAILURE,
        )
        return updated_user, narrowed, governance

    scope = resolve_access_scope(user_context, policy_rules)
    decisions: list[str] = [
        f"Resolved access scope for roles={user_context.roles}: "
        f"departments={scope.accessible_departments}, max_sensitivity={scope.max_sensitivity}",
    ]

    # Copy so we never mutate caller state in place.
    updated_user = user_context.model_copy(update={"access_scope": scope})
    narrowed = proposed.model_copy(deep=True)

    # Unrestricted (e.g. legal) keeps any explicit business filter, but an
    # unfiltered request must still carry the explicit wildcard understood by
    # the governed retrieval contract. Empty never means unrestricted.
    if ALL_DEPARTMENTS in scope.accessible_departments:
        if not proposed.departments:
            narrowed.departments = [ALL_DEPARTMENTS]
            decisions.append(
                "No departments requested; unrestricted policy scope represented "
                "explicitly as ['*']."
            )
        else:
            decisions.append(
                "Role grants unrestricted department access; explicit department "
                "filters preserved."
            )
        gm = GovernanceMetadata(
            policy_decisions_made=decisions, is_compliant=True, rejection_reason=None
        )
        return updated_user, narrowed, gm

    allowed = scope.accessible_departments

    # Empty proposed departments must NOT mean "all" — inject the allowed set.
    if not proposed.departments:
        narrowed.departments = list(allowed)
        decisions.append(
            f"No departments requested; scoped to allowed departments {allowed} "
            "(empty is not treated as unrestricted)."
        )
        gm = GovernanceMetadata(
            policy_decisions_made=decisions, is_compliant=True, rejection_reason=None
        )
        return updated_user, narrowed, gm

    effective = [d for d in proposed.departments if d in allowed]
    removed = [d for d in proposed.departments if d not in allowed]

    # Hybrid rule: out-of-scope request at Critical risk is hard-rejected.
    if removed and risk_level == "Critical":
        narrowed.departments = []
        reason = (
            f"Critical-risk request for out-of-scope departments {removed} rejected "
            f"(allowed: {allowed})."
        )
        decisions.append(reason)
        gm = GovernanceMetadata(
            policy_decisions_made=decisions, is_compliant=False, rejection_reason=reason
        )
        return updated_user, narrowed, gm

    # Otherwise narrow to the in-scope subset.
    if removed:
        decisions.append(
            f"Dropped out-of-scope departments {removed}; narrowed to {effective or allowed}."
        )
    # If nothing survives the intersection, fall back to the full allowed set
    # rather than leaving it empty (empty != unrestricted downstream).
    narrowed.departments = effective or list(allowed)

    gm = GovernanceMetadata(
        policy_decisions_made=decisions, is_compliant=True, rejection_reason=None
    )
    return updated_user, narrowed, gm
