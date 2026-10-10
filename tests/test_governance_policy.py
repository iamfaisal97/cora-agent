import asyncio

import pytest

from app.governance.policy_engine import (
    ALL_DEPARTMENTS,
    enforce_access_scope,
    resolve_access_scope,
)
from app.graph.nodes.governance import governance_node
from app.graph.state import AccessScope, RetrievalConstraints, UserContext

faculty = UserContext(
    user_id="f1", roles=["faculty"], department="Physics", is_authorized=True
)
legal = UserContext(
    user_id="l1", roles=["legal"], department="Legal", is_authorized=True
)


# ── resolve_access_scope ────────────────────────────────────────────────────

def test_resolve_scope_faculty_own_department_internal():
    scope = resolve_access_scope(faculty)
    assert scope.accessible_departments == ["Physics"]
    assert scope.max_sensitivity == "internal"


def test_resolve_scope_legal_all_restricted():
    scope = resolve_access_scope(legal)
    assert scope.accessible_departments == [ALL_DEPARTMENTS]
    assert scope.max_sensitivity == "restricted"


def test_resolve_scope_procurement_broad_cross_department():
    procurement = UserContext(
        user_id="p1",
        roles=["procurement"],
        department="Procurement",
        is_authorized=True,
    )
    scope = resolve_access_scope(procurement)
    assert scope.accessible_departments == ["Procurement", "Finance"]
    assert scope.max_sensitivity == "confidential"


def test_resolve_scope_research_services_broad():
    research_services = UserContext(
        user_id="rs1",
        roles=["research_services"],
        department="Research",
        is_authorized=True,
    )
    scope = resolve_access_scope(research_services)
    expected = ["Research", "Legal", "Finance", "Procurement"]
    assert scope.accessible_departments == expected
    assert scope.max_sensitivity == "confidential"


def test_resolve_scope_ignores_forged_prepopulated_access_scope():
    forged = UserContext(
        user_id="f1",
        roles=["faculty"],
        department="Physics",
        is_authorized=True,
        access_scope=AccessScope(
            accessible_departments=[ALL_DEPARTMENTS],
            max_sensitivity="restricted",
        ),
    )

    scope = resolve_access_scope(forged)

    assert scope.accessible_departments == ["Physics"]
    assert scope.max_sensitivity == "internal"


def test_resolve_scope_rejects_unauthorized_identity():
    with pytest.raises(PermissionError, match="authorization"):
        resolve_access_scope(faculty.model_copy(update={"is_authorized": False}))


# ── enforce_access_scope ────────────────────────────────────────────────────

def test_empty_departments_are_scoped_not_treated_as_all():
    # The core bypass fix: empty request must NOT mean "all departments".
    _, narrowed, gm = enforce_access_scope(
        faculty, "Medium", RetrievalConstraints(departments=[])
    )
    assert narrowed.departments == ["Physics"]
    assert gm.is_compliant is True


def test_cross_scope_request_narrowed_for_non_critical():
    _, narrowed, gm = enforce_access_scope(
        faculty, "High", RetrievalConstraints(departments=["Finance"])
    )
    # Finance is out of a faculty member's scope → dropped, fall back to own dept.
    assert "Finance" not in narrowed.departments
    assert narrowed.departments == ["Physics"]
    assert gm.is_compliant is True
    assert any("Finance" in d for d in gm.policy_decisions_made)


def test_critical_out_of_scope_is_rejected():
    _, narrowed, gm = enforce_access_scope(
        faculty, "Critical", RetrievalConstraints(departments=["Finance"])
    )
    assert gm.is_compliant is False
    assert gm.rejection_reason is not None
    assert narrowed.departments == []


def test_legal_scope_all_leaves_constraints_unchanged():
    proposed = RetrievalConstraints(departments=["Finance", "Research"])
    updated_user, narrowed, gm = enforce_access_scope(legal, "Critical", proposed)
    assert narrowed.departments == ["Finance", "Research"]
    assert gm.is_compliant is True
    assert updated_user.access_scope is not None
    assert updated_user.access_scope.max_sensitivity == "restricted"


def test_legal_scope_all_mints_explicit_wildcard_for_unfiltered_request():
    updated_user, narrowed, gm = enforce_access_scope(
        legal,
        "Medium",
        RetrievalConstraints(departments=[]),
    )

    assert narrowed.departments == [ALL_DEPARTMENTS]
    assert gm.is_compliant is True
    assert updated_user.access_scope is not None
    assert updated_user.access_scope.accessible_departments == [ALL_DEPARTMENTS]
    assert any("explicitly" in decision for decision in gm.policy_decisions_made)


def test_enforce_populates_resolved_access_scope():
    updated_user, _, _ = enforce_access_scope(
        faculty, "Low", RetrievalConstraints(departments=[])
    )
    assert updated_user.access_scope is not None
    assert updated_user.access_scope.max_sensitivity == "internal"


def test_enforce_rejects_unauthorized_without_resolving_policy(monkeypatch):
    unauthorized = faculty.model_copy(
        update={
            "is_authorized": False,
            "access_scope": AccessScope(
                accessible_departments=[ALL_DEPARTMENTS],
                max_sensitivity="restricted",
            ),
        }
    )

    def must_not_resolve(user_context):
        raise AssertionError("policy resolution must not run")

    monkeypatch.setattr(
        "app.governance.policy_engine.resolve_access_scope",
        must_not_resolve,
    )
    updated_user, narrowed, governance = enforce_access_scope(
        unauthorized,
        "Low",
        RetrievalConstraints(departments=["Finance"]),
    )

    assert updated_user.access_scope is None
    assert narrowed.departments == []
    assert governance.is_compliant is False
    assert "authorization" in governance.rejection_reason.lower()


# ── governance_node ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_governance_node_appends_one_audit_record():
    state = {
        "user_context": faculty,
        "risk_level": "Medium",
        "retrieval_constraints": RetrievalConstraints(departments=["Finance"]),
        "audit_trace": [],
    }
    result = await governance_node(state)
    assert len(result["audit_trace"]) == 1
    assert result["audit_trace"][0].node_name == "governance"
    assert result["governance_metadata"].is_compliant is True
    assert result["retrieval_constraints"].departments == ["Physics"]


@pytest.mark.asyncio
async def test_governance_node_rejects_critical_out_of_scope():
    state = {
        "user_context": faculty,
        "risk_level": "Critical",
        "retrieval_constraints": RetrievalConstraints(departments=["Finance"]),
        "audit_trace": [],
    }
    result = await governance_node(state)
    assert result["governance_metadata"].is_compliant is False
    assert "REJECTED" in result["audit_trace"][0].action


@pytest.mark.asyncio
async def test_governance_node_rejects_unauthorized_before_policy_enforcement(
    monkeypatch,
):
    unauthorized = faculty.model_copy(
        update={
            "is_authorized": False,
            "access_scope": AccessScope(
                accessible_departments=[ALL_DEPARTMENTS],
                max_sensitivity="restricted",
            ),
        }
    )

    def must_not_enforce(*args, **kwargs):
        raise AssertionError("policy enforcement must not run")

    monkeypatch.setattr(
        "app.graph.nodes.governance.enforce_access_scope",
        must_not_enforce,
    )
    result = await governance_node(
        {
            "user_context": unauthorized,
            "risk_level": "Low",
            "retrieval_constraints": RetrievalConstraints(departments=["Finance"]),
            "audit_trace": [],
        }
    )

    assert result["user_context"].access_scope is None
    assert result["retrieval_constraints"].departments == []
    assert result["governance_metadata"].is_compliant is False
    assert "authorization" in result["audit_trace"][0].action.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        {
            "user_context": {"invalid": True},
            "risk_level": "Low",
            "retrieval_constraints": RetrievalConstraints(),
        },
        {
            "user_context": faculty,
            "risk_level": "Invalid",
            "retrieval_constraints": RetrievalConstraints(),
        },
    ],
)
async def test_governance_malformed_inputs_fail_closed_with_audit(state):
    result = await governance_node(state)

    assert result["governance_metadata"].is_compliant is False
    assert result["retrieval_constraints"].departments == []
    assert result["audit_trace"][0].action == (
        "Access scope enforcement failed closed"
    )


@pytest.mark.asyncio
async def test_governance_unexpected_exception_is_audited(monkeypatch):
    def fail(*args, **kwargs):
        raise KeyError("unexpected governance failure")

    monkeypatch.setattr("app.graph.nodes.governance.enforce_access_scope", fail)
    result = await governance_node(
        {
            "user_context": faculty,
            "risk_level": "Low",
            "retrieval_constraints": RetrievalConstraints(),
        }
    )

    assert result["user_context"].access_scope is None
    assert result["governance_metadata"].is_compliant is False
    assert "KeyError" in result["audit_trace"][0].policy_decisions[0]


@pytest.mark.asyncio
async def test_governance_does_not_swallow_cancellation(monkeypatch):
    def cancel(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr("app.graph.nodes.governance.enforce_access_scope", cancel)

    with pytest.raises(asyncio.CancelledError):
        await governance_node(
            {
                "user_context": faculty,
                "risk_level": "Low",
                "retrieval_constraints": RetrievalConstraints(),
            }
        )


# ── Deployed policy ─────────────────────────────────────────────────────────

def test_deployed_policy_grants_every_role_unrestricted_access():
    """Documents the current deployment choice in app/governance/policies.yaml."""
    import yaml
    from pathlib import Path

    deployed = yaml.safe_load(
        (Path(__file__).parents[1] / "app" / "governance" / "policies.yaml").read_text()
    )
    rules = [*deployed["roles"].values(), deployed["default"]]
    assert set(deployed["roles"]) == {"faculty", "research_services", "procurement", "legal"}
    assert all(rule["department_scope"] == "all" for rule in rules)
    assert all(rule["max_sensitivity"] == "restricted" for rule in rules)
