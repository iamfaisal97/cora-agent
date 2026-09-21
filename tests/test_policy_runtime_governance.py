from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.config import settings
from app.graph.nodes.governance import governance_node
from app.graph.state import RetrievalConstraints, UserContext
from app.observability.audit.models import AuditActorReference
from app.policies.crypto import candidate_digest, candidate_mac
from app.policies.models import (
    ActivePolicySnapshot,
    PolicyActivation,
    PolicyReview,
    PolicyRuleCandidate,
    PolicyRules,
    RolePolicyRule,
    utc_now,
)
from app.policies.runtime import load_effective_policy


def _snapshot() -> ActivePolicySnapshot:
    candidate_id = uuid4()
    creator = AuditActorReference(actor_type="user", actor_id_hmac="1" * 64)
    reviewer = AuditActorReference(actor_type="reviewer", actor_id_hmac="2" * 64)
    base = {
        "schema_version": "cora.policy-candidate.v1",
        "candidate_id": candidate_id,
        "source_document_ids": (uuid4(),),
        "created_by": creator,
        "created_at": utc_now(),
        "model_name": "test-model",
        "prompt_version": "test-v1",
        "rules": PolicyRules(
            roles={
                "faculty": RolePolicyRule(
                    department_scope="own", max_sensitivity="confidential"
                )
            },
            default=RolePolicyRule(
                department_scope="own", max_sensitivity="public"
            ),
        ),
        "conflicts": (),
    }
    candidate = PolicyRuleCandidate(
        **base,
        candidate_sha256=candidate_digest(base),
        key_id=settings.POLICY_HMAC_KEY_ID,
        candidate_mac=candidate_mac(base),
    )
    review = PolicyReview(
        review_id=uuid4(),
        candidate_id=candidate_id,
        reviewer=reviewer,
        decision="approved",
        reason="Validated against source PDF",
        reviewed_at=utc_now(),
    )
    activation = PolicyActivation(
        activation_id=uuid4(),
        sequence_number=1,
        candidate_id=candidate_id,
        activated_by=AuditActorReference(actor_type="user", actor_id_hmac="3" * 64),
        activated_at=utc_now(),
    )
    return ActivePolicySnapshot(
        activation=activation, candidate=candidate, review=review.approval
    )


@pytest.mark.asyncio
async def test_repository_policy_is_verified_and_bound_to_governance(monkeypatch):
    snapshot = _snapshot()

    class Repository:
        async def get_active_snapshot(self):
            return snapshot

    monkeypatch.setattr(settings, "POLICY_REPOSITORY_REQUIRED", True)
    effective = await load_effective_policy(Repository())

    async def load():
        return effective

    monkeypatch.setattr("app.graph.nodes.governance.load_effective_policy", load)
    result = await governance_node(
        {
            "user_context": UserContext(
                user_id="u1",
                roles=["faculty"],
                department="Physics",
                is_authorized=True,
            ),
            "risk_level": "Low",
            "retrieval_constraints": RetrievalConstraints(),
        }
    )

    assert result["user_context"].access_scope.max_sensitivity == "confidential"
    metadata = result["governance_metadata"]
    assert metadata.policy_source == "repository"
    assert metadata.policy_activation_id == str(snapshot.activation.activation_id)
    assert metadata.policy_digest == snapshot.candidate.candidate_sha256


@pytest.mark.asyncio
async def test_tampered_active_candidate_fails_closed(monkeypatch):
    snapshot = _snapshot()
    tampered = snapshot.model_copy(
        update={
            "candidate": snapshot.candidate.model_copy(
                update={"candidate_mac": "0" * 64}
            )
        }
    )

    class Repository:
        async def get_active_snapshot(self):
            return tampered

    monkeypatch.setattr(settings, "POLICY_REPOSITORY_REQUIRED", True)
    with pytest.raises(RuntimeError, match="integrity"):
        await load_effective_policy(Repository())


@pytest.mark.asyncio
async def test_unauthorized_governance_does_not_load_active_policy(monkeypatch):
    async def must_not_load():
        raise AssertionError("active policy must not load")

    monkeypatch.setattr("app.graph.nodes.governance.load_effective_policy", must_not_load)
    result = await governance_node(
        {
            "user_context": UserContext(
                user_id="u1",
                roles=["faculty"],
                department="Physics",
                is_authorized=False,
            ),
            "risk_level": "Low",
            "retrieval_constraints": RetrievalConstraints(),
        }
    )
    assert result["governance_metadata"].is_compliant is False
    assert result["user_context"].access_scope is None
