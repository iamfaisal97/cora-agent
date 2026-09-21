from uuid import uuid4

import pytest

from app.core.config import settings
from app.observability.audit.models import AuditActorReference
from app.policies.crypto import candidate_digest, candidate_mac
from app.policies.models import (
    PolicyActivation,
    PolicyAdminPrincipal,
    PolicyReview,
    PolicyRuleCandidate,
    PolicyRules,
    RolePolicyRule,
    utc_now,
)
from app.policies.service import PolicyControlPlane, PolicyLifecycleError


@pytest.fixture(autouse=True)
def _disable_live_policy_tracing(monkeypatch):
    monkeypatch.setattr(settings, "LANGFUSE_TRACING_ENABLED", False)


def _actor(value: str, actor_type: str = "user") -> AuditActorReference:
    return AuditActorReference(actor_type=actor_type, actor_id_hmac=value * 64)


def _principal(value: str, role: str) -> PolicyAdminPrincipal:
    return PolicyAdminPrincipal(
        actor=_actor(value), roles=(role,), is_authorized=True
    )


def _candidate(*, conflicts=()) -> PolicyRuleCandidate:
    base = {
        "schema_version": "cora.policy-candidate.v1",
        "candidate_id": uuid4(),
        "source_document_ids": (uuid4(),),
        "created_by": _actor("a"),
        "created_at": utc_now(),
        "model_name": "test-model",
        "prompt_version": "test-v1",
        "rules": PolicyRules(
            roles={
                "faculty": RolePolicyRule(
                    department_scope="own", max_sensitivity="internal"
                )
            },
            default=RolePolicyRule(
                department_scope="own", max_sensitivity="public"
            ),
        ),
        "conflicts": conflicts,
    }
    return PolicyRuleCandidate(
        **base,
        candidate_sha256=candidate_digest(base),
        key_id=settings.POLICY_HMAC_KEY_ID,
        candidate_mac=candidate_mac(base),
    )


class _Repository:
    def __init__(self, candidate: PolicyRuleCandidate):
        self.candidate = candidate
        self.review = None
        self.activated = False

    async def get_candidate(self, candidate_id):
        assert candidate_id == self.candidate.candidate_id
        return self.candidate

    async def store_review(self, review):
        self.review = review

    async def get_review(self, candidate_id):
        assert candidate_id == self.candidate.candidate_id
        return self.review

    async def activate(self, candidate, review, actor):
        self.activated = True
        return PolicyActivation(
            activation_id=uuid4(),
            sequence_number=1,
            candidate_id=candidate.candidate_id,
            activated_by=actor,
            activated_at=utc_now(),
        )


@pytest.mark.asyncio
async def test_candidate_creator_cannot_self_approve():
    candidate = _candidate()
    service = PolicyControlPlane(_Repository(candidate))

    with pytest.raises(PolicyLifecycleError, match="own candidate"):
        await service.review_candidate(
            principal=_principal("a", "policy_reviewer"),
            trace_id="policy-trace",
            candidate_id=candidate.candidate_id,
            decision="approved",
            reason="self approval",
        )


@pytest.mark.asyncio
async def test_activation_requires_independent_reviewer_and_admin(monkeypatch):
    candidate = _candidate()
    repository = _Repository(candidate)
    service = PolicyControlPlane(repository)
    monkeypatch.setattr(settings, "AUDIT_PERSISTENCE_REQUIRED", False)

    review = await service.review_candidate(
        principal=_principal("b", "policy_reviewer"),
        trace_id="policy-trace",
        candidate_id=candidate.candidate_id,
        decision="approved",
        reason="source citations checked",
    )
    activation = await service.activate_candidate(
        principal=_principal("c", "policy_admin"),
        trace_id="policy-trace",
        candidate_id=candidate.candidate_id,
    )

    assert review.decision == "approved"
    assert activation.candidate_id == candidate.candidate_id
    assert repository.activated is True


@pytest.mark.asyncio
async def test_required_audit_failure_prevents_activation(monkeypatch):
    candidate = _candidate()
    repository = _Repository(candidate)
    repository.review = PolicyReview(
        review_id=uuid4(),
        candidate_id=candidate.candidate_id,
        reviewer=_actor("b", "reviewer"),
        decision="approved",
        reason="checked",
        reviewed_at=utc_now(),
    )
    service = PolicyControlPlane(repository)
    monkeypatch.setattr(settings, "AUDIT_PERSISTENCE_REQUIRED", True)

    async def fail(**kwargs):
        raise RuntimeError("audit unavailable")

    monkeypatch.setattr("app.policies.service.append_policy_event", fail)
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await service.activate_candidate(
            principal=_principal("c", "policy_admin"),
            trace_id="policy-trace",
            candidate_id=candidate.candidate_id,
        )
    assert repository.activated is False


@pytest.mark.asyncio
async def test_unauthorized_policy_principal_is_rejected_before_repository_use():
    candidate = _candidate()
    repository = _Repository(candidate)
    service = PolicyControlPlane(repository)
    principal = PolicyAdminPrincipal(
        actor=_actor("d"), roles=("policy_reviewer",), is_authorized=False
    )

    with pytest.raises(PermissionError, match="authorization"):
        await service.review_candidate(
            principal=principal,
            trace_id="policy-trace",
            candidate_id=candidate.candidate_id,
            decision="approved",
            reason="should not run",
        )
