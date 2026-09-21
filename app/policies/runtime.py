"""Fail-closed loading of the immutable policy used by Governance."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.core.config import settings
from app.policies.crypto import policy_digest, verify_candidate
from app.policies.models import PolicyRules
from app.policies.repository import PolicyRepository, policy_repository


class EffectivePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["repository", "yaml_bootstrap"]
    rules: PolicyRules
    policy_digest: str
    activation_id: str | None = None
    key_id: str | None = None


async def load_effective_policy(
    repository: PolicyRepository = policy_repository,
) -> EffectivePolicy:
    if settings.POLICY_REPOSITORY_REQUIRED:
        snapshot = await repository.get_active_snapshot()
        payload = snapshot.candidate.model_dump(mode="json")
        if not verify_candidate(payload):
            raise RuntimeError("Active policy candidate failed integrity verification")
        return EffectivePolicy(
            source="repository",
            rules=snapshot.candidate.rules,
            policy_digest=snapshot.candidate.candidate_sha256,
            activation_id=str(snapshot.activation.activation_id),
            key_id=snapshot.candidate.key_id,
        )

    if not settings.POLICY_ALLOW_YAML_FALLBACK:
        raise RuntimeError("No active policy repository is required and YAML fallback is disabled")

    # Local import preserves the explicit one-way runtime dependency and keeps
    # the legacy bootstrap loader available for development and recovery only.
    from app.governance.policy_engine import load_policies, policy_rules_from_mapping

    rules = policy_rules_from_mapping(load_policies())
    return EffectivePolicy(
        source="yaml_bootstrap",
        rules=rules,
        policy_digest=policy_digest(rules),
    )

