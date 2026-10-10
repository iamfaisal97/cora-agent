"""Deterministic process-wide defaults for the isolated test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import settings
from app.governance.policy_engine import load_policies

_RESTRICTED_TEST_POLICY = Path(__file__).parent / "fixtures" / "restricted_policies.yaml"


@pytest.fixture(autouse=True)
def _isolate_unit_tests_from_developer_environment(monkeypatch, request):
    """Unit tests never call live Planner or telemetry services from ``.env``."""
    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", True)
    # Guest access is a deployment choice (.env); tests exercise real
    # authentication unless a test opts in explicitly.
    monkeypatch.setattr(settings, "GUEST_ACCESS_ENABLED", False)
    if request.node.get_closest_marker("langfuse_integration") is None:
        monkeypatch.setattr(settings, "LANGFUSE_TRACING_ENABLED", False)


@pytest.fixture(autouse=True)
def _pin_role_scoped_test_policy(monkeypatch):
    """Exercise Governance against a fixed role-scoped policy.

    The deployed policies.yaml is an operational choice (currently
    unrestricted). Tests pin the restricted fixture so scoping, narrowing and
    Critical-risk rejection remain covered regardless of deployment config.
    """
    monkeypatch.setattr(settings, "POLICY_CONFIG_PATH", str(_RESTRICTED_TEST_POLICY))
    load_policies.cache_clear()
    yield
    load_policies.cache_clear()


@pytest.fixture(autouse=True)
def _no_live_full_text_search(monkeypatch, request):
    """Full-contract passages live in PostgreSQL; unit tests stub them empty.

    Tests of the passage search itself patch it explicitly.
    """
    if "postgres_integration" in request.keywords or "integration" in request.node.name:
        return

    async def no_passages(_request):
        return []

    monkeypatch.setattr("app.retrieval.node.full_text_search", no_passages)
