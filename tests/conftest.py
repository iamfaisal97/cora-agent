"""Deterministic process-wide defaults for the isolated test suite."""

from __future__ import annotations

import pytest

from app.core.config import settings


@pytest.fixture(autouse=True)
def _isolate_planner_mode_from_developer_environment(monkeypatch):
    """Unit tests never inherit live Planner mode from the developer ``.env``."""
    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", True)
