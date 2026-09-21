"""Shared evidence thresholds used by Planner and Critic."""

from __future__ import annotations

from types import MappingProxyType

from app.core.types import RiskLevel


MIN_EVIDENCE_BY_RISK = MappingProxyType(
    {
        "Low": 1,
        "Medium": 1,
        "High": 2,
        "Critical": 3,
    }
)


def minimum_evidence_for_risk(risk_level: RiskLevel) -> int:
    """Return the minimum number of independent documents required by risk."""
    return MIN_EVIDENCE_BY_RISK[risk_level]
