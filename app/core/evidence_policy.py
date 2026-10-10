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


def minimum_evidence_for_context(
    risk_level: RiskLevel,
    *,
    single_uploaded_document: bool = False,
) -> int:
    """Return the source threshold for the evidence context being reviewed.

    Risk-based corroboration applies to institutional retrieval. A request to
    describe one explicitly attached document is instead bounded to that one
    owner- and trace-bound source; requiring unrelated documents would make the
    requested single-document analysis impossible.
    """
    if single_uploaded_document:
        return 1
    return minimum_evidence_for_risk(risk_level)
