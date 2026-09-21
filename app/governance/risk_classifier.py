import re

from app.core.types import RiskLevel
from app.graph.state import UserContext

# Bulk / export operations — the doc's canonical Critical tier (arch.md risk table).
_CRITICAL_KEYWORDS = ("export", "bulk", "dump", "download all")
# Broad or sensitive-scope requests.
_HIGH_KEYWORDS = ("all", "every", "sensitive", "hr", "salary")
# Narrow, deterministic lookups.
_LOW_KEYWORDS = ("when", "expire", "expiration", "expires")


def _matches(query: str, keywords: tuple[str, ...]) -> bool:
    """Word-boundary match, not substring — avoids 'all' matching inside 'recall'."""
    return any(re.search(rf"\b{re.escape(keyword)}\b", query) for keyword in keywords)


def classify_risk(user_query: str, user_context: UserContext) -> RiskLevel:
    query_lower = user_query.lower()

    if _matches(query_lower, _CRITICAL_KEYWORDS):
        return "Critical"

    if _matches(query_lower, _HIGH_KEYWORDS):
        return "High"

    if _matches(query_lower, _LOW_KEYWORDS):
        return "Low"

    return "Medium"
