"""Immutable retrieval capability registry shared across graph boundaries.

Only governed, data-only operations belong in this registry.  Obligation
extraction is a Writer capability, and audit export belongs to Layer 9.
Document-specific lookup is already represented by ``search_contracts`` with
its ``document_ids`` business filter, so a second ``get_contract_details``
tool is intentionally not part of the public contract.
"""

from types import MappingProxyType
from typing import Literal, TypeAlias


RetrievalStrategy: TypeAlias = Literal["sql", "rag", "hybrid"]
RetrievalToolName: TypeAlias = Literal[
    "search_contracts",
    "semantic_clause_search",
    "hybrid_clause_search",
]

PUBLIC_RETRIEVAL_TOOL_NAMES: tuple[RetrievalToolName, ...] = (
    "search_contracts",
    "semantic_clause_search",
    "hybrid_clause_search",
)
SUPPORTED_RETRIEVAL_TOOLS = frozenset(PUBLIC_RETRIEVAL_TOOL_NAMES)

STRATEGY_TO_TOOLS = MappingProxyType(
    {
        "sql": ("search_contracts",),
        "rag": ("semantic_clause_search",),
        "hybrid": ("hybrid_clause_search",),
    }
)


def tools_for_strategy(strategy: RetrievalStrategy) -> tuple[RetrievalToolName, ...]:
    """Return the immutable public tool plan for one retrieval strategy."""
    tools = STRATEGY_TO_TOOLS[strategy]
    if not tools or not set(tools).issubset(SUPPORTED_RETRIEVAL_TOOLS):
        raise RuntimeError(f"Invalid retrieval registry entry for strategy {strategy!r}")
    return tools
