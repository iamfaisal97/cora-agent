"""LangChain tools exposing deterministic, read-only retrieval operations."""

from __future__ import annotations

from types import MappingProxyType
from typing import Annotated, Any

from langchain_core.tools import InjectedToolArg, tool

from app.retrieval.hybrid import hybrid_search
from app.retrieval.models import (
    GovernedRetrievalRequest,
    GovernedRetrievalScope,
    RetrievalToolInput,
)
from app.retrieval.registry import SUPPORTED_RETRIEVAL_TOOLS
from app.retrieval.semantic import semantic_search
from app.retrieval.structured import structured_search


def _serialize(records: list[Any]) -> list[dict[str, Any]]:
    return [record.model_dump(mode="json", exclude={"embedding"}) for record in records]


def _governed_request(
    request: RetrievalToolInput,
    governed_scope: GovernedRetrievalScope,
) -> GovernedRetrievalRequest:
    """Combine agent-visible filters with hidden Governance-minted scope."""
    validated_scope = GovernedRetrievalScope.model_validate(governed_scope)
    return GovernedRetrievalRequest(
        **request.model_dump(),
        **validated_scope.model_dump(),
    )


@tool
async def search_contracts(
    request: RetrievalToolInput,
    governed_scope: Annotated[GovernedRetrievalScope, InjectedToolArg],
) -> list[dict[str, Any]]:
    """Search contract clauses using exact database fields and JSONB metadata."""
    return _serialize(await structured_search(_governed_request(request, governed_scope)))


@tool
async def semantic_clause_search(
    request: RetrievalToolInput,
    governed_scope: Annotated[GovernedRetrievalScope, InjectedToolArg],
) -> list[dict[str, Any]]:
    """Search semantically similar, authorized contract clauses by query text."""
    return _serialize(await semantic_search(_governed_request(request, governed_scope)))


@tool
async def hybrid_clause_search(
    request: RetrievalToolInput,
    governed_scope: Annotated[GovernedRetrievalScope, InjectedToolArg],
) -> list[dict[str, Any]]:
    """Fuse governed lexical and semantic contract-clause search results."""
    return _serialize(await hybrid_search(_governed_request(request, governed_scope)))


PUBLIC_RETRIEVAL_TOOLS = (
    search_contracts,
    semantic_clause_search,
    hybrid_clause_search,
)
PUBLIC_RETRIEVAL_TOOL_BY_NAME = MappingProxyType(
    {retrieval_tool.name: retrieval_tool for retrieval_tool in PUBLIC_RETRIEVAL_TOOLS}
)

if frozenset(PUBLIC_RETRIEVAL_TOOL_BY_NAME) != SUPPORTED_RETRIEVAL_TOOLS:
    raise RuntimeError("Public retrieval tools do not match the retrieval registry")










































