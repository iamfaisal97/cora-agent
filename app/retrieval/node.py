"""LangGraph retrieval node: governed search plus audit-state updates."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Awaitable, Callable, Mapping
from uuid import UUID

import asyncpg
from openai import OpenAIError
from pydantic import ValidationError

from app.graph.state import AuditRecord, ClauseMatchCount, GraphState, RetrievalConstraints
from app.observability.models import RetrievalStrategy
from app.observability.tracing import (
    annotate_current_observation,
    observed_operation,
    trace_metadata,
)
from app.retrieval.hybrid import hybrid_search
from app.retrieval.models import ContractClauseRecord, GovernedRetrievalRequest
from app.retrieval.passages import FULL_TEXT_TOOL, full_text_search
from app.retrieval.registry import SUPPORTED_RETRIEVAL_TOOLS
from app.retrieval.semantic import semantic_search
from app.retrieval.structured import (
    count_matching_documents,
    is_corpus_wide_category_request,
    structured_search,
)
from app.observability.content_views import records_view
from app.retrieval.telemetry import (
    retrieval_failure_metadata,
    retrieval_input_metadata,
    retrieval_request_view,
    retrieval_result_metadata,
)
from app.documents.models import UploadedDocumentContext
from app.documents.retrieval import hybrid_document_search


logger = logging.getLogger(__name__)

RetrievalOperation = Callable[
    [GovernedRetrievalRequest],
    Awaitable[list[ContractClauseRecord]],
]


async def _run_structured_search(
    request: GovernedRetrievalRequest,
) -> list[ContractClauseRecord]:
    return await structured_search(request)


async def _run_semantic_search(
    request: GovernedRetrievalRequest,
) -> list[ContractClauseRecord]:
    return await semantic_search(request)


async def _run_hybrid_search(
    request: GovernedRetrievalRequest,
) -> list[ContractClauseRecord]:
    return await hybrid_search(request)


_RETRIEVAL_DISPATCH: Mapping[str, RetrievalOperation] = MappingProxyType(
    {
        "search_contracts": _run_structured_search,
        "semantic_clause_search": _run_semantic_search,
        "hybrid_clause_search": _run_hybrid_search,
    }
)

if frozenset(_RETRIEVAL_DISPATCH) != SUPPORTED_RETRIEVAL_TOOLS:
    raise RuntimeError("Retrieval dispatch does not match the retrieval registry")

_TOOL_STRATEGY: Mapping[str, RetrievalStrategy] = MappingProxyType(
    {
        "search_contracts": "sql",
        "semantic_clause_search": "rag",
        "hybrid_clause_search": "hybrid",
    }
)


def _request_from_state(state: GraphState) -> GovernedRetrievalRequest:
    constraints = state.get("retrieval_constraints") or RetrievalConstraints()
    access_scope = state["user_context"].access_scope
    if access_scope is None:
        raise RuntimeError("Governance-resolved access scope is required")
    return GovernedRetrievalRequest(
        query=state.get("active_retrieval_query") or state["user_query"],
        clause_types=constraints.clause_types,
        vendors=constraints.vendors,
        document_ids=constraints.document_ids,
        expiring_before=constraints.expiring_before,
        allowed_departments=constraints.departments,
        max_sensitivity=access_scope.max_sensitivity,
        limit=10,
    )


def _interleave(
    first: list[ContractClauseRecord], second: list[ContractClauseRecord]
) -> list[ContractClauseRecord]:
    merged: list[ContractClauseRecord] = []
    for index in range(max(len(first), len(second))):
        merged.extend(first[index : index + 1])
        merged.extend(second[index : index + 1])
    return merged


def _deduplicate(records: list[ContractClauseRecord]) -> list[ContractClauseRecord]:
    unique: dict[int, ContractClauseRecord] = {}
    for record in records:
        unique.setdefault(record.id, record)
    return list(unique.values())


async def _retrieval_node_impl(state: GraphState) -> dict:
    """Execute only Planner-selected, Governance-approved retrieval operations."""
    user_context = state["user_context"]
    access_scope = user_context.access_scope
    if not user_context.is_authorized or access_scope is None:
        annotate_current_observation(
            trace_metadata(
                "retrieval",
                outcome="blocked",
                failure_code="authorization_missing",
                authorized=bool(user_context.is_authorized),
                result_count=0,
            ),
            level="WARNING",
            status_code="authorization_missing",
        )
        return {
            "retrieved_clauses": [],
            "retrieved_upload_chunks": [],
            "audit_trace": [AuditRecord(
                node_name="retrieval",
                action="Retrieval skipped: missing authorization or resolved access scope",
                policy_decisions=[],
                timestamp=datetime.now(timezone.utc).isoformat(),
            )],
        }

    governance = state.get("governance_metadata")
    if governance is None or not governance.is_compliant:
        reason = governance.rejection_reason if governance else "governance was not evaluated"
        annotate_current_observation(
            trace_metadata(
                "retrieval",
                outcome="rejected",
                failure_code="governance_rejected",
                authorized=True,
                governance_compliant=False,
                result_count=0,
            ),
            level="WARNING",
            status_code="governance_rejected",
        )
        return {
            "retrieved_clauses": [],
            "retrieved_upload_chunks": [],
            "audit_trace": [
                AuditRecord(
                    node_name="retrieval",
                    action=f"Retrieval skipped: {reason}",
                    policy_decisions=[],
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            ],
        }

    constraints = state.get("retrieval_constraints") or RetrievalConstraints()
    records: list[ContractClauseRecord] = []
    upload_records = []
    invoked_tools: list[str] = []
    vendor_relaxed = False
    match_count: ClauseMatchCount | None = None
    full_text_reason: str | None = None
    passage_count = 0

    if not constraints.selected_tools:
        annotate_current_observation(
            trace_metadata(
                "retrieval",
                outcome="failed",
                failure_code="retrieval_plan_invalid",
                result_count=0,
            ),
            level="ERROR",
            status_code="retrieval_plan_invalid",
        )
        return {
            "retrieved_clauses": [],
            "retrieved_upload_chunks": [],
            "audit_trace": [
                AuditRecord(
                    node_name="retrieval",
                    action="Retrieval failed",
                    policy_decisions=[
                        "Malformed retrieval plan: selected_tools cannot be empty"
                    ],
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            ],
        }

    unsupported_tools = sorted(
        set(constraints.selected_tools) - SUPPORTED_RETRIEVAL_TOOLS
    )
    if unsupported_tools:
        annotate_current_observation(
            trace_metadata(
                "retrieval",
                outcome="failed",
                failure_code="retrieval_plan_invalid",
                result_count=0,
            ),
            level="ERROR",
            status_code="retrieval_plan_invalid",
        )
        return {
            "retrieved_clauses": [],
            "retrieved_upload_chunks": [],
            "audit_trace": [
                AuditRecord(
                    node_name="retrieval",
                    action="Retrieval failed",
                    policy_decisions=[
                        f"Unsupported retrieval tool(s): {unsupported_tools}"
                    ],
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            ],
        }

    try:
        request = _request_from_state(state)
        # A question about the attached PDF alone searches only that PDF. The
        # flag is honoured only when an upload is actually bound, so it can
        # never silently empty an ordinary contract-database question.
        search_contracts = (
            constraints.search_institutional_contracts
            or state.get("uploaded_document") is None
        )
        for tool_name in constraints.selected_tools if search_contracts else ():
            invoked_tools.append(tool_name)
            strategy = _TOOL_STRATEGY[tool_name]
            with observed_operation(
                tool_name,
                "tool",
                input_metadata=retrieval_input_metadata(
                    request,
                    strategy=strategy,
                    selected_tools=(tool_name,),
                ),
                content_input=retrieval_request_view(request),
            ) as observation:
                try:
                    tool_records = await _RETRIEVAL_DISPATCH[tool_name](request)
                except Exception as exc:
                    observation.update(
                        retrieval_failure_metadata(exc, strategy=strategy),
                        level="ERROR",
                        status_code="retrieval_failed",
                    )
                    raise
                tool_result = retrieval_result_metadata(
                    tool_records,
                    strategy=strategy,
                ).model_copy(update={"selected_tools": (tool_name,)})
                observation.update(tool_result, content_output={"records": records_view(tool_records)})
                records.extend(tool_records)
        if (
            search_contracts
            and "search_contracts" in constraints.selected_tools
            and is_corpus_wide_category_request(request)
        ):
            # "Which contracts have X?" can match far more contracts than an
            # answer shows; count them under the same governed filters. The
            # count is presentation only: if it fails, the answer omits it.
            try:
                match_count = ClauseMatchCount(
                    clause_types=tuple(request.clause_types),
                    documents=await count_matching_documents(request),
                )
            except Exception:
                logger.warning("Clause match count unavailable", exc_info=True)
                match_count = None
        if not records and request.document_ids and request.vendors and search_contracts:
            # A follow-up pinned to the previous answer's documents can also
            # name their parties; a name spelled differently from the stored
            # parties text then matched nothing. The pinned documents already
            # bound the scope, so retry within them without the name filter.
            vendor_relaxed = True
            request = request.model_copy(update={"vendors": []})
            for tool_name in constraints.selected_tools:
                records.extend(await _RETRIEVAL_DISPATCH[tool_name](request))
        if search_contracts and (constraints.search_full_text or not records):
            # Labelled clauses come first. Full contract text is added when the
            # question is not about a labelled category, or when the clauses
            # held nothing (CUAD labels only ~13 passages per contract).
            full_text_reason = (
                "question is not about a labelled clause category"
                if constraints.search_full_text
                else "no labelled clause matched"
            )
            invoked_tools.append(FULL_TEXT_TOOL)
            with observed_operation(
                FULL_TEXT_TOOL,
                "tool",
                input_metadata=retrieval_input_metadata(
                    request,
                    strategy="hybrid",
                    selected_tools=(FULL_TEXT_TOOL,),
                ),
                content_input=retrieval_request_view(request),
            ) as observation:
                try:
                    passages = await full_text_search(request)
                except Exception as exc:
                    observation.update(
                        retrieval_failure_metadata(exc, strategy="hybrid"),
                        level="ERROR",
                        status_code="retrieval_failed",
                    )
                    raise
                observation.update(
                    retrieval_result_metadata(passages, strategy="hybrid").model_copy(
                        update={"selected_tools": (FULL_TEXT_TOOL,)}
                    ),
                    content_output={"records": records_view(passages)},
                )
            passage_count = len(passages)
            # Alternate clause, passage, clause, ... so neither source is
            # buried: the Writer weighs the first items most.
            records = _interleave(records, passages)
        raw_upload = state.get("uploaded_document")
        if raw_upload is not None:
            upload_context = (
                raw_upload
                if isinstance(raw_upload, UploadedDocumentContext)
                else UploadedDocumentContext.model_validate(raw_upload)
            )
            if upload_context.trace_id != UUID(state["trace_id"]):
                raise RuntimeError("Uploaded document trace binding is invalid")
            if upload_context.owner_user_id != UUID(user_context.user_id):
                raise RuntimeError("Uploaded document owner binding is invalid")
            upload_records = await hybrid_document_search(
                upload_context,
                state.get("active_retrieval_query") or state["user_query"],
            )
    except (
        asyncpg.PostgresError,
        OpenAIError,
        ValidationError,
        TimeoutError,
        RuntimeError,
        OSError,
    ) as exc:
        logger.exception("Governed retrieval failed")
        annotate_current_observation(
            trace_metadata(
                "retrieval",
                outcome="failed",
                failure_code="retrieval_failed",
                error_type=type(exc).__name__,
                selected_tools=tuple(invoked_tools),
                result_count=0,
            ),
            level="ERROR",
            status_code="retrieval_failed",
        )
        return {
            "retrieved_clauses": [],
            "retrieved_upload_chunks": [],
            "retrieval_failed": True,
            "audit_trace": [AuditRecord(
                node_name="retrieval",
                action="Retrieval failed",
                tools_invoked=invoked_tools,
                policy_decisions=[f"{type(exc).__name__}: {exc}"],
                timestamp=datetime.now(timezone.utc).isoformat(),
            )],
        }

    candidate_count = len(records)
    records = _deduplicate(records)
    annotate_current_observation(
        trace_metadata(
            "retrieval",
            outcome="success",
            selected_tools=tuple(invoked_tools),
            candidate_count=candidate_count,
            result_count=len(records),
            deduplicated_count=candidate_count - len(records),
            unique_document_count=len({record.document_id for record in records}),
        )
    )
    return {
        "retrieved_clauses": records,
        "retrieved_upload_chunks": upload_records,
        "retrieval_failed": False,
        "clause_match_count": match_count,
        "audit_trace": [
            AuditRecord(
                node_name="retrieval",
                action=f"Retrieved {len(records)} authorized clause record(s)",
                tools_invoked=invoked_tools,
                records_accessed=[record.document_id for record in records],
                policy_decisions=[
                    "Applied Governance-resolved department and sensitivity constraints.",
                    *(
                        []
                        if search_contracts
                        else ["Contract database not searched: question concerns the attached document only."]
                    ),
                    f"Retrieved {len(upload_records)} owner-bound upload chunk(s).",
                    *(
                        [
                            f"Searched full contract text ({full_text_reason}): "
                            f"{passage_count} passage(s)."
                        ]
                        if full_text_reason
                        else []
                    ),
                    *(
                        [
                            "Vendor filter matched none of the previous answer's "
                            "documents; retried within those documents without it."
                        ]
                        if vendor_relaxed
                        else []
                    ),
                    *(
                        [
                            "Restricted to the previous answer's documents: "
                            f"{len(request.document_ids)}"
                        ]
                        if request.document_ids
                        else []
                    ),
                    *(
                        [f"Applied vendor filter: {request.vendors}"]
                        if request.vendors
                        else []
                    ),
                    *(
                        [
                            f"Counted {match_count.documents} contract(s) in scope "
                            f"with clause type(s) {list(match_count.clause_types)}."
                        ]
                        if match_count is not None
                        else []
                    ),
                    *(
                        [
                            "Applied expiration cutoff: "
                            f"{request.expiring_before}"
                        ]
                        if request.expiring_before
                        else []
                    ),
                ],
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        ],
    }


async def retrieval_node(state: GraphState) -> dict:
    """Fail closed and audit every malformed or unexpected retrieval failure."""
    try:
        return await _retrieval_node_impl(state)
    except Exception as exc:
        logger.exception("Unexpected governed retrieval failure")
        annotate_current_observation(
            trace_metadata(
                "retrieval",
                outcome="failed",
                failure_code="retrieval_failed",
                error_type=type(exc).__name__,
                result_count=0,
            ),
            level="ERROR",
            status_code="retrieval_failed",
        )
        return {
            "retrieved_clauses": [],
            "retrieved_upload_chunks": [],
            "retrieval_failed": True,
            "audit_trace": [
                AuditRecord(
                    node_name="retrieval",
                    action="Retrieval failed closed",
                    tools_invoked=[],
                    records_accessed=[],
                    policy_decisions=[f"{type(exc).__name__}: {exc}"],
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            ],
        }
