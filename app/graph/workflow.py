"""
CORA LangGraph Workflow — graph compilation and edge definitions.

Current pipeline (conditional after Governance and Critic):

    START -> planner
                  |-- failed -> governance_rejection -> END
                  `-- ready -> governance
                            |-- approved -> retrieval -> evidence -> writer -> critic
                            |                                      |-- approve/block -> finalizer -> END
                            |                                      |-- revise -> writer
                            |                                      |-- retrieve_more -> planner
                            |                                      `-- escalate -> human_review -> END
                            `-- rejected -> governance_rejection -> END

The Planner proposes intent, risk, and retrieval constraints. Governance
resolves the user's access scope and narrows/rejects those constraints before
retrieval. Rejected requests terminate with a deterministic, data-free response.
Evidence Assembly creates the sole Writer-facing evidence boundary, and Writer
produces an evidence-grounded draft. Critic verifies every Writer result and is
the sole authority for corrective routing. Only terminal nodes set
``final_response``; Writer never does.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Literal, Mapping, Any

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from app.core.config import settings
from app.graph.nodes.contextualizer import contextualizer_node
from app.graph.nodes.critic import critic_node
from app.graph.nodes.evidence import evidence_node
from app.graph.nodes.finalizer import finalizer_node
from app.graph.nodes.governance import governance_node
from app.graph.nodes.governance_rejection import governance_rejection_node
from app.graph.nodes.human_review import human_review_node
from app.graph.nodes.planner import planner_node
from app.graph.nodes.writer import writer_node
from app.graph.state import (
    CriticVerdict,
    GovernanceMetadata,
    GraphState,
    PlanningMetadata,
    UserContext,
)
from app.retrieval.node import retrieval_node
from app.observability.content_views import node_input_view, node_output_view
from app.observability.tracing import (
    annotate_current_observation,
    observed_operation,
    trace_metadata,
    workflow_trace,
)
from app.observability.audit.workflow import (
    invoke_with_authoritative_audit,
    require_workflow_audit_session,
)
from app.application.events import (
    WorkflowEventSink,
    bind_workflow_event_sink,
    emit_workflow_event,
    reset_workflow_event_sink,
)


GovernanceRoute = Literal["retrieval", "governance_rejection"]
PlanningRoute = Literal["governance", "governance_rejection"]
CriticRoute = Literal[
    "finalizer",
    "writer",
    "planner",
    "human_review",
]
NodeCallable = Callable[[GraphState], Awaitable[Mapping[str, Any]]]
_NODE_TELEMETRY_COMPONENT = {
    "contextualizer": "contextualizer",
    "planner": "planner",
    "governance": "governance",
    "governance_rejection": "governance",
    "retrieval": "retrieval",
    "evidence": "evidence",
    "writer": "writer",
    "critic": "critic",
    "finalizer": "finalizer",
    "human_review": "human_review",
}


def _completion_details(
    node_name: str, result: Mapping[str, Any]
) -> dict[str, object]:
    """Content-free progress counts for the UI's reasoning trail.

    Only integers leave the graph here: never clause text, names or queries.
    """
    if node_name != "retrieval":
        return {}
    records = [
        *(result.get("retrieved_clauses") or []),
        *(result.get("retrieved_upload_chunks") or []),
    ]
    return {
        "passages": len(records),
        "documents": len({str(record.document_id) for record in records}),
    }


def _audited_node(node_name: str, node: NodeCallable) -> NodeCallable:
    """Persist each node delta before LangGraph can follow its outgoing edge."""

    async def execute(state: GraphState) -> Mapping[str, Any]:
        session = require_workflow_audit_session()
        await emit_workflow_event(
            "node_started", node_name=node_name, status="started"
        )
        component = _NODE_TELEMETRY_COMPONENT[node_name]
        with observed_operation(
            f"execute-{node_name}-node",
            "agent",
            input_metadata=trace_metadata(component),
            content_input=node_input_view(node_name, state),
        ) as observation:
            try:
                result = await node(state)
                if session is not None:
                    try:
                        await session.persist_node_result(node_name, state, result)
                    except Exception as exc:
                        from app.observability.audit.workflow import (
                            RequiredAuditPersistenceError,
                        )

                        raise RequiredAuditPersistenceError(
                            f"Authoritative audit failed after node {node_name}: "
                            f"{type(exc).__name__}"
                        ) from exc
                await emit_workflow_event(
                    "node_completed",
                    node_name=node_name,
                    status="succeeded",
                    safe_details=_completion_details(node_name, result),
                )
                observation.update(
                    trace_metadata(component, outcome="success"),
                    content_output=node_output_view(node_name, result),
                )
                return result
            except BaseException as exc:
                observation.update(
                    trace_metadata(
                        component,
                        outcome="failed",
                        error_type=type(exc).__name__,
                    ),
                    level="ERROR",
                    status_code="node_failed",
                )
                raise

    return execute


def route_after_planner(state: GraphState) -> PlanningRoute:
    """Reject missing, malformed, or explicitly failed planning outcomes."""
    try:
        planning = PlanningMetadata.model_validate(state.get("planning_metadata"))
        if planning.status == "ready":
            return "governance"
    except (ValidationError, AttributeError, TypeError):
        return "governance_rejection"
    return "governance_rejection"


def route_after_governance(state: GraphState) -> GovernanceRoute:
    """Continue only when every authorization and Governance gate is satisfied."""
    try:
        user_context = UserContext.model_validate(state.get("user_context"))
        governance = GovernanceMetadata.model_validate(
            state.get("governance_metadata")
        )
        if (
            user_context.is_authorized
            and user_context.access_scope is not None
            and governance.is_compliant
        ):
            return "retrieval"
    except (ValidationError, AttributeError, TypeError):
        return "governance_rejection"
    return "governance_rejection"


def route_after_critic(state: GraphState) -> CriticRoute:
    """Map a validated Critic decision to the only permitted next node."""
    try:
        verdict = CriticVerdict.model_validate(state.get("critic_verdict"))
        return {
            "approve": "finalizer",
            "revise": "writer",
            "retrieve_more": "planner",
            "block": "finalizer",
            "escalate": "human_review",
        }.get(verdict.decision, "human_review")
    except (ValidationError, AttributeError, TypeError):
        return "human_review"


async def _route_after_governance_async(state: GraphState) -> GovernanceRoute:
    """Async graph adapter that avoids executor-backed routing tasks."""
    route = route_after_governance(state)
    annotate_current_observation(
        trace_metadata("routing", route=route),
        level="WARNING" if route == "governance_rejection" else None,
        status_code=(
            "governance_rejected" if route == "governance_rejection" else None
        ),
    )
    session = require_workflow_audit_session()
    if session is not None:
        try:
            await session.persist_route("governance", route, state)
        except Exception as exc:
            from app.observability.audit.workflow import RequiredAuditPersistenceError

            raise RequiredAuditPersistenceError(
                f"Authoritative route audit failed: {type(exc).__name__}"
            ) from exc
    await emit_workflow_event(
        "route_selected",
        node_name="governance",
        status=("blocked" if route == "governance_rejection" else "succeeded"),
        safe_details={"route": route},
    )
    return route


async def _route_after_planner_async(state: GraphState) -> PlanningRoute:
    """Async graph adapter for fail-closed planning routing."""
    route = route_after_planner(state)
    annotate_current_observation(
        trace_metadata("routing", route=route),
        level="WARNING" if route == "governance_rejection" else None,
        status_code=("planning_failed" if route == "governance_rejection" else None),
    )
    session = require_workflow_audit_session()
    if session is not None:
        try:
            await session.persist_route("planner", route, state)
        except Exception as exc:
            from app.observability.audit.workflow import RequiredAuditPersistenceError

            raise RequiredAuditPersistenceError(
                f"Authoritative route audit failed: {type(exc).__name__}"
            ) from exc
    await emit_workflow_event(
        "route_selected",
        node_name="planner",
        status=("blocked" if route == "governance_rejection" else "succeeded"),
        safe_details={"route": route},
    )
    return route


async def _route_after_critic_async(state: GraphState) -> CriticRoute:
    """Async graph adapter that avoids executor-backed routing tasks."""
    route = route_after_critic(state)
    correction_count = state.get("revision_count", 0)
    exhausted = (
        isinstance(correction_count, int)
        and correction_count >= settings.CRITIC_MAX_REVISIONS
        and route == "human_review"
    )
    annotate_current_observation(
        trace_metadata(
            "routing",
            route=route,
            correction_count=correction_count,
            correction_limit=settings.CRITIC_MAX_REVISIONS,
            correction_limit_exhausted=exhausted,
        ),
        level="WARNING" if route != "finalizer" else None,
        status_code=(
            "correction_limit_exhausted"
            if exhausted
            else "corrective_route" if route in {"writer", "planner"} else None
        ),
    )
    session = require_workflow_audit_session()
    if session is not None:
        try:
            await session.persist_route("critic", route, state)
        except Exception as exc:
            from app.observability.audit.workflow import RequiredAuditPersistenceError

            raise RequiredAuditPersistenceError(
                f"Authoritative route audit failed: {type(exc).__name__}"
            ) from exc
    await emit_workflow_event(
        "route_selected",
        node_name="critic",
        status=("succeeded" if route == "finalizer" else "blocked"),
        safe_details={"route": route},
    )
    return route


def build_workflow() -> StateGraph:
    """Construct (but do not compile) the CORA StateGraph."""
    workflow = StateGraph(GraphState)

    workflow.add_node(
        "contextualizer", _audited_node("contextualizer", contextualizer_node)
    )
    workflow.add_node("planner", _audited_node("planner", planner_node))
    workflow.add_node("governance", _audited_node("governance", governance_node))
    workflow.add_node(
        "governance_rejection",
        _audited_node("governance_rejection", governance_rejection_node),
    )
    workflow.add_node("retrieval", _audited_node("retrieval", retrieval_node))
    workflow.add_node("evidence", _audited_node("evidence", evidence_node))
    workflow.add_node("writer", _audited_node("writer", writer_node))
    workflow.add_node("critic", _audited_node("critic", critic_node))
    workflow.add_node("finalizer", _audited_node("finalizer", finalizer_node))
    workflow.add_node(
        "human_review", _audited_node("human_review", human_review_node)
    )

    workflow.add_edge(START, "contextualizer")
    workflow.add_edge("contextualizer", "planner")
    workflow.add_conditional_edges(
        "planner",
        _route_after_planner_async,
        {
            "governance": "governance",
            "governance_rejection": "governance_rejection",
        },
    )
    workflow.add_conditional_edges(
        "governance",
        _route_after_governance_async,
        {
            "retrieval": "retrieval",
            "governance_rejection": "governance_rejection",
        },
    )
    workflow.add_edge("governance_rejection", END)
    workflow.add_edge("retrieval", "evidence")
    workflow.add_edge("evidence", "writer")
    workflow.add_edge("writer", "critic")
    workflow.add_conditional_edges(
        "critic",
        _route_after_critic_async,
        {
            "finalizer": "finalizer",
            "writer": "writer",
            "planner": "planner",
            "human_review": "human_review",
        },
    )
    workflow.add_edge("finalizer", END)
    workflow.add_edge("human_review", END)

    return workflow


# Compiled graph, ready to `.ainvoke(initial_state)`.
compiled_graph = build_workflow().compile()


async def invoke_workflow(
    initial_state: Mapping[str, Any],
    *,
    event_sink: WorkflowEventSink | None = None,
) -> dict[str, Any]:
    """Invoke the graph through the canonical privacy-preserving trace boundary."""
    token = bind_workflow_event_sink(event_sink)
    try:
        with workflow_trace(initial_state) as trace:
            async def invoke_graph() -> dict[str, Any]:
                return await compiled_graph.ainvoke(
                    dict(initial_state),
                    config=trace.graph_config if trace is not None else None,
                )

            result = await invoke_with_authoritative_audit(
                initial_state,
                invoke_graph,
            )
            if trace is not None:
                trace.set_output(result)
            return result
    finally:
        reset_workflow_event_sink(token)
