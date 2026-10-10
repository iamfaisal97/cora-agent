"""Readable per-node trace content, used only when content capture is on.

Each view returns plain dictionaries of what a step received and produced
(question, filters, retrieved clauses, draft, verdict), so a trace reads like
a transcript of the workflow. ``tracing.bounded_content`` trims sizes before
export, and nothing here is ever exported in redacted mode.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_TEXT = 400


def _dump(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, Mapping):
        return {str(k): _dump(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(v) for v in value]
    return value


def _field(source: Any, name: str) -> Any:
    if isinstance(source, Mapping):
        return source.get(name)
    return getattr(source, name, None)


def records_view(records: Any) -> list[dict[str, Any]]:
    """Retrieved clause or passage rows, with a short text excerpt each."""
    view = []
    for record in records or ():
        text = _field(record, "clause_text") or _field(record, "chunk_text") or ""
        view.append(
            {
                "id": _field(record, "id") or _field(record, "chunk_id"),
                "document": _field(record, "document_name") or _field(record, "document_id"),
                "clause_type": _field(record, "clause_type"),
                "page": _field(record, "page_number"),
                "text": str(text)[:_TEXT],
            }
        )
    return view


def citations_view(packages: Any) -> list[dict[str, Any]]:
    view = []
    for package in packages or ():
        for citation in _field(package, "citations") or ():
            view.append(
                {
                    "citation_id": _field(citation, "citation_id"),
                    "document": _field(citation, "document_name"),
                    "clause_type": _field(citation, "clause_type"),
                    "text": str(_field(citation, "clause_text") or _field(citation, "chunk_text") or "")[:_TEXT],
                }
            )
    return view


def _audit_view(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"action": _field(r, "action"), "decisions": list(_field(r, "policy_decisions") or ())}
        for r in result.get("audit_trace") or ()
    ]


def node_input_view(node_name: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """What the node had to work with."""
    if node_name == "contextualizer":
        return {
            "question": state.get("user_query"),
            "history": [
                {"role": _field(t, "role"), "content": str(_field(t, "content") or "")[:_TEXT]}
                for t in state.get("conversation_history") or ()
            ],
        }
    if node_name == "planner":
        return {"question": state.get("user_query"), "focus_document_ids": list(state.get("focus_document_ids") or ())}
    if node_name == "governance":
        return {"proposed_constraints": _dump(state.get("retrieval_constraints"))}
    if node_name == "retrieval":
        return {"constraints": _dump(state.get("retrieval_constraints")), "query": state.get("active_retrieval_query") or state.get("user_query")}
    if node_name == "evidence":
        return {"retrieved_count": len(state.get("retrieved_clauses") or ()), "upload_chunk_count": len(state.get("retrieved_upload_chunks") or ())}
    if node_name == "writer":
        verdict = state.get("critic_verdict")
        return {
            "question": state.get("user_query"),
            "evidence": citations_view(state.get("evidence_packages")),
            "revision_feedback": _dump(verdict) if verdict is not None else None,
        }
    if node_name == "critic":
        writer = state.get("writer_metadata")
        return {"draft": state.get("draft_response"), "claims": _dump(_field(writer, "claims")) if writer is not None else None}
    return {"question": state.get("user_query")}


def node_output_view(node_name: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """What the node produced."""
    view: dict[str, Any] = {}
    if node_name == "contextualizer":
        view = {"standalone_question": result.get("user_query"), "focus_document_ids": list(result.get("focus_document_ids") or ())}
    elif node_name == "planner":
        view = {"retrieval_constraints": _dump(result.get("retrieval_constraints")), "risk_level": result.get("risk_level"), "execution_plan": list(result.get("execution_plan") or ())}
    elif node_name == "governance":
        view = {"governance": _dump(result.get("governance_metadata")), "enforced_constraints": _dump(result.get("retrieval_constraints"))}
    elif node_name == "retrieval":
        view = {"retrieved": records_view(result.get("retrieved_clauses")), "upload_chunks": records_view(result.get("retrieved_upload_chunks"))}
    elif node_name == "evidence":
        view = {"citations": citations_view(result.get("evidence_packages"))}
    elif node_name == "writer":
        writer = result.get("writer_metadata")
        view = {"draft": result.get("draft_response"), "writer": _dump(writer)}
    elif node_name == "critic":
        view = {"verdict": _dump(result.get("critic_verdict"))}
    elif node_name in {"finalizer", "human_review", "governance_rejection"}:
        view = {"final_response": result.get("final_response")}
    view["audit"] = _audit_view(result)
    return view
