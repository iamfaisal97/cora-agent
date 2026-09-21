"""
Planner Node - Main orchestrator for the retrieval plan. 
Responsibilities (per cora-agent-architecture.md §Planner Agent):
  1. Parse user intent + entities (vendors, clause types, expiry dates).
  2. Detect risk level via the Governance risk classifier — NOT via the LLM.
  3. Select retrieval tool(s): SQL / RAG / hybrid.
  4. Define evidence requirements for the downstream Writer/Critic.
  5. Emit an AuditRecord for traceability.

Hard boundary: the Planner PROPOSES a retrieval plan. It NEVER queries the
database, and it NEVER computes RBAC/sensitivity caps — those belong to the
Governance layer, which validates this plan before any retrieval runs.
"""


from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import List, Literal, Optional

logger = logging.getLogger(__name__)

from pydantic import BaseModel, Field, TypeAdapter

from app.core.config import settings
from app.core.evidence_policy import minimum_evidence_for_risk
from app.core.gateway import retry_gateway_call
from app.core.llm import get_llm_client
from app.governance.catalog import load_identity_catalog
from app.governance.risk_classifier import classify_risk
from app.graph.state import (
    AuditRecord,
    CriticVerdict,
    GraphState,
    PlanningMetadata,
    RetrievalConstraints,
    RiskLevel,
    UserContext,
)
from app.retrieval.registry import STRATEGY_TO_TOOLS, tools_for_strategy
from app.observability.tracing import annotate_current_observation, trace_metadata

# ── LLM intent-extraction schema (parsing only — no policy decisions here) ──────

class QueryAnalysis(BaseModel):
    """Structured intent extracted from the user query. Purely descriptive."""
    intent: Literal[
        "lookup", "comparison", "expiration_check", "obligation_summary", "general_qna"
    ] = Field(description="Primary intent of the query.")
    retrieval_strategy: Literal["sql", "rag", "hybrid"] = Field(
        description="'sql' for exact metadata/date/vendor filters; 'rag' for clause/"
        "semantic wording; 'hybrid' when both a filter and semantic context apply."
    )
    target_vendors: List[str] = Field(default_factory=list)
    clause_types: List[str] = Field(default_factory=list)
    departments_mentioned: List[str] = Field(default_factory=list)
    expiring_before: Optional[date] = Field(
        default=None, description="ISO-8601 date if the query implies an expiry cutoff."
    )


# ── Deterministic fallback (used in mock mode or if the LLM is unavailable) ─────

_STRATEGY_KEYWORDS = {
    "sql": ("expire", "expires", "expiration", "renewal", "date", "budget", "amount", "count", "how many"),
    "rag": ("clause", "obligation", "liability", "indemnification", "termination", "confidentiality", "terms"),
}
_CLAUSE_TYPE_ALIASES: dict[str, tuple[str, ...]] = {
    "termination": (
        "Termination For Convenience",
        "Notice Period To Terminate Renewal",
        "Post-Termination Services",
    ),
    "renewal": ("Renewal Term", "Notice Period To Terminate Renewal"),
    "expiration": ("Expiration Date",),
    "expire": ("Expiration Date",),
    "expiring": ("Expiration Date",),
    "governing law": ("Governing Law",),
    "liability": ("Cap On Liability", "Uncapped Liability"),
    "assignment": ("Anti-Assignment", "Ip Ownership Assignment"),
    "commitment": ("Minimum Commitment",),
    "warranty": ("Warranty Duration",),
}


def _extract_clause_types(query_lower: str) -> List[str]:
    """Map common query wording to exact clause categories stored by CUAD."""
    matched: list[str] = []
    for phrase, clause_types in _CLAUSE_TYPE_ALIASES.items():
        if phrase in query_lower:
            matched.extend(clause_types)
    return list(dict.fromkeys(matched))



def _known_departments() -> tuple[str, ...]:
    """
    Department names the heuristic can recognize in query text.

    This vocabulary is intentionally separate from authorization policy. The
    Planner may recognize an entity but only Governance can authorize it.
    """
    return tuple(sorted(load_identity_catalog().departments))

# Cached once at module import.
# The identity catalog is static application vocabulary, not authorization.
_KNOWN_DEPARTMENTS = _known_departments()
_KNOWN_DEPARTMENT_SET = set(_KNOWN_DEPARTMENTS)



# Aliases that normalize common user wording to canonical policy names.
_DEPARTMENT_ALIASES: dict[str, tuple[str, ...]] = {
    "Finance": ("finance", "financial", "finance office"),
    "Legal": ("legal", "legal team", "legal department"),
    "Human Resources": ("hr", "human resources", "people team"),
    "Procurement": ("procurement", "procurement office", "procurement unit"),
    "Research": ("research", "research office", "research services"),
}   

def _extract_departments(query_lower: str) -> List[str]:
    """
    Extract department names from user text using canonical names from
    policies.yaml plus common aliases.
    """
    found: set[str] = set()
    # Match canonical department names
    for department in _KNOWN_DEPARTMENTS:
        if department.lower() in query_lower:
            found.add(department)

       # Match aliases
    for canonical, aliases in _DEPARTMENT_ALIASES.items():
        if canonical not in _KNOWN_DEPARTMENT_SET:
            continue

        if any(alias in query_lower for alias in aliases):
            found.add(canonical)

    return sorted(found)


def _heuristic_analysis(user_query: str) -> QueryAnalysis:
    q = user_query.lower()
    is_sql = any(k in q for k in _STRATEGY_KEYWORDS["sql"])
    is_rag = any(k in q for k in _STRATEGY_KEYWORDS["rag"])
    clause_types = _extract_clause_types(q)
    requires_mixed_ranking = is_sql and is_rag and (
        "when" in q or "date" in q
    )
    strategy = (
        "sql"
        if clause_types and not requires_mixed_ranking
        else "hybrid"
        if (is_sql and is_rag)
        else "sql"
        if is_sql
        else "rag"
        if is_rag
        else "hybrid"
    )
    departments_mentioned = _extract_departments(q)
    return QueryAnalysis(
        intent="general_qna",
        retrieval_strategy=strategy,  # type: ignore[arg-type]
        clause_types=clause_types,
        departments_mentioned=departments_mentioned,
    )


async def _analyze_query(user_query: str) -> QueryAnalysis:
    """Parse intent through the explicitly configured Planner execution mode."""
    if settings.PLANNER_HEURISTIC_MODE:
        return _heuristic_analysis(user_query)
    if not settings.LLM_API_KEY or not settings.LLM_BASE_URL:
        raise RuntimeError(
            "LLM_API_KEY and LLM_BASE_URL are required when Planner heuristic mode is disabled"
        )

    client = get_llm_client()
    completion = await retry_gateway_call(
        lambda: client.beta.chat.completions.parse(
            model=settings.LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You extract structured intent from a contract-database query. "
                        "Return only what is asked. Do NOT assess risk, permissions, or "
                        "sensitivity — another layer handles that."
                    ),
                },
                {"role": "user", "content": user_query},
            ],
            response_format=QueryAnalysis,
            temperature=0.0,
            timeout=settings.LLM_TIMEOUT_SECONDS,
            name="analyze-contract-query",
            metadata={"cora_component": "planner"},
        ),
        operation_name="Planner intent analysis",
        telemetry_component="planner",
    )
    parsed = completion.choices[0].message.parsed
    if parsed is None or parsed.retrieval_strategy not in STRATEGY_TO_TOOLS:
        raise RuntimeError("LLM returned an invalid or missing retrieval strategy")
    return parsed


# ── Tool selection + evidence policy (deterministic, auditable) ─────────────────

_RISK_ORDER: dict[RiskLevel, int] = {
    "Low": 0,
    "Medium": 1,
    "High": 2,
    "Critical": 3,
}
_RISK_ADAPTER = TypeAdapter(RiskLevel)


async def _planner_node_impl(state: GraphState) -> dict:
    raw_query = state.get("user_query")
    if not isinstance(raw_query, str):
        raise TypeError("user_query must be a string")
    user_query = raw_query.strip()
    if not user_query:
        raise ValueError("user query must be non-empty")
    user_context = UserContext.model_validate(state.get("user_context"))

    raw_feedback = state.get("critic_verdict")
    critic_feedback = (
        CriticVerdict.model_validate(raw_feedback)
        if raw_feedback is not None
        else None
    )
    is_retrieval_refinement = (
        critic_feedback is not None
        and critic_feedback.decision == "retrieve_more"
        and critic_feedback.retrieval_query is not None
    )
    planning_query = (
        critic_feedback.retrieval_query.strip()
        if is_retrieval_refinement and critic_feedback.retrieval_query
        else user_query
    )

    # Step 1 — Risk (governance-owned, deterministic, auditable).
    original_risk = _RISK_ADAPTER.validate_python(
        classify_risk(user_query, user_context)
    )
    refinement_risk = _RISK_ADAPTER.validate_python(
        classify_risk(planning_query, user_context)
    )
    risk_level = max(
        (original_risk, refinement_risk),
        key=_RISK_ORDER.__getitem__,
    )

    # Step 2 — Intent parse (LLM or heuristic; no policy decisions here).
    analysis_source = (
        "deterministic_heuristic"
        if settings.PLANNER_HEURISTIC_MODE
        else "llm_gateway"
    )
    analysis = await _analyze_query(planning_query)

    # Step 3 — Propose retrieval constraints. Departments proposed only from what
    # the query explicitly names; the Governance layer intersects this with the
    # user's access_scope. The Planner does NOT enforce scope itself.
    selected_tools = list(tools_for_strategy(analysis.retrieval_strategy))
    retrieval_constraints = RetrievalConstraints(
        departments=analysis.departments_mentioned,
        vendors=analysis.target_vendors,
        expiring_before=analysis.expiring_before,
        clause_types=analysis.clause_types,
        selected_tools=selected_tools,
    )

    # Step 4 — Evidence requirement derived from risk (no schema field exists, so
    # it lives in the human-readable plan + audit; risk_level does the gating).
    min_evidence = minimum_evidence_for_risk(risk_level)

    execution_plan: List[str] = [
        "Validate authorization (Governance layer)",
        f"Enforce access scope for roles={user_context.roles}, dept={user_context.department}",
        f"Retrieve via {analysis.retrieval_strategy} using {selected_tools}",
        f"Assemble evidence package (min {min_evidence} grounded source(s) for {risk_level} risk)",
        "Generate grounded response (Writer)",
        f"Verify grounding + leakage; require ≥{min_evidence} independent documents (Critic)",
        "Store audit trace and return response",
    ]

    # Step 5 — Audit record (append-only via operator.add reducer in GraphState).
    audit_entry = AuditRecord(
        node_name="planner",
        action=f"Parsed intent='{analysis.intent}', strategy='{analysis.retrieval_strategy}'",
        tools_invoked=[],          # Planner invokes no data tools — it only plans.
        records_accessed=[],       # Planner accesses no records.
        policy_decisions=[
            f"risk_level={risk_level}",
            f"retrieval_strategy={analysis.retrieval_strategy}",
            f"min_evidence_required={min_evidence}",
            f"retrieval_refinement={str(is_retrieval_refinement).lower()}",
            f"analysis_source={analysis_source}",
        ],
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    # Step 6 — Return the GraphState delta (exact schema keys only).
    return {
        "planning_metadata": PlanningMetadata(status="ready"),
        "risk_level": risk_level,
        "active_retrieval_query": planning_query,
        "execution_plan": execution_plan,
        "retrieval_constraints": retrieval_constraints,
        "retrieved_clauses": [],
        "evidence_packages": [],
        "draft_response": None,
        "writer_metadata": None,
        "critic_verdict": None,
        "final_response": None,
        "audit_trace": [audit_entry],
    }


async def planner_node(state: GraphState) -> dict:
    """Build a retrieval plan or emit an audited, non-routable failure state."""
    try:
        result = await _planner_node_impl(state)
        constraints = result["retrieval_constraints"]
        selected_tools = tuple(constraints.selected_tools)
        strategy = next(
            (
                name
                for name, tools in STRATEGY_TO_TOOLS.items()
                if tuple(tools) == selected_tools
            ),
            None,
        )
        annotate_current_observation(
            trace_metadata(
                "planner",
                outcome="success",
                risk_level=result["risk_level"],
                analysis_source=(
                    "deterministic_heuristic"
                    if settings.PLANNER_HEURISTIC_MODE
                    else "llm_gateway"
                ),
                retrieval_strategy=strategy,
                selected_tools=selected_tools,
                correction_count=state.get("revision_count", 0),
                correction_limit=settings.CRITIC_MAX_REVISIONS,
            )
        )
        return result
    except Exception as exc:
        logger.exception("Planning failed")
        reason = f"{type(exc).__name__}: {exc}"
        annotate_current_observation(
            trace_metadata(
                "planner",
                outcome="failed",
                failure_code="planning_failed",
                error_type=type(exc).__name__,
                analysis_source=(
                    "deterministic_heuristic"
                    if settings.PLANNER_HEURISTIC_MODE
                    else "llm_gateway"
                ),
                correction_count=state.get("revision_count", 0),
                correction_limit=settings.CRITIC_MAX_REVISIONS,
            ),
            level="ERROR",
            status_code="planning_failed",
        )
        return {
            "planning_metadata": PlanningMetadata(
                status="failed",
                failure_reason=reason,
            ),
            "risk_level": None,
            "active_retrieval_query": None,
            "execution_plan": None,
            "retrieval_constraints": None,
            "retrieved_clauses": [],
            "evidence_packages": [],
            "draft_response": None,
            "writer_metadata": None,
            "critic_verdict": None,
            "final_response": None,
            "audit_trace": [
                AuditRecord(
                    node_name="planner",
                    action="Planning failed",
                    tools_invoked=[],
                    records_accessed=[],
                    policy_decisions=[
                        reason,
                        "analysis_source="
                        + (
                            "deterministic_heuristic"
                            if settings.PLANNER_HEURISTIC_MODE
                            else "llm_gateway"
                        ),
                    ],
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            ],
        }
