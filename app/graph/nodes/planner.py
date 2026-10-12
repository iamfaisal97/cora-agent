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
import re
from datetime import date, datetime, timezone
from typing import List, Literal, Optional

logger = logging.getLogger(__name__)

from pydantic import BaseModel, Field, TypeAdapter, field_validator

from app.core.config import settings
from app.core.evidence_policy import minimum_evidence_for_risk
from app.core.gateway import retry_gateway_call
from app.core.llm import (
    LLMTarget,
    get_llm_client,
    llm_timeout,
    model_extra_body,
    model_json_object_mode,
    parse_completion,
    resolved_model_id,
)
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
    expiring_before: Optional[date] = Field(
        default=None, description="ISO-8601 date if the query implies an expiry cutoff."
    )

    @field_validator("expiring_before", mode="before")
    @classmethod
    def _drop_impossible_date(cls, value: object) -> object:
        # The model has returned placeholders such as "0000-12-31". Failing
        # the whole plan over an optional filter turned a normal question into
        # an error, so an unusable date means "no date filter".
        if value is None or isinstance(value, date):
            return value
        try:
            parsed = date.fromisoformat(str(value).strip()[:10])
        except ValueError:
            return None
        return parsed if parsed.year >= 1900 else None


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


# Every clause category stored in contract_clauses (the fixed CUAD label set).
# The alias table above only covers colloquial wording; without the full set, a
# query naming any other category (e.g. "source code escrow") lost its filter
# and structured search degenerated to unrelated rows.
_CUAD_CLAUSE_TYPES: tuple[str, ...] = (
    "Affiliate License-Licensee", "Affiliate License-Licensor", "Agreement Date",
    "Anti-Assignment", "Audit Rights", "Cap On Liability", "Change Of Control",
    "Competitive Restriction Exception", "Covenant Not To Sue", "Document Name",
    "Effective Date", "Exclusivity", "Expiration Date", "Governing Law",
    "Insurance", "Ip Ownership Assignment", "Irrevocable Or Perpetual License",
    "Joint Ip Ownership", "License Grant", "Liquidated Damages",
    "Minimum Commitment", "Most Favored Nation", "Non-Compete",
    "Non-Disparagement", "Non-Transferable License", "No-Solicit Of Customers",
    "No-Solicit Of Employees", "Notice Period To Terminate Renewal", "Parties",
    "Post-Termination Services", "Price Restrictions", "Renewal Term",
    "Revenue/Profit Sharing", "Rofr/Rofo/Rofn", "Source Code Escrow",
    "Termination For Convenience", "Third Party Beneficiary",
    "Uncapped Liability", "Unlimited/All-You-Can-Eat-License",
    "Volume Restriction", "Warranty Duration",
)

# Common wording for categories whose stored label is not written the way
# users phrase it.
_CATEGORY_WORDING: dict[str, tuple[str, ...]] = {
    "escrow": ("Source Code Escrow",),
    "noncompete": ("Non-Compete",),
    "non compete": ("Non-Compete",),
    "most favoured nation": ("Most Favored Nation",),
    "right of first refusal": ("Rofr/Rofo/Rofn",),
    "right of first offer": ("Rofr/Rofo/Rofn",),
    "rofr": ("Rofr/Rofo/Rofn",),
    "profit sharing": ("Revenue/Profit Sharing",),
    "revenue sharing": ("Revenue/Profit Sharing",),
    "non solicit": ("No-Solicit Of Customers", "No-Solicit Of Employees"),
    "non disparagement": ("Non-Disparagement",),
}


_IDENTITY_CLAUSE_TYPES = frozenset({"Parties", "Document Name"})


def _normalize_phrase(value: str) -> str:
    # Punctuation (hyphens, slashes, "?", commas) must not block a whole-phrase
    # match such as "audit rights?" -> "Audit Rights".
    return " ".join(re.sub(r"[^0-9a-z]+", " ", value.casefold()).split())


# Everyday words that map onto several CUAD categories without naming one:
# "termination for breach" is none of Termination For Convenience, Notice
# Period To Terminate Renewal or Post-Termination Services.
_BROAD_ALIASES = frozenset({"termination", "liability", "assignment"})


def _names_labelled_category(query: str) -> bool:
    """Whether the question itself names a labelled CUAD clause category."""
    normalized = f" {_normalize_phrase(query)} "
    phrases = (
        *(_normalize_phrase(clause_type) for clause_type in _CUAD_CLAUSE_TYPES),
        *(_normalize_phrase(wording) for wording in _CATEGORY_WORDING),
        *(
            _normalize_phrase(alias)
            for alias in _CLAUSE_TYPE_ALIASES
            if alias not in _BROAD_ALIASES
        ),
    )
    return any(f" {phrase}" in normalized for phrase in phrases)


def _extract_clause_types(query_lower: str) -> List[str]:
    """Map query wording to exact clause categories stored by CUAD."""
    matched: list[str] = []
    for phrase, clause_types in _CLAUSE_TYPE_ALIASES.items():
        if phrase in query_lower:
            matched.extend(clause_types)
    normalized_query = f" {_normalize_phrase(query_lower)} "
    for clause_type in _CUAD_CLAUSE_TYPES:
        if f" {_normalize_phrase(clause_type)} " in normalized_query:
            matched.append(clause_type)
    for phrase, clause_types in _CATEGORY_WORDING.items():
        if f" {phrase} " in normalized_query:
            matched.extend(clause_types)
    return list(dict.fromkeys(matched))


_CANONICAL_CLAUSE_TYPES = {
    **{
        clause_type.casefold(): clause_type
        for clause_types in _CLAUSE_TYPE_ALIASES.values()
        for clause_type in clause_types
    },
    **{clause_type.casefold(): clause_type for clause_type in _CUAD_CLAUSE_TYPES},
    **{
        _normalize_phrase(clause_type): clause_type
        for clause_type in _CUAD_CLAUSE_TYPES
    },
}


def _canonicalize_clause_types(
    query: str,
    proposed_clause_types: List[str],
) -> List[str]:
    """Convert free-form Planner labels into exact CUAD clause categories.

    Unknown labels are deliberately omitted instead of becoming exact SQL
    predicates that suppress otherwise relevant semantic or lexical matches.
    The original query remains the retrieval query in every case.
    """
    canonical = _extract_clause_types(query.casefold())
    for proposed in proposed_clause_types:
        normalized = proposed.strip().casefold()
        if not normalized:
            continue
        exact = _CANONICAL_CLAUSE_TYPES.get(
            normalized
        ) or _CANONICAL_CLAUSE_TYPES.get(_normalize_phrase(normalized))
        if exact is not None:
            canonical.append(exact)
            continue
        canonical.extend(_extract_clause_types(normalized))
    return list(dict.fromkeys(canonical))


# Wording that asks for the institutional contract database. With a PDF
# attached, a question without it is about that PDF alone ("analyze this pdf");
# searching the database for such wording returns unrelated contracts, which
# the Writer can then misattribute to the upload.
_INSTITUTIONAL_REFERENCE = re.compile(
    r"\b(?:database|institutional|our contracts|other contracts|existing contracts"
    r"|across (?:our |the |all )?contracts|compare|comparison|versus|vs|similar"
    r"|benchmark)\b",
    re.IGNORECASE,
)

# A date filter is kept only when the question itself mentions time. The
# Planner model otherwise invents cut-off dates for questions such as
# "analyze this pdf", silently discarding every institutional result.
_TEMPORAL_CUE = re.compile(
    r"\b(?:(?:19|20)\d{2}|expir\w*|renew\w*|deadline|"
    r"january|february|march|april|june|july|august|september|october|november|december|"
    r"jan|feb|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"(?:this|next|last|coming) (?:year|month|quarter|week)|"
    r"within \d+|\d+ (?:days?|weeks?|months?|years?)|"
    r"end of (?:the )?(?:year|month|quarter))\b",
    re.IGNORECASE,
)


def _requests_institutional_evidence(query: str) -> bool:
    return bool(_INSTITUTIONAL_REFERENCE.search(query))


def _ground_expiring_before(query: str, proposed: date | None) -> date | None:
    return proposed if proposed is not None and _TEMPORAL_CUE.search(query) else None


def _normalized_entity_text(value: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", value.casefold()).split())


# Words the Planner model sometimes returns as a "vendor" ("contracts",
# "PARTIES", "Bioamber agreement"). Each becomes a parties ILIKE filter that
# matches no contract, so the user is told nothing was found.
_GENERIC_ENTITY_WORDS = frozenset({
    "a", "an", "the", "all", "any", "our", "this", "that", "these", "those",
    "in", "of", "for", "from", "with", "to", "and", "or", "on", "by", "at",
    "agreement", "agreements", "contract", "contracts", "party", "parties",
    "counterparty", "counterparties", "vendor", "vendors", "supplier",
    "suppliers", "company", "companies", "clause", "clauses", "provision",
    "provisions", "term", "terms", "document", "documents", "database",
    "deal", "deals",
})

# Clause-category wording is never a company name ("Rofr", "Liquidated Damages").
_CLAUSE_CATEGORY_PHRASES = tuple(
    f" {phrase} "
    for phrase in {
        *(_normalize_phrase(clause_type) for clause_type in _CUAD_CLAUSE_TYPES),
        *(_normalize_phrase(alias) for alias in _CLAUSE_TYPE_ALIASES),
        *(_normalize_phrase(wording) for wording in _CATEGORY_WORDING),
    }
)


def _strip_generic_words(vendor: str) -> str:
    words = vendor.split()
    while words and _normalized_entity_text(words[0]) in _GENERIC_ENTITY_WORDS | {""}:
        words.pop(0)
    while words and _normalized_entity_text(words[-1]) in _GENERIC_ENTITY_WORDS | {""}:
        words.pop()
    return " ".join(words)


# Words that name a kind of agreement ("the Supply Agreement"), not a party.
_AGREEMENT_KIND_WORDS = frozenset({
    "affiliate", "agency", "alliance", "amended", "amendment", "co", "branding",
    "collaboration", "commercialization", "consulting", "content", "cooperation",
    "development", "distribution", "distributor", "employment", "endorsement",
    "escrow", "exclusive", "franchise", "hosting", "intellectual", "ip", "joint",
    "license", "licensing", "maintenance", "manufacturing", "marketing",
    "master", "new", "non", "operations", "outsourcing", "partnership",
    "promotion", "property", "purchase", "reseller", "restated", "sales",
    "service", "services", "sponsorship", "strategic", "supply", "support",
    "transportation", "venture", "my", "your", "their", "which", "what",
})

# A capitalised name directly attached to agreement wording: "the Oxbow
# agreement", "Cargill contracts", "involving Skype". Used only when the
# Planner model returned no vendor, which it does intermittently even for
# such explicit questions.
_NAME = r"[A-Z][\w&.'-]*(?:\s+(?:(?:&|and|of)\s+)?[A-Z][\w&.'-]*){0,3}"
_NAMED_AGREEMENT = re.compile(
    rf"\b(?:the|about|involving|involve|with|for|of|between)\s+({_NAME})"
    r"\s+(?:agreements?|contracts?|deals?)\b"
    rf"|\b(?:involving|involve|with|between)\s+({_NAME})"
)


def _pattern_vendor_candidates(query: str) -> List[str]:
    candidates: list[str] = []
    for match in _NAMED_AGREEMENT.finditer(query):
        name = _strip_generic_words(match.group(1) or match.group(2) or "")
        words = [_normalized_entity_text(word) for word in name.split()]
        if words and not all(word in _AGREEMENT_KIND_WORDS for word in words):
            candidates.append(name)
    return candidates


def _ground_proposed_vendors(query: str, proposed_vendors: List[str]) -> List[str]:
    """Keep only Planner vendor entities explicitly present in the query.

    Surrounding generic words are removed ("Bioamber agreement" -> "Bioamber"),
    and proposals that are only generic or clause-category wording are dropped.
    """
    normalized_query = f" {_normalized_entity_text(query)} "
    grounded: list[str] = []
    for vendor in proposed_vendors:
        core = _strip_generic_words(vendor.strip())
        normalized_vendor = _normalized_entity_text(core)
        if not normalized_vendor:
            continue
        if any(
            f" {normalized_vendor} " in phrase for phrase in _CLAUSE_CATEGORY_PHRASES
        ):
            continue
        # A kind of agreement ("Cooperation", "Supply") is not a party.
        if all(word in _AGREEMENT_KIND_WORDS for word in normalized_vendor.split()):
            continue
        if f" {normalized_vendor} " in normalized_query:
            grounded.append(core)
    return list(dict.fromkeys(grounded))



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
    return QueryAnalysis(
        intent="general_qna",
        retrieval_strategy=strategy,  # type: ignore[arg-type]
        clause_types=clause_types,
    )


def _target(model_id: str | None) -> LLMTarget:
    # get_llm_client() stays patchable for tests; a selected model uses its own client.
    client = get_llm_client() if model_id is None else get_llm_client(model_id)
    return LLMTarget(client=client, model=resolved_model_id(model_id), extra_body=model_extra_body(model_id), json_object_mode=model_json_object_mode(model_id))


async def _analyze_query(user_query: str, model_id: str | None = None) -> QueryAnalysis:
    """Parse intent through the explicitly configured Planner execution mode."""
    if settings.PLANNER_HEURISTIC_MODE:
        return _heuristic_analysis(user_query)
    if not settings.LLM_API_KEY or not settings.LLM_BASE_URL:
        raise RuntimeError(
            "LLM_API_KEY and LLM_BASE_URL are required when Planner heuristic mode is disabled"
        )

    target = _target(model_id)
    completion = await retry_gateway_call(
        lambda: parse_completion(
            target,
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
            timeout=llm_timeout(),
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
    selected_model = state.get("model_id")
    analysis = await (
        _analyze_query(planning_query, selected_model)
        if selected_model
        else _analyze_query(planning_query)
    )
    canonical_clause_types = _canonicalize_clause_types(
        planning_query,
        analysis.clause_types,
    )
    grounded_vendors = _ground_proposed_vendors(
        planning_query,
        analysis.target_vendors,
    )
    vendor_source = "planner_analysis" if grounded_vendors else "none"
    if not grounded_vendors:
        grounded_vendors = _ground_proposed_vendors(
            planning_query,
            _pattern_vendor_candidates(planning_query),
        )
        if grounded_vendors:
            vendor_source = "query_pattern"
    grounded_expiring_before = _ground_expiring_before(
        planning_query,
        analysis.expiring_before,
    )
    # Decided from the original question: a Critic retrieval refinement says
    # "find additional contract clauses", which must not reopen the database.
    search_institutional_contracts = (
        state.get("uploaded_document") is None
        or _requests_institutional_evidence(user_query)
    )

    # Step 3 — Propose retrieval constraints. Department filtering is not part
    # of the product: the Planner never proposes departments, so Governance
    # resolves every request to the unrestricted scope and no query wording can
    # narrow retrieval by department.
    # Structured search is exact filtering. If none of its filters survived
    # grounding and canonicalization, it has nothing to filter on and would
    # return arbitrary rows, so rank by relevance with hybrid search instead.
    # Identity categories alone ("who are the parties to the X agreement" when
    # X was not resolved) are not a useful filter either: they list the first
    # documents alphabetically, whereas ranked search matches X's wording.
    filters_by_clause_type = bool(
        set(canonical_clause_types) - _IDENTITY_CLAUSE_TYPES
    )
    # Labelled clauses alone answer a question that names a CUAD category;
    # anything else (payment terms, "termination for breach", a summary)
    # also searches the full contract text.
    search_full_text = not (
        filters_by_clause_type and _names_labelled_category(planning_query)
    )
    # Contracts the previous answer cited, when this follow-up refers to them.
    focus_document_ids = list(state.get("focus_document_ids") or [])[:20]
    retrieval_strategy = analysis.retrieval_strategy
    if retrieval_strategy == "sql" and not (
        grounded_vendors
        or filters_by_clause_type
        or grounded_expiring_before
        or focus_document_ids
    ):
        retrieval_strategy = "hybrid"
    selected_tools = list(tools_for_strategy(retrieval_strategy))
    retrieval_constraints = RetrievalConstraints(
        departments=[],
        vendors=grounded_vendors,
        expiring_before=grounded_expiring_before,
        clause_types=canonical_clause_types,
        selected_tools=selected_tools,
        search_institutional_contracts=search_institutional_contracts,
        document_ids=focus_document_ids,
        # A question about a labelled CUAD category is answered from the
        # labelled clauses alone; anything else (payment terms, force
        # majeure, a general summary) also searches the full contract text.
        search_full_text=search_full_text,
    )

    # Step 4 — Evidence requirement derived from risk (no schema field exists, so
    # it lives in the human-readable plan + audit; risk_level does the gating).
    min_evidence = minimum_evidence_for_risk(risk_level)

    execution_plan: List[str] = [
        "Validate authorization (Governance layer)",
        f"Enforce access scope for roles={user_context.roles}, dept={user_context.department}",
        f"Retrieve via {retrieval_strategy} using {selected_tools}",
        f"Assemble evidence package (min {min_evidence} grounded source(s) for {risk_level} risk)",
        "Generate grounded response (Writer)",
        f"Verify grounding + leakage; require ≥{min_evidence} independent documents (Critic)",
        "Store audit trace and return response",
    ]

    # Step 5 — Audit record (append-only via operator.add reducer in GraphState).
    audit_entry = AuditRecord(
        node_name="planner",
        action=f"Parsed intent='{analysis.intent}', strategy='{retrieval_strategy}'",
        tools_invoked=[],          # Planner invokes no data tools — it only plans.
        records_accessed=[],       # Planner accesses no records.
        policy_decisions=[
            f"risk_level={risk_level}",
            f"retrieval_strategy={retrieval_strategy}",
            f"min_evidence_required={min_evidence}",
            f"retrieval_refinement={str(is_retrieval_refinement).lower()}",
            f"analysis_source={analysis_source}",
            f"model={resolved_model_id(state.get('model_id'))}",
            f"canonical_clause_type_count={len(canonical_clause_types)}",
            f"grounded_vendor_count={len(grounded_vendors)}",
            f"vendor_source={vendor_source}",
            f"expiry_filter_applied={str(grounded_expiring_before is not None).lower()}",
            f"institutional_search={str(search_institutional_contracts).lower()}",
            f"focus_document_count={len(focus_document_ids)}",
            f"full_text_search={str(search_full_text).lower()}",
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
