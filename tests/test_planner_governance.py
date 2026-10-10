import asyncio
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError
from pydantic import ValidationError

from app.core.config import settings
from app.governance.risk_classifier import classify_risk
from app.graph.nodes.planner import (
    QueryAnalysis,
    _analyze_query,
    _canonicalize_clause_types,
    _ground_proposed_vendors,
    planner_node,
)
from app.graph.state import PlanningMetadata, RetrievalConstraints, UserContext
from app.graph.nodes.planner import _heuristic_analysis
from app.retrieval.registry import STRATEGY_TO_TOOLS, SUPPORTED_RETRIEVAL_TOOLS


user = UserContext(user_id="u1", roles=["legal"], department="Legal")


@pytest.mark.asyncio
async def test_classify_risk_low_for_simple_lookup():
    assert classify_risk("when does contract X expire?", user) == "Low"


@pytest.mark.asyncio
async def test_classify_risk_critical_for_bulk_export():
    assert classify_risk("export all agreements", user) == "Critical"


@pytest.mark.asyncio
async def test_classify_risk_no_substring_false_positive():
    # "recall" contains "all" but must not be escalated (RF-2 word-boundary fix).
    assert classify_risk("show me the recall clause", user) not in ("High", "Critical")


@pytest.mark.asyncio
async def test_planner_node_appends_one_audit_record():
    state = {"user_query": "export all agreements", "user_context": user, "audit_trace": []}
    result = await planner_node(state)
    assert len(result["audit_trace"]) == 1
    assert result["audit_trace"][0].node_name == "planner"


@pytest.mark.asyncio
async def test_planner_node_returns_retrieval_constraints_instance():
    state = {"user_query": "export all agreements", "user_context": user, "audit_trace": []}
    result = await planner_node(state)
    assert isinstance(result["retrieval_constraints"], RetrievalConstraints)
    assert result["planning_metadata"].status == "ready"


@pytest.mark.asyncio
async def test_planner_risk_level_matches_classifier():
    query = "export all agreements"
    state = {"user_query": query, "user_context": user, "audit_trace": []}
    result = await planner_node(state)
    assert result["risk_level"] == classify_risk(query, user)


@pytest.mark.asyncio
async def test_planner_audit_record_logs_policy_decision():
    query = "export all agreements"
    state = {"user_query": query, "user_context": user, "audit_trace": []}
    result = await planner_node(state)
    policy_decisions = result["audit_trace"][0].policy_decisions
    assert f"risk_level={classify_risk(query, user)}" in policy_decisions
    assert "analysis_source=deterministic_heuristic" in policy_decisions


@pytest.mark.asyncio
async def test_planner_llm_analysis_retries_transient_failure_and_audits_source(
    monkeypatch,
):
    calls = 0
    expected = QueryAnalysis(intent="lookup", retrieval_strategy="sql")

    async def parse(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise APIConnectionError(
                request=httpx.Request("POST", "https://gateway.test/v1/chat")
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=expected))]
        )

    client = SimpleNamespace(
        beta=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=parse))
        )
    )
    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)
    monkeypatch.setattr(settings, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setattr(settings, "GATEWAY_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(settings, "GATEWAY_RETRY_BASE_DELAY_SECONDS", 0)
    monkeypatch.setattr(settings, "GATEWAY_RETRY_MAX_DELAY_SECONDS", 0)
    monkeypatch.setattr("app.graph.nodes.planner.get_llm_client", lambda: client)

    assert await _analyze_query("find contract") == expected
    assert calls == 2

    result = await planner_node(
        {"user_query": "find contract", "user_context": user, "audit_trace": []}
    )
    assert "analysis_source=llm_gateway" in (
        result["audit_trace"][0].policy_decisions
    )

@pytest.mark.asyncio
async def test_planner_canonicalizes_llm_clause_labels_in_retrieval_constraints(
    monkeypatch,
):
    async def llm_analysis(_query):
        return QueryAnalysis(
            intent="lookup",
            retrieval_strategy="rag",
            clause_types=["termination"],
        )

    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)
    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", llm_analysis)

    result = await planner_node(
        {
            "user_query": "What do the termination clauses say?",
            "user_context": user,
            "audit_trace": [],
        }
    )

    assert result["retrieval_constraints"].clause_types == [
        "Termination For Convenience",
        "Notice Period To Terminate Renewal",
        "Post-Termination Services",
    ]


@pytest.mark.asyncio
async def test_planner_discards_llm_entities_not_explicitly_present_in_query(
    monkeypatch,
):
    async def llm_analysis(_query):
        return QueryAnalysis(
            intent="lookup",
            retrieval_strategy="sql",
            target_vendors=["All contracts in the database"],
            clause_types=["termination"],
        )

    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)
    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", llm_analysis)

    result = await planner_node(
        {
            "user_query": (
                "What do the termination clauses in the contract database say? "
                "Summarize the main terms and differences."
            ),
            "user_context": user,
            "audit_trace": [],
        }
    )

    constraints = result["retrieval_constraints"]
    assert constraints.vendors == []
    assert constraints.departments == []


@pytest.mark.asyncio
async def test_planner_preserves_explicit_vendor_and_ignores_departments(monkeypatch):
    async def llm_analysis(_query):
        return QueryAnalysis(
            intent="lookup",
            retrieval_strategy="sql",
            target_vendors=["Nokia"],
        )

    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)
    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", llm_analysis)

    result = await planner_node(
        {
            "user_query": "Find Nokia contracts from Finance",
            "user_context": user,
            "audit_trace": [],
        }
    )

    constraints = result["retrieval_constraints"]
    assert constraints.vendors == ["Nokia"]
    # Department wording never becomes a retrieval filter.
    assert constraints.departments == []


@pytest.mark.parametrize(
    "query",
    [
        "Summarize termination clauses",
        "Compare renewal terms",
        "Which contracts are expiring soon?",
        "What governing law applies?",
        "Summarize minimum commitments",
    ],
)
def test_heuristic_uses_structured_search_for_known_clause_categories(query):
    assert _heuristic_analysis(query).retrieval_strategy == "sql"


@pytest.mark.asyncio
async def test_planner_never_proposes_department_filters():
    # Departments are stored labels only; a department named in the question
    # must not narrow retrieval.
    state = {
        "user_query": "export all agreements from Finance",
        "user_context": user,
        "audit_trace": [],
    }
    result = await planner_node(state)
    assert result["retrieval_constraints"].departments == []


# --- NEW TESTS ADDED FOR W3 & W4 ---

@pytest.mark.asyncio
async def test_planner_selects_sql_tools_for_date_query():
    state = {"user_query": "when does contract X expire?", "user_context": user, "audit_trace": []}
    result = await planner_node(state)
    assert result["retrieval_constraints"].selected_tools == ["search_contracts"]


@pytest.mark.asyncio
async def test_planner_selects_rag_tools_for_clause_query():
    state = {"user_query": "what are the confidentiality obligations?", "user_context": user, "audit_trace": []}
    result = await planner_node(state)
    assert result["retrieval_constraints"].selected_tools == ["semantic_clause_search"]


@pytest.mark.asyncio
async def test_planner_read_only_boundary_tools_invoked_empty():
    state = {"user_query": "export all agreements", "user_context": user, "audit_trace": []}
    result = await planner_node(state)
    audit = result["audit_trace"][0]
    assert audit.tools_invoked == [], "Planner must never invoke data tools"
    assert audit.records_accessed == [], "Planner must never access records"


@pytest.mark.asyncio
async def test_classify_risk_high_for_sensitive_clause_request():
    assert classify_risk("show me the sensitive HR clauses", user) == "High"


@pytest.mark.asyncio
async def test_classify_risk_medium_default_for_department_summary():
    assert classify_risk("summarize the department agreements", user) == "Medium"


@pytest.mark.asyncio
async def test_planner_min_evidence_scales_with_risk():
    low_state = {
        "user_query": "when does contract X expire?",
        "user_context": user,
        "audit_trace": [],
    }
    critical_state = {
        "user_query": "export all agreements",
        "user_context": user,
        "audit_trace": [],
    }
    low_result = await planner_node(low_state)
    critical_result = await planner_node(critical_state)

    def min_evidence(result):
        decisions = result["audit_trace"][0].policy_decisions
        entry = next(d for d in decisions if d.startswith("min_evidence_required="))
        return int(entry.split("=")[1])

    assert min_evidence(low_result) == 1
    assert min_evidence(critical_result) == 3


@pytest.mark.asyncio
async def test_planner_selects_hybrid_tool_for_hybrid_query():
    state = {
        "user_query": "when does the contract with a termination clause expire?",
        "user_context": user,
        "audit_trace": [],
    }
    result = await planner_node(state)
    assert result["retrieval_constraints"].selected_tools == ["hybrid_clause_search"]


def test_retrieval_registry_is_complete_and_immutable():
    configured_tools = {
        tool_name
        for tool_names in STRATEGY_TO_TOOLS.values()
        for tool_name in tool_names
    }
    assert configured_tools == SUPPORTED_RETRIEVAL_TOOLS
    with pytest.raises(TypeError):
        STRATEGY_TO_TOOLS["sql"] = ("unsafe_tool",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        {"user_context": user, "audit_trace": []},
        {
            "user_query": "query",
            "user_context": {"invalid": True},
            "audit_trace": [],
        },
    ],
)
async def test_planner_malformed_inputs_fail_closed_with_audit(state):
    result = await planner_node(state)

    assert result["planning_metadata"].status == "failed"
    assert result["retrieval_constraints"] is None
    assert result["retrieved_clauses"] == []
    assert result["evidence_packages"] == []
    assert result["audit_trace"][0].action == "Planning failed"


@pytest.mark.asyncio
async def test_planner_invalid_risk_fails_closed(monkeypatch):
    monkeypatch.setattr(
        "app.graph.nodes.planner.classify_risk",
        lambda query, context: "Invalid",
    )

    result = await planner_node(
        {"user_query": "query", "user_context": user, "audit_trace": []}
    )

    assert result["planning_metadata"].status == "failed"
    assert "ValidationError" in result["audit_trace"][0].policy_decisions[0]


@pytest.mark.asyncio
async def test_planner_unexpected_exception_is_audited(monkeypatch):
    async def fail(query):
        raise KeyError("unexpected planner failure")

    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", fail)
    result = await planner_node(
        {"user_query": "query", "user_context": user, "audit_trace": []}
    )

    assert result["planning_metadata"].status == "failed"
    assert "KeyError" in result["audit_trace"][0].policy_decisions[0]


@pytest.mark.asyncio
async def test_planner_does_not_swallow_cancellation(monkeypatch):
    async def cancel(query):
        raise asyncio.CancelledError

    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", cancel)

    with pytest.raises(asyncio.CancelledError):
        await planner_node(
            {"user_query": "query", "user_context": user, "audit_trace": []}
        )


def test_planning_metadata_is_immutable_and_status_consistent():
    ready = PlanningMetadata(status="ready")
    with pytest.raises(ValidationError):
        ready.status = "failed"
    with pytest.raises(ValidationError):
        PlanningMetadata(status="failed")


# ── Full CUAD category vocabulary ───────────────────────────────────────────
# Categories outside the colloquial alias table were silently dropped, so a
# query such as "source code escrow" lost its filter and structured search
# returned unrelated rows.

@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Which contracts have source code escrow provisions?", ["Source Code Escrow"]),
        ("Which agreements include audit rights?", ["Audit Rights"]),
        ("Show contracts with a non-compete clause", ["Non-Compete"]),
        ("Any noncompete restrictions?", ["Non-Compete"]),
        ("List most favored nation terms", ["Most Favored Nation"]),
        ("Which deals give a right of first refusal?", ["Rofr/Rofo/Rofn"]),
        ("What insurance requirements exist?", ["Insurance"]),
    ],
)
def test_query_wording_maps_to_exact_cuad_categories(query, expected):
    assert _canonicalize_clause_types(query, []) == expected


def test_free_form_llm_label_maps_to_exact_category():
    assert _canonicalize_clause_types(
        "Which contracts have these provisions?",
        ["source code escrow provisions"],
    ) == ["Source Code Escrow"]


def test_unknown_labels_are_still_dropped():
    assert _canonicalize_clause_types("Tell me about the weather", ["weather"]) == []


# ── Structured search without filters falls back to hybrid ──────────────────

@pytest.mark.asyncio
async def test_sql_plan_without_surviving_filters_uses_hybrid(monkeypatch):
    async def unfiltered_sql(query):
        return QueryAnalysis(intent="general_qna", retrieval_strategy="sql")

    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", unfiltered_sql)
    state = {"user_query": "Tell me something about our agreements",
             "user_context": user, "audit_trace": []}

    result = await planner_node(state)

    assert result["retrieval_constraints"].selected_tools == ["hybrid_clause_search"]


@pytest.mark.asyncio
async def test_sql_plan_with_a_filter_keeps_structured_search(monkeypatch):
    async def filtered_sql(query):
        return QueryAnalysis(intent="lookup", retrieval_strategy="sql")

    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", filtered_sql)
    state = {"user_query": "Which contracts have source code escrow provisions?",
             "user_context": user, "audit_trace": []}

    result = await planner_node(state)

    assert result["retrieval_constraints"].clause_types == ["Source Code Escrow"]
    assert result["retrieval_constraints"].selected_tools == ["search_contracts"]


# ── PDF-only questions and invented filters ─────────────────────────────────
# With a PDF attached, "analyze this pdf" also searched the contract database;
# the unrelated contracts it returned were then presented as PDF content. The
# Planner model also invented expiry cut-off dates for date-free questions.

from datetime import date
from uuid import uuid4

from app.documents.models import UploadedDocumentContext
from app.graph.state import CriticVerdict


def _upload():
    return UploadedDocumentContext(
        document_id=uuid4(), owner_user_id=uuid4(), thread_id=uuid4(),
        trace_id=uuid4(), sanitized_filename="upload.pdf", content_sha256="a" * 64,
    )


def _state(query, **extra):
    return {"user_query": query, "user_context": user, "audit_trace": [], **extra}


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["analyze this pdf", "What is the salary in this document?",
                                   "Summarize the termination terms in this file"])
async def test_pdf_only_question_does_not_search_contract_database(query):
    result = await planner_node(_state(query, uploaded_document=_upload()))

    assert result["retrieval_constraints"].search_institutional_contracts is False


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["Compare this contract with our contracts",
                                   "How does this differ from the contract database?",
                                   "Are there similar clauses across our contracts?"])
async def test_pdf_question_that_references_the_database_searches_it(query):
    result = await planner_node(_state(query, uploaded_document=_upload()))

    assert result["retrieval_constraints"].search_institutional_contracts is True


@pytest.mark.asyncio
async def test_questions_without_an_attachment_always_search_contracts():
    result = await planner_node(_state("analyze this"))

    assert result["retrieval_constraints"].search_institutional_contracts is True


@pytest.mark.asyncio
async def test_critic_refinement_does_not_reopen_database_for_pdf_question():
    verdict = CriticVerdict(
        decision="retrieve_more",
        issues=("Needs more evidence.",),
        policy_ok=True,
        leakage_ok=True,
        retrieval_query=(
            "analyze this pdf Find additional directly relevant contract clauses."
        ),
    )
    result = await planner_node(
        _state("analyze this pdf", uploaded_document=_upload(), critic_verdict=verdict)
    )

    assert result["retrieval_constraints"].search_institutional_contracts is False


def _analysis_with_date(cutoff):
    async def analyze(query):
        return QueryAnalysis(
            intent="general_qna", retrieval_strategy="hybrid", expiring_before=cutoff
        )

    return analyze


@pytest.mark.asyncio
async def test_invented_expiry_dates_are_dropped(monkeypatch):
    monkeypatch.setattr(
        "app.graph.nodes.planner._analyze_query", _analysis_with_date(date(2024, 12, 31))
    )

    result = await planner_node(_state("analyze this pdf"))

    assert result["retrieval_constraints"].expiring_before is None


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["Which contracts expire before 2026?",
                                   "What renews in the next 6 months?",
                                   "Which agreements end this year?"])
async def test_expiry_dates_are_kept_when_the_question_mentions_time(monkeypatch, query):
    monkeypatch.setattr(
        "app.graph.nodes.planner._analyze_query", _analysis_with_date(date(2026, 1, 1))
    )

    result = await planner_node(_state(query))

    assert result["retrieval_constraints"].expiring_before == date(2026, 1, 1)


@pytest.mark.parametrize(
    ("query", "proposed", "expected"),
    [
        # Generic words the Planner model returned during the 200-question
        # evaluation; each became a parties filter matching no contract.
        ("Which contracts expire before 2019?", ["contracts"], []),
        ("Who are the parties to the Bioeq agreement?", ["parties"], []),
        ("Who are the parties to the Bioamber agreement?", ["PARTIES"], []),
        ("Who are the parties to the Bioamber agreement?", ["Bioamber agreement"], ["Bioamber"]),
        ("What does the Tiger agreement say?", ["the Tiger"], ["Tiger"]),
        # Clause-category wording is never a company.
        ("What do the contracts say about Rofr/Rofo/Rofn?", ["Rofr", "Rofo", "Rofn"], []),
        ("Which contracts contain Liquidated Damages clauses?", ["Liquidated Damages"], []),
        # Real names survive, including inner connector words and punctuation.
        ("Tell me about Bank of America contracts", ["Bank of America"], ["Bank of America"]),
        ("Tell me about Tate & Lyle contracts", ["Tate & Lyle"], ["Tate & Lyle"]),
        # A kind of agreement proposed by the model is not a party.
        ("Under which law is the Cooperation Agreement governed?", ["Cooperation"], []),
        ("What does the Supply Agreement say?", ["Supply Agreement"], []),
        # Whole-word grounding: a substring of another word is not present.
        ("Summarize the Bioamber agreement", ["Bio"], []),
    ],
)
def test_vendor_grounding_rejects_generic_and_clause_wording(query, proposed, expected):
    assert _ground_proposed_vendors(query, proposed) == expected


@pytest.mark.asyncio
async def test_identity_only_sql_plan_uses_ranked_search(monkeypatch):
    # "Who are the parties to the X agreement" with X unresolved: an exact
    # Parties filter would list the first documents alphabetically.
    async def llm_analysis(_query):
        return QueryAnalysis(
            intent="lookup",
            retrieval_strategy="sql",
            target_vendors=["parties"],
            clause_types=["Parties"],
        )

    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)
    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", llm_analysis)

    result = await planner_node(
        {
            # Lowercase, so neither the model nor the name pattern resolves it.
            "user_query": "who are the parties to the bioeq agreement",
            "user_context": user,
            "audit_trace": [],
        }
    )

    constraints = result["retrieval_constraints"]
    assert constraints.vendors == []
    assert constraints.clause_types == ["Parties"]
    assert constraints.selected_tools == ["hybrid_clause_search"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What does the Oxbow agreement say about Exclusivity?", ["Oxbow"]),
        ("Tell me about Cargill contracts.", ["Cargill"]),
        ("What agreements involve Skype?", ["Skype"]),
        ("What does the Tate & Lyle agreement say about Governing Law?", ["Tate & Lyle"]),
        ("Who are the parties to the Bank of America agreement?", ["Bank of America"]),
        ("What is in the Endorsement Agreement with Nike?", ["Nike"]),
        # Agreement kinds and clause categories are not parties.
        ("Summarize the Supply Agreement.", []),
        ("What does the Master Services Agreement say?", []),
        ("Compare the Joint Venture agreements", []),
        ("Which contracts contain Liquidated Damages clauses?", []),
        ("What does my contract say?", []),
    ],
)
@pytest.mark.asyncio
async def test_planner_resolves_named_agreement_when_model_omits_vendor(
    monkeypatch, query, expected
):
    # The Planner model intermittently returned no vendor for these explicit
    # questions, so retrieval fell back to unrelated contracts.
    async def llm_analysis(_query):
        return QueryAnalysis(intent="lookup", retrieval_strategy="sql")

    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)
    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", llm_analysis)

    result = await planner_node(
        {"user_query": query, "user_context": user, "audit_trace": []}
    )

    assert result["retrieval_constraints"].vendors == expected
    decisions = result["audit_trace"][0].policy_decisions
    assert (
        f"vendor_source={'query_pattern' if expected else 'none'}" in decisions
    )


@pytest.mark.asyncio
async def test_follow_up_focus_documents_pin_retrieval(monkeypatch):
    async def llm_analysis(_query):
        return QueryAnalysis(
            intent="lookup", retrieval_strategy="sql", clause_types=["Governing Law"]
        )

    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)
    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", llm_analysis)

    result = await planner_node(
        {
            "user_query": "Which law governs the Baoding joint venture contract?",
            "user_context": user,
            "audit_trace": [],
            "focus_document_ids": ["abc123"],
        }
    )

    constraints = result["retrieval_constraints"]
    assert constraints.document_ids == ["abc123"]
    assert constraints.selected_tools == ["search_contracts"]
    assert "focus_document_count=1" in result["audit_trace"][0].policy_decisions


@pytest.mark.parametrize("raw", ["0000-12-31", "soon", "1066-10-14"])
def test_unusable_planner_date_means_no_date_filter(raw):
    # "0000-12-31" from the gateway failed the whole plan and returned a 503.
    analysis = QueryAnalysis.model_validate_json(
        f'{{"intent":"lookup","retrieval_strategy":"sql","expiring_before":"{raw}"}}'
    )
    assert analysis.expiring_before is None


def test_valid_planner_date_is_kept():
    analysis = QueryAnalysis(
        intent="lookup", retrieval_strategy="sql", expiring_before="2019-01-01"
    )
    assert str(analysis.expiring_before) == "2019-01-01"
