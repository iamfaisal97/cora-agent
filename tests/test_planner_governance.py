import asyncio
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError
from pydantic import ValidationError

from app.core.config import settings
from app.governance.risk_classifier import classify_risk
from app.graph.nodes.planner import QueryAnalysis, _analyze_query, planner_node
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

def test_heuristic_extracts_known_department_mention():
    analysis = _heuristic_analysis("export all agreements from Finance")
    assert analysis.departments_mentioned == ["Finance"]


def test_heuristic_returns_empty_departments_when_none_mentioned():
    analysis = _heuristic_analysis("when does contract X expire?")
    assert analysis.departments_mentioned == []


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "Summarize termination clauses",
            [
                "Termination For Convenience",
                "Notice Period To Terminate Renewal",
                "Post-Termination Services",
            ],
        ),
        (
            "Compare renewal terms",
            ["Renewal Term", "Notice Period To Terminate Renewal"],
        ),
        ("Which contracts are expiring soon?", ["Expiration Date"]),
        ("What governing law applies?", ["Governing Law"]),
        ("Summarize minimum commitments", ["Minimum Commitment"]),
    ],
)
def test_heuristic_maps_demo_wording_to_canonical_clause_types(query, expected):
    assert _heuristic_analysis(query).clause_types == expected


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
async def test_planner_node_proposes_departments_from_query_text():
    state = {
        "user_query": "export all agreements from Finance",
        "user_context": user,
        "audit_trace": [],
    }
    result = await planner_node(state)
    assert result["retrieval_constraints"].departments == ["Finance"]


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
