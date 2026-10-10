"""Follow-up resolution: rewriting, document focus, and fail-safe behaviour."""

from __future__ import annotations

import pytest

from app.core.config import settings
from app.graph.nodes import contextualizer as module
from app.graph.nodes.contextualizer import FollowUpResolution, contextualizer_node
from app.graph.state import ConversationTurn


def _history() -> list[ConversationTurn]:
    return [
        ConversationTurn(role="user", content="Tell me about the Baoding agreement."),
        ConversationTurn(
            role="assistant",
            content=(
                "## Summary\n\n- The Joint Venture Contract is between Baoding Fengfan "
                "and Valence. [doc_abc123_clause_7]\n\n### Sources\n- [doc_abc123_clause_7] x"
            ),
            citation_ids=(
                "[doc_abc123_clause_7]",
                "[doc_abc123_clause_9]",
                "[upload_00000000-0000-0000-0000-000000000000_page_1_chunk_0]",
                "[doc_def456_clause_2]",
            ),
        ),
    ]


def _state(question: str, history: list[ConversationTurn] | None = None) -> dict:
    return {
        "user_query": question,
        "conversation_history": history if history is not None else _history(),
        "audit_trace": [],
    }


@pytest.fixture
def llm_mode(monkeypatch):
    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)


@pytest.mark.asyncio
async def test_first_message_is_used_as_typed_without_a_model_call(llm_mode, monkeypatch):
    async def must_not_run(*_args):
        raise AssertionError("no history means nothing to resolve")

    monkeypatch.setattr(module, "_resolve_follow_up", must_not_run)

    result = await contextualizer_node(_state("Which law governs it?", history=[]))

    assert result["user_query"] == "Which law governs it?"
    assert result["focus_document_ids"] == []
    assert result["audit_trace"][0].node_name == "contextualizer"


@pytest.mark.asyncio
async def test_follow_up_is_rewritten_and_pinned_to_previous_answer_documents(
    llm_mode, monkeypatch
):
    seen = {}

    async def resolve(question, history):
        seen["history"] = history
        return FollowUpResolution(
            is_follow_up=True,
            standalone_question="Which law governs the Baoding joint venture contract?",
            refers_to_previous_sources=True,
        )

    monkeypatch.setattr(module, "_resolve_follow_up", resolve)

    result = await contextualizer_node(_state("Which law governs it?"))

    assert result["user_query"] == "Which law governs the Baoding joint venture contract?"
    assert result["original_user_query"] == "Which law governs it?"
    # Institutional documents of the last answer, deduplicated, in order;
    # uploaded-document citations never become contract filters.
    assert result["focus_document_ids"] == ["abc123", "def456"]
    decisions = result["audit_trace"][0].policy_decisions
    assert "is_follow_up=true" in decisions
    assert "focus_document_count=2" in decisions


@pytest.mark.asyncio
async def test_new_topic_keeps_the_question_and_does_not_pin_documents(
    llm_mode, monkeypatch
):
    async def resolve(question, history):
        return FollowUpResolution(
            is_follow_up=False,
            standalone_question="Now tell me about the Cargill contract (rephrased).",
            refers_to_previous_sources=True,
        )

    monkeypatch.setattr(module, "_resolve_follow_up", resolve)

    result = await contextualizer_node(_state("Now tell me about the Cargill contract."))

    assert result["user_query"] == "Now tell me about the Cargill contract."
    assert result["focus_document_ids"] == []


@pytest.mark.asyncio
async def test_gateway_failure_falls_back_to_the_question_as_typed(llm_mode, monkeypatch):
    async def resolve(question, history):
        raise RuntimeError("gateway down")

    monkeypatch.setattr(module, "_resolve_follow_up", resolve)

    result = await contextualizer_node(_state("Which law governs it?"))

    assert result["user_query"] == "Which law governs it?"
    assert result["focus_document_ids"] == []
    # Degraded but safe: must not be recorded as a failed node.
    assert "fail" not in result["audit_trace"][0].action.lower()


@pytest.mark.asyncio
async def test_heuristic_mode_never_calls_the_model(monkeypatch):
    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", True)

    async def must_not_run(*_args):
        raise AssertionError("heuristic mode is deterministic")

    monkeypatch.setattr(module, "_resolve_follow_up", must_not_run)

    result = await contextualizer_node(_state("Which law governs it?"))

    assert result["user_query"] == "Which law governs it?"


def test_history_sent_to_the_model_is_bounded_and_free_of_citation_tokens():
    turn = _history()[1]
    cleaned = module._clean_turn(turn)

    assert "[doc_" not in cleaned["text"]
    assert "Sources" not in cleaned["text"]
    long_turn = ConversationTurn(role="user", content="x" * 4_000)
    assert len(module._clean_turn(long_turn)["text"]) == module._MAX_TURN_CHARS
