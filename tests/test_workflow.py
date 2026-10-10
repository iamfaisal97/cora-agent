from datetime import datetime, timezone

import pytest

import app.graph.workflow as workflow_module
from app.core.config import settings
from app.graph.nodes.finalizer import CRITIC_BLOCKED_RESPONSE
from app.graph.nodes.human_review import HUMAN_REVIEW_RESPONSE
from app.graph.nodes.governance_rejection import (
    GOVERNANCE_REJECTION_RESPONSE,
    PLANNING_FAILED_RESPONSE,
)
from app.graph.nodes.writer import WriterLLMResponse
from app.graph.state import AccessScope, CriticVerdict, GovernanceMetadata, UserContext
from app.graph.workflow import (
    compiled_graph,
    invoke_workflow,
    route_after_critic,
    route_after_governance,
    route_after_planner,
)
from app.retrieval.models import ContractClauseRecord

faculty = UserContext(user_id="f1", roles=["faculty"], department="Physics")


def _approved_verdict() -> CriticVerdict:
    return CriticVerdict(
        decision="approve",
        grounding_ok=True,
        citations_ok=True,
        policy_ok=True,
        leakage_ok=True,
        review_mac="0" * 64,
        review_key_id=settings.INTEGRITY_HMAC_KEY_ID,
    )


def _seed_state(user_query: str, user_context: UserContext) -> dict:
    """Minimal seeded GraphState — the entry-point contract every invoker must honor."""
    return {
        "trace_id": "trace-test-1",
        "user_query": user_query,
        "user_context": user_context,
        "revision_count": 0,
        "evidence_packages": [],
        "audit_trace": [],
    }


@pytest.mark.asyncio
async def test_unauthorized_workflow_terminates_before_retrieval():
    state = _seed_state("export all agreements", faculty)
    result = await compiled_graph.ainvoke(state)

    audit_trace = result["audit_trace"]
    assert [entry.node_name for entry in audit_trace] == [
        "contextualizer",
        "planner",
        "governance",
        "governance_rejection",
    ]
    assert result["retrieved_clauses"] == []
    assert result["evidence_packages"] == []
    assert result["user_context"].access_scope is None
    assert result["retrieval_constraints"].departments == []
    assert result["governance_metadata"].is_compliant is False
    assert result["draft_response"] is None
    assert result["writer_metadata"] is None
    assert result["final_response"] == GOVERNANCE_REJECTION_RESPONSE
    assert "authorization" in audit_trace[-1].policy_decisions[0].lower()


@pytest.mark.asyncio
async def test_canonical_workflow_emits_ordered_content_free_progress_events(
    monkeypatch,
):
    monkeypatch.setattr(settings, "LANGFUSE_TRACING_ENABLED", False)
    events = []

    async def sink(event_type, node_name, status, safe_details):
        events.append((event_type, node_name, status, safe_details))

    await invoke_workflow(
        _seed_state("secret user question", faculty),
        event_sink=sink,
    )

    assert events == [
        ("node_started", "contextualizer", "started", {}),
        ("node_completed", "contextualizer", "succeeded", {}),
        ("node_started", "planner", "started", {}),
        ("node_completed", "planner", "succeeded", {}),
        ("route_selected", "planner", "succeeded", {"route": "governance"}),
        ("node_started", "governance", "started", {}),
        ("node_completed", "governance", "succeeded", {}),
        (
            "route_selected",
            "governance",
            "blocked",
            {"route": "governance_rejection"},
        ),
        ("node_started", "governance_rejection", "started", {}),
        ("node_completed", "governance_rejection", "succeeded", {}),
    ]
    assert "secret user question" not in repr(events)


def test_governance_router_allows_only_fully_approved_state():
    approved_user = faculty.model_copy(
        update={
            "is_authorized": True,
            "access_scope": AccessScope(
                accessible_departments=["Physics"],
                max_sensitivity="internal",
            ),
        }
    )
    state = {
        "user_context": approved_user,
        "governance_metadata": GovernanceMetadata(is_compliant=True),
    }

    assert route_after_governance(state) == "retrieval"


def test_planner_router_fails_closed_for_missing_malformed_or_failed_status():
    assert route_after_planner({}) == "governance_rejection"
    assert route_after_planner({"planning_metadata": {"status": "unknown"}}) == (
        "governance_rejection"
    )
    assert route_after_planner(
        {
            "planning_metadata": {
                "status": "failed",
                "failure_reason": "invalid input",
            }
        }
    ) == "governance_rejection"
    assert route_after_planner({"planning_metadata": {"status": "ready"}}) == (
        "governance"
    )


@pytest.mark.asyncio
async def test_planning_failure_never_enters_governance_retrieval_or_writer(
    monkeypatch,
):
    async def planning_failure(query):
        raise KeyError("planner unavailable")

    async def must_not_run(state):
        raise AssertionError("downstream node was entered after planning failure")

    monkeypatch.setattr("app.graph.nodes.planner._analyze_query", planning_failure)
    monkeypatch.setattr(workflow_module, "governance_node", must_not_run)
    monkeypatch.setattr(workflow_module, "retrieval_node", must_not_run)
    monkeypatch.setattr(workflow_module, "writer_node", must_not_run)
    graph = workflow_module.build_workflow().compile()

    result = await graph.ainvoke(
        _seed_state(
            "summarize termination clauses",
            faculty.model_copy(update={"is_authorized": True}),
        )
    )

    assert result["planning_metadata"].status == "failed"
    assert result["retrieved_clauses"] == []
    assert result["evidence_packages"] == []
    assert [entry.node_name for entry in result["audit_trace"]] == [
        "contextualizer",
        "planner",
        "governance_rejection",
    ]
    # A planning fault is a service failure, not an access decision.
    assert result["final_response"] == PLANNING_FAILED_RESPONSE


@pytest.mark.parametrize(
    ("user_context", "governance_metadata"),
    [
        (
            faculty.model_copy(
                update={
                    "access_scope": AccessScope(
                        accessible_departments=["Physics"],
                        max_sensitivity="internal",
                    )
                }
            ),
            GovernanceMetadata(is_compliant=True),
        ),
        (
            faculty.model_copy(update={"is_authorized": True}),
            GovernanceMetadata(is_compliant=True),
        ),
        (
            faculty.model_copy(
                update={
                    "is_authorized": True,
                    "access_scope": AccessScope(
                        accessible_departments=["Physics"],
                        max_sensitivity="internal",
                    ),
                }
            ),
            None,
        ),
        (
            faculty.model_copy(
                update={
                    "is_authorized": True,
                    "access_scope": AccessScope(
                        accessible_departments=["Physics"],
                        max_sensitivity="internal",
                    ),
                }
            ),
            GovernanceMetadata(
                is_compliant=False,
                rejection_reason="Policy rejected the request.",
            ),
        ),
    ],
)
def test_governance_router_fails_closed(user_context, governance_metadata):
    state = {"user_context": user_context}
    if governance_metadata is not None:
        state["governance_metadata"] = governance_metadata

    assert route_after_governance(state) == "governance_rejection"


@pytest.mark.asyncio
async def test_governance_rejection_branch_never_invokes_downstream_nodes(monkeypatch):
    async def must_not_run(state):
        raise AssertionError("A downstream data or generation node was invoked")

    monkeypatch.setattr(workflow_module, "retrieval_node", must_not_run)
    monkeypatch.setattr(workflow_module, "evidence_node", must_not_run)
    monkeypatch.setattr(workflow_module, "writer_node", must_not_run)
    graph = workflow_module.build_workflow().compile()
    # Departments no longer drive rejection; an unverified identity does.
    unauthorized_faculty = faculty.model_copy(update={"is_authorized": False})

    result = await graph.ainvoke(
        _seed_state("export all agreements from Finance", unauthorized_faculty)
    )

    assert result["governance_metadata"].is_compliant is False
    assert [entry.node_name for entry in result["audit_trace"]] == [
        "contextualizer",
        "planner",
        "governance",
        "governance_rejection",
    ]
    assert result["retrieved_clauses"] == []
    assert result["evidence_packages"] == []
    assert result["final_response"] == GOVERNANCE_REJECTION_RESPONSE
    rejection_audit = result["audit_trace"][-1]
    assert rejection_audit.tools_invoked == []
    assert rejection_audit.records_accessed == []
    assert any("authorization" in decision.lower() for decision in rejection_audit.policy_decisions)
    assert "Finance" not in result["final_response"]


@pytest.mark.asyncio
async def test_authorized_workflow_retrieves_and_assembles_evidence(monkeypatch):
    authorized_faculty = faculty.model_copy(update={"is_authorized": True})
    record = ContractClauseRecord(
        id=7,
        document_id="doc-7",
        filename="contract.pdf",
        document_name="Research Agreement",
        clause_type="termination",
        clause_text="Either party may terminate with 60 days notice.",
        answer_label="Yes",
        source_row=2,
        source_column="Termination-Answer",
        metadata={"department": "Physics", "sensitivity": "internal"},
        created_at=datetime(2026, 1, 15, tzinfo=timezone.utc),
    )

    async def fake_hybrid_search(request):
        assert request.allowed_departments == ["Physics"]
        assert request.max_sensitivity == "internal"
        return [record]

    async def fake_writer_response(user_query, package, revision_feedback=None):
        assert "termination" in user_query
        assert package.citations[0].citation_id == "[doc_doc-7_clause_7]"
        return WriterLLMResponse(
            draft_response=(
                "The agreement requires 60 days notice "
                "[doc_doc-7_clause_7]."
            ),
            response_type="summary",
            citations_used=("[doc_doc-7_clause_7]",),
            evidence_sufficient=True,
        )

    async def fake_critic_verdict(state, package):
        assert state.get("final_response") is None
        return _approved_verdict()

    monkeypatch.setattr("app.retrieval.node.hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        fake_writer_response,
    )
    monkeypatch.setattr(
        "app.graph.nodes.critic._generate_critic_verdict",
        fake_critic_verdict,
    )
    state = _seed_state(
        "when does the contract with a termination clause expire?",
        authorized_faculty,
    )

    result = await compiled_graph.ainvoke(state)

    assert [entry.node_name for entry in result["audit_trace"]] == [
        "contextualizer",
        "planner",
        "governance",
        "retrieval",
        "evidence",
        "writer",
        "critic",
        "finalizer",
    ]
    assert isinstance(result["retrieved_clauses"][0], ContractClauseRecord)
    package = result["evidence_packages"][0]
    assert package.citations[0].citation_id == "[doc_doc-7_clause_7]"
    assert "60 days notice" in package.formatted_context
    assert result["writer_metadata"].status == "generated"
    assert "[doc_doc-7_clause_7]" in result["draft_response"]
    assert result["critic_verdict"].decision == "approve"
    assert result["final_response"] == result["draft_response"]


def test_critic_router_maps_every_decision_to_a_safe_node():
    expected = {
        "approve": "finalizer",
        "revise": "writer",
        "retrieve_more": "planner",
        "block": "finalizer",
        "escalate": "human_review",
    }
    for decision, destination in expected.items():
        if decision == "approve":
            verdict = _approved_verdict()
        elif decision == "revise":
            verdict = CriticVerdict(
                decision="revise",
                issues=("Revise.",),
                grounding_ok=False,
                citations_ok=False,
                policy_ok=True,
                leakage_ok=True,
                revision_instructions=("Correct the draft.",),
            )
        elif decision == "retrieve_more":
            verdict = CriticVerdict(
                decision="retrieve_more",
                issues=("Missing evidence.",),
                grounding_ok=False,
                citations_ok=True,
                policy_ok=True,
                leakage_ok=True,
                retrieval_query="Find the missing termination clause.",
            )
        else:
            verdict = CriticVerdict(decision=decision, issues=("Unsafe.",))

        assert route_after_critic({"critic_verdict": verdict}) == destination

    assert route_after_critic({}) == "human_review"
    assert route_after_critic({"critic_verdict": {"decision": "approve"}}) == (
        "human_review"
    )


def _loop_record() -> ContractClauseRecord:
    return ContractClauseRecord(
        id=17,
        document_id="loop-doc",
        filename="loop.pdf",
        document_name="Loop Test Agreement",
        clause_type="termination",
        clause_text="Termination requires 30 days written notice.",
        answer_label="Yes",
        source_row=2,
        source_column="Termination-Answer",
        metadata={"department": "Physics", "sensitivity": "internal"},
        created_at=datetime(2026, 1, 15, tzinfo=timezone.utc),
    )


def _loop_writer_response() -> WriterLLMResponse:
    return WriterLLMResponse(
        draft_response=(
            "Termination requires 30 days written notice "
            "[doc_loop-doc_clause_17]."
        ),
        response_type="summary",
        citations_used=("[doc_loop-doc_clause_17]",),
        evidence_sufficient=True,
    )


@pytest.mark.asyncio
async def test_retrieve_more_reenters_planner_governance_and_retrieval(monkeypatch):
    requests = []
    writer_feedback = []
    critic_calls = 0

    async def search(request):
        requests.append(request)
        return [_loop_record()]

    async def write(user_query, package, revision_feedback=None):
        writer_feedback.append(revision_feedback)
        return _loop_writer_response()

    async def criticize(state, package):
        nonlocal critic_calls
        critic_calls += 1
        if critic_calls == 1:
            return CriticVerdict(
                decision="retrieve_more",
                issues=("More focused evidence is required.",),
                grounding_ok=False,
                citations_ok=True,
                policy_ok=True,
                leakage_ok=True,
                retrieval_query="Find additional termination notice clauses.",
            )
        return _approved_verdict()

    monkeypatch.setattr("app.retrieval.node.hybrid_search", search)
    monkeypatch.setattr("app.retrieval.node.semantic_search", search)
    monkeypatch.setattr("app.retrieval.node.structured_search", search)
    monkeypatch.setattr("app.graph.nodes.writer._generate_writer_response", write)
    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", criticize)
    authorized = faculty.model_copy(update={"is_authorized": True})

    result = await compiled_graph.ainvoke(
        _seed_state(
            "When does the contract with a termination clause expire?",
            authorized,
        )
    )

    assert [entry.node_name for entry in result["audit_trace"]] == [
        "contextualizer",
        "planner",
        "governance",
        "retrieval",
        "evidence",
        "writer",
        "critic",
        "planner",
        "governance",
        "retrieval",
        "evidence",
        "writer",
        "critic",
        "finalizer",
    ]
    assert len(requests) == 2
    assert requests[1].query == "Find additional termination notice clauses."
    assert writer_feedback == [None, None]
    assert result["revision_count"] == 1
    assert result["final_response"] == _loop_writer_response().draft_response


@pytest.mark.asyncio
async def test_revision_loop_passes_feedback_without_retrieval(monkeypatch):
    retrieval_calls = 0
    feedback_received = []
    critic_calls = 0

    async def search(request):
        nonlocal retrieval_calls
        retrieval_calls += 1
        return [_loop_record()]

    async def write(user_query, package, revision_feedback=None):
        feedback_received.append(revision_feedback)
        return _loop_writer_response()

    async def criticize(state, package):
        nonlocal critic_calls
        critic_calls += 1
        if critic_calls == 1:
            return CriticVerdict(
                decision="revise",
                issues=("Clarify the notice period.",),
                grounding_ok=False,
                citations_ok=True,
                policy_ok=True,
                leakage_ok=True,
                revision_instructions=("State the 30-day period exactly.",),
            )
        return _approved_verdict()

    monkeypatch.setattr("app.retrieval.node.hybrid_search", search)
    monkeypatch.setattr("app.graph.nodes.writer._generate_writer_response", write)
    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", criticize)
    authorized = faculty.model_copy(update={"is_authorized": True})

    result = await compiled_graph.ainvoke(
        _seed_state(
            "When does the contract with a termination clause expire?",
            authorized,
        )
    )

    assert retrieval_calls == 1
    assert feedback_received[0] is None
    assert feedback_received[1].decision == "revise"
    assert result["revision_count"] == 1
    assert result["final_response"] == _loop_writer_response().draft_response


@pytest.mark.asyncio
async def test_exhausted_revision_loops_terminate_in_human_review(monkeypatch):
    async def search(request):
        return [_loop_record()]

    async def write(user_query, package, revision_feedback=None):
        return _loop_writer_response()

    async def always_revise(state, package):
        return CriticVerdict(
            decision="revise",
            issues=("Still needs correction.",),
            grounding_ok=False,
            citations_ok=True,
            policy_ok=True,
            leakage_ok=True,
            revision_instructions=("Try the correction again.",),
        )

    monkeypatch.setattr(settings, "CRITIC_MAX_REVISIONS", 2)
    monkeypatch.setattr("app.retrieval.node.hybrid_search", search)
    monkeypatch.setattr("app.graph.nodes.writer._generate_writer_response", write)
    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", always_revise)
    authorized = faculty.model_copy(update={"is_authorized": True})

    result = await compiled_graph.ainvoke(
        _seed_state(
            "When does the contract with a termination clause expire?",
            authorized,
        )
    )

    assert result["revision_count"] == 2
    assert result["critic_verdict"].decision == "escalate"
    assert result["draft_response"] is None
    assert result["final_response"] == HUMAN_REVIEW_RESPONSE
    assert result["human_review_request"].status == "pending"
    names = [entry.node_name for entry in result["audit_trace"]]
    assert names.count("writer") == 3
    assert names.count("critic") == 3
    assert names[-1] == "human_review"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "expected_node", "expected_response"),
    [
        ("block", "finalizer", CRITIC_BLOCKED_RESPONSE),
        ("escalate", "human_review", HUMAN_REVIEW_RESPONSE),
    ],
)
async def test_terminal_critic_decisions_never_publish_the_draft(
    monkeypatch,
    decision,
    expected_node,
    expected_response,
):
    async def search(request):
        return [_loop_record()]

    async def write(user_query, package, revision_feedback=None):
        return _loop_writer_response()

    async def terminate(state, package):
        return CriticVerdict(
            decision=decision,
            issues=("The response cannot be safely approved.",),
        )

    monkeypatch.setattr("app.retrieval.node.hybrid_search", search)
    monkeypatch.setattr("app.graph.nodes.writer._generate_writer_response", write)
    monkeypatch.setattr("app.graph.nodes.critic._generate_critic_verdict", terminate)
    authorized = faculty.model_copy(update={"is_authorized": True})

    result = await compiled_graph.ainvoke(
        _seed_state(
            "When does the contract with a termination clause expire?",
            authorized,
        )
    )

    assert result["critic_verdict"].decision == decision
    assert result["draft_response"] is None
    assert result["final_response"] == expected_response
    assert result["audit_trace"][-1].node_name == expected_node


@pytest.mark.asyncio
async def test_workflow_state_flows_between_nodes():
    state = _seed_state("when does contract X expire?", faculty)
    result = await compiled_graph.ainvoke(state)

    # Planner's output...
    assert result["risk_level"] is not None
    # ...and governance's output, both present on the same final state.
    assert result["governance_metadata"] is not None
    assert result["governance_metadata"].is_compliant is False


@pytest.mark.asyncio
async def test_department_wording_no_longer_triggers_critical_rejection(monkeypatch):
    # Departments are stored labels only and never become retrieval filters.
    # Previously "from Finance" at Critical risk was rejected as out-of-scope for
    # a Physics faculty member; now the wording is ignored and, under the
    # role-scoped test policy, the request is simply scoped to the user's own
    # department and proceeds.
    async def no_records(request):
        return []

    monkeypatch.setattr("app.retrieval.node.hybrid_search", no_records)
    monkeypatch.setattr("app.retrieval.node.semantic_search", no_records)
    monkeypatch.setattr("app.retrieval.node.structured_search", no_records)
    authorized = faculty.model_copy(update={"is_authorized": True})
    state = _seed_state("export all agreements from Finance", authorized)
    result = await compiled_graph.ainvoke(state)

    assert result["risk_level"] == "Critical"
    assert result["governance_metadata"].is_compliant is True
    assert result["governance_metadata"].rejection_reason is None
    assert result["retrieval_constraints"].departments == ["Physics"]
    assert result["final_response"] != GOVERNANCE_REJECTION_RESPONSE

@pytest.mark.asyncio
async def test_workflow_governance_populates_access_scope(monkeypatch):
    # Ensures governance_node writes access_scope onto user_context —
    # the field retrieval will read for sensitivity enforcement.
    authorized = faculty.model_copy(update={"is_authorized": True})
    async def no_records(request):
        return []

    monkeypatch.setattr("app.retrieval.node.structured_search", no_records)
    state = _seed_state("when does contract X expire?", authorized)
    result = await compiled_graph.ainvoke(state)

    assert result["user_context"].access_scope is not None
    assert result["user_context"].access_scope.max_sensitivity == "internal"


@pytest.mark.asyncio
async def test_authorized_unrestricted_workflow_dispatches_with_wildcard_scope(
    monkeypatch,
):
    authorized_legal = UserContext(
        user_id="l1",
        roles=["legal"],
        department="Legal",
        is_authorized=True,
    )
    record = ContractClauseRecord(
        id=8,
        document_id="doc-8",
        filename="services-agreement.pdf",
        document_name="Services Agreement",
        clause_type="general",
        clause_text="The agreement covers governed professional services.",
        answer_label="Yes",
        source_row=3,
        source_column="General-Answer",
        metadata={"department": "Legal", "sensitivity": "internal"},
        created_at=datetime(2026, 1, 15, tzinfo=timezone.utc),
    )
    requests = []

    async def fake_hybrid_search(request):
        requests.append(request)
        return [record]

    async def fake_writer_response(user_query, package, revision_feedback=None):
        return WriterLLMResponse(
            draft_response=(
                "The agreement covers governed professional services "
                "[doc_doc-8_clause_8]."
            ),
            response_type="summary",
            citations_used=("[doc_doc-8_clause_8]",),
            evidence_sufficient=True,
        )

    async def fake_critic_verdict(state, package):
        return _approved_verdict()

    monkeypatch.setattr("app.retrieval.node.hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        fake_writer_response,
    )
    monkeypatch.setattr(
        "app.graph.nodes.critic._generate_critic_verdict",
        fake_critic_verdict,
    )

    result = await compiled_graph.ainvoke(
        _seed_state("What is covered?", authorized_legal)
    )

    assert len(requests) == 1
    assert requests[0].allowed_departments == ["*"]
    assert requests[0].max_sensitivity == "restricted"
    assert result["retrieval_constraints"].departments == ["*"]
    assert result["final_response"].startswith("The agreement covers")
    # Not a labelled clause category, so full contract text is searched too.
    assert result["audit_trace"][3].tools_invoked == [
        "hybrid_clause_search",
        "full_text_search",
    ]


@pytest.mark.asyncio
async def test_workflow_narrows_out_of_scope_non_critical(monkeypatch):
    # Faculty (Physics) requests Finance — not Critical risk, so governance
    # narrows rather than rejects. Proves the middle path works end-to-end
    # through the compiled graph, not just via direct enforce_access_scope call.
    async def no_records(request):
        return []

    monkeypatch.setattr("app.retrieval.node.hybrid_search", no_records)
    monkeypatch.setattr("app.retrieval.node.semantic_search", no_records)
    monkeypatch.setattr("app.retrieval.node.structured_search", no_records)
    authorized = faculty.model_copy(update={"is_authorized": True})
    state = _seed_state(
        "show me all termination clauses from Finance",
        authorized,
    )
    result = await compiled_graph.ainvoke(state)

    assert result["governance_metadata"].is_compliant is True
    # Finance is out of faculty scope — governance should have narrowed it away.
    assert "Finance" not in result["retrieval_constraints"].departments
    # And injected the user's own department instead.
    assert "Physics" in result["retrieval_constraints"].departments


def test_retrieval_progress_details_are_counts_only():
    from types import SimpleNamespace

    from app.graph.workflow import _completion_details

    secret = "confidential clause text"
    result = {
        "retrieved_clauses": [
            SimpleNamespace(document_id="doc_a", clause_text=secret),
            SimpleNamespace(document_id="doc_a", clause_text=secret),
            SimpleNamespace(document_id="doc_b", clause_text=secret),
        ],
        "retrieved_upload_chunks": [SimpleNamespace(document_id="up_1", text=secret)],
    }

    details = _completion_details("retrieval", result)

    assert details == {"passages": 4, "documents": 3}
    assert all(type(value) is int for value in details.values())
    assert _completion_details("writer", {"draft_response": secret}) == {}
