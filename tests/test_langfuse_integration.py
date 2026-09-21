"""Opt-in live verification of privacy-preserving Langfuse trace export."""

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from langfuse import Langfuse

import app.retrieval.semantic as semantic_module
import app.retrieval.structured as structured_module
from app.core.config import settings
from app.graph.nodes.writer import WriterLLMResponse
from app.graph.state import CriticAssessment, SessionMemory, UserContext
from app.graph.workflow import invoke_workflow
from app.observability.tracing import flush_tracing, get_langfuse_client
from app.retrieval.models import ContractClauseRecord


pytestmark = [
    pytest.mark.langfuse_integration,
    pytest.mark.skipif(
        os.getenv("RUN_LANGFUSE_INTEGRATION") != "1",
        reason="set RUN_LANGFUSE_INTEGRATION=1 to verify a live Langfuse trace",
    ),
]


@pytest.mark.asyncio
async def test_live_langfuse_trace_is_nested_and_contains_no_institutional_text():
    assert settings.LANGFUSE_TRACING_ENABLED is True
    assert settings.LANGFUSE_PUBLIC_KEY
    assert settings.LANGFUSE_SECRET_KEY.get_secret_value()
    assert settings.LANGFUSE_BASE_URL

    secret_query = f"SENSITIVE-LANGFUSE-SMOKE-{uuid4().hex}"
    application_trace_id = f"langfuse-smoke-{uuid4().hex}"
    expected_trace_id = Langfuse.create_trace_id(seed=application_trace_id)
    result = await invoke_workflow(
        {
            "trace_id": application_trace_id,
            "user_query": secret_query,
            "user_context": UserContext(
                user_id="langfuse-smoke-user",
                roles=["faculty"],
                department="Physics",
                is_authorized=False,
            ),
            "revision_count": 0,
            "evidence_packages": [],
            "audit_trace": [],
        }
    )
    assert result["final_response"]
    flush_tracing()

    client = get_langfuse_client()
    fetched = None
    last_error = None
    for _ in range(20):
        try:
            fetched = await asyncio.to_thread(
                client.api.trace.get,
                trace_id=expected_trace_id,
            )
            if len(fetched.observations) >= 2:
                break
        except Exception as exc:  # eventual consistency in the external service
            last_error = exc
        await asyncio.sleep(0.5)
    if fetched is None or len(fetched.observations) < 2:
        raise AssertionError(
            "Langfuse trace and observations were not queryable after flush"
        ) from last_error

    serialized = fetched.model_dump_json()
    assert secret_query not in serialized
    assert result["final_response"] not in serialized
    assert fetched.name == "process-contract-query"
    print(
        "Langfuse trace: "
        f"{settings.LANGFUSE_BASE_URL.rstrip('/')}{fetched.html_path}"
    )


@pytest.mark.asyncio
async def test_live_authorized_trace_covers_governed_workflow_without_raw_content(
    monkeypatch,
):
    """Verify the complete pre-API workflow with synthetic, non-institutional data."""
    assert settings.LANGFUSE_TRACING_ENABLED is True
    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", True)

    marker = uuid4().hex
    secret_query = f"PRIVATE-AUTHORIZED-QUERY-{marker} when does the termination clause expire"
    secret_clause = f"SENSITIVE-SYNTHETIC-CLAUSE-{marker}: 60 days notice."
    secret_document_id = f"SENSITIVE-DOCUMENT-{marker}"
    secret_user_id = f"SENSITIVE-USER-{marker}"
    secret_session_id = f"SENSITIVE-SESSION-{marker}"
    record = ContractClauseRecord(
        id=900001,
        document_id=secret_document_id,
        filename=f"SENSITIVE-FILE-{marker}.pdf",
        document_name=f"SENSITIVE-DOCUMENT-NAME-{marker}",
        clause_type="termination",
        clause_text=secret_clause,
        answer_label="Yes",
        source_row=1,
        source_column="Termination-Answer",
        metadata={"department": "Physics", "sensitivity": "internal"},
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    class FakeConnection:
        async def fetch(self, query, *parameters):
            values = record.model_dump(exclude={"distance"})
            if "<=>" in query:
                values["distance"] = 0.01
            return [values]

    class FakePool:
        @asynccontextmanager
        async def connection(self):
            yield FakeConnection()

    async def fake_embed_query(query):
        assert query == secret_query
        return [0.0] * 1024

    citation_id = f"[doc_{secret_document_id}_clause_{record.id}]"

    async def fake_writer_response(user_query, package, revision_feedback=None):
        assert user_query == secret_query
        assert package.citations[0].citation_id == citation_id
        return WriterLLMResponse(
            draft_response=f"The notice period is 60 days {citation_id}.",
            response_type="summary",
            citations_used=(citation_id,),
            evidence_sufficient=True,
        )

    async def fake_critic_verdict(state, package):
        return CriticAssessment(
            decision="approve",
            grounding_ok=True,
            citations_ok=True,
            policy_ok=True,
            leakage_ok=True,
        )

    monkeypatch.setattr(structured_module, "database_pool", FakePool())
    monkeypatch.setattr(semantic_module, "database_pool", FakePool())
    monkeypatch.setattr(semantic_module, "embed_query", fake_embed_query)
    monkeypatch.setattr(
        "app.graph.nodes.writer._generate_writer_response",
        fake_writer_response,
    )
    monkeypatch.setattr(
        "app.graph.nodes.critic._generate_critic_verdict",
        fake_critic_verdict,
    )

    application_trace_id = f"langfuse-authorized-{marker}"
    expected_trace_id = Langfuse.create_trace_id(seed=application_trace_id)
    result = await invoke_workflow(
        {
            "trace_id": application_trace_id,
            "user_query": secret_query,
            "user_context": UserContext(
                user_id=secret_user_id,
                roles=["faculty"],
                department="Physics",
                is_authorized=True,
            ),
            "revision_count": 0,
            "evidence_packages": [],
            "audit_trace": [],
            "memory": SessionMemory(
                session_id=secret_session_id,
                recent_context=[],
            ),
        }
    )
    assert result["final_response"] == result["draft_response"]
    flush_tracing()

    required_observations = {
        "enforce-governance-policy",
        "hybrid_clause_search",
        "query-lexical-contracts",
        "query-semantic-contracts",
        "fuse-hybrid-ranks",
        "assemble-evidence",
        "validate-writer-output",
        "evaluate-grounding",
        "verify-publication-integrity",
    }
    required_scores = {
        "governance_compliance",
        "citation_validity",
        "grounding",
        "policy_compliance",
        "leakage_protection",
        "evidence_coverage",
        "publication_approved",
    }
    client = get_langfuse_client()
    fetched = None
    last_error = None
    for _ in range(30):
        try:
            fetched = await asyncio.to_thread(
                client.api.trace.get,
                trace_id=expected_trace_id,
            )
            observation_names = {item.name for item in fetched.observations}
            score_names = {item.name for item in fetched.scores}
            if (
                required_observations <= observation_names
                and required_scores <= score_names
            ):
                break
        except Exception as exc:  # eventual consistency in the external service
            last_error = exc
        await asyncio.sleep(0.5)
    if fetched is None:
        raise AssertionError("Authorized Langfuse trace was not queryable") from last_error

    observation_names = {item.name for item in fetched.observations}
    score_names = {item.name for item in fetched.scores}
    assert required_observations <= observation_names
    assert required_scores <= score_names
    assert fetched.user_id and fetched.user_id.startswith("cora-user-")
    assert fetched.session_id and fetched.session_id.startswith("cora-session-")

    observations_by_name = {item.name: item for item in fetched.observations}
    assert str(observations_by_name["hybrid_clause_search"].type).lower().endswith(
        "tool"
    )
    assert str(observations_by_name["query-lexical-contracts"].type).lower().endswith(
        "retriever"
    )
    assert str(observations_by_name["evaluate-grounding"].type).lower().endswith(
        "evaluator"
    )
    assert str(
        observations_by_name["verify-publication-integrity"].type
    ).lower().endswith("guardrail")
    assert all(
        observations_by_name[name].parent_observation_id is not None
        for name in required_observations
    )

    serialized = fetched.model_dump_json()
    for secret in (
        secret_query,
        secret_clause,
        secret_document_id,
        secret_user_id,
        secret_session_id,
        result["final_response"],
    ):
        assert secret not in serialized
