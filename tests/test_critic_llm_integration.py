"""Opt-in structured-output check against the configured Critic LLM gateway."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from app.evidence.assembler import EvidenceAssembler
from app.graph.nodes.critic import _generate_critic_verdict
from app.graph.state import (
    AccessScope,
    GovernanceMetadata,
    UserContext,
    WriterMetadata,
)
from app.retrieval.models import ContractClauseRecord


pytestmark = [
    pytest.mark.llm_integration,
    pytest.mark.skipif(
        os.getenv("RUN_LLM_INTEGRATION") != "1",
        reason="set RUN_LLM_INTEGRATION=1 to test the live Critic gateway",
    ),
]


@pytest.mark.asyncio
async def test_live_critic_gateway_approves_grounded_synthetic_draft():
    record = ContractClauseRecord(
        id=1,
        document_id="synthetic-doc",
        filename="synthetic.pdf",
        document_name="Synthetic Test Agreement",
        clause_type="termination",
        clause_text="The agreement requires 30 days written notice for termination.",
        answer_label="Yes",
        source_row=2,
        source_column="Termination-Answer",
        metadata={"dataset": "synthetic"},
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    package = EvidenceAssembler().assemble([record])
    citation = package.citations[0].citation_id
    state = {
        "user_query": "What notice is required to terminate the agreement?",
        "user_context": UserContext(
            user_id="synthetic-user",
            roles=["faculty"],
            department="Physics",
            is_authorized=True,
            access_scope=AccessScope(
                accessible_departments=["Physics"],
                max_sensitivity="internal",
            ),
        ),
        "governance_metadata": GovernanceMetadata(is_compliant=True),
        "risk_level": "Low",
        "draft_response": f"The agreement requires 30 days written notice {citation}.",
        "writer_metadata": WriterMetadata(
            status="generated",
            response_type="summary",
            citations_used=(citation,),
            evidence_sufficient=True,
        ),
        "evidence_packages": [package],
        "revision_count": 0,
        "audit_trace": [],
    }

    verdict = await _generate_critic_verdict(state, package)

    assert verdict.decision == "approve"
    assert verdict.grounding_ok is True
    assert verdict.citations_ok is True
    assert verdict.policy_ok is True
    assert verdict.leakage_ok is True
