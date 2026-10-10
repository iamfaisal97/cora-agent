"""Opt-in structured-output check against the configured Writer LLM gateway."""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone

import pytest

from app.evidence.assembler import EvidenceAssembler
from app.graph.nodes.writer import (
    _generate_writer_response,
    _materialize_writer_output,
    _normalize_writer_citations,
    _validate_writer_output,
)
from app.retrieval.models import ContractClauseRecord


pytestmark = [
    pytest.mark.llm_integration,
    pytest.mark.skipif(
        os.getenv("RUN_LLM_INTEGRATION") != "1",
        reason="set RUN_LLM_INTEGRATION=1 to test the live Writer gateway",
    ),
]


@pytest.mark.asyncio
async def test_live_writer_gateway_returns_grounded_structured_output():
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

    generated = await _generate_writer_response(
        "What notice is required to terminate the synthetic agreement?",
        package,
    )
    # Same path as the Writer node: structured claims are rendered by the
    # application, and gateway citation encodings are normalized, before
    # citation validation.
    output, _render_contract = _materialize_writer_output(generated, package)
    output = _normalize_writer_citations(output, package)

    citations = _validate_writer_output(output, package)
    assert output.evidence_sufficient is True
    assert citations == ("[doc_synthetic-doc_clause_1]",)
    # "30 days", "30-day" or "30\u2011day" (non-breaking hyphen) are all correct.
    assert re.search(r"\b30[\s\-\u2011]days?\b", output.draft_response)
