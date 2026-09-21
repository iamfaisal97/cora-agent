from uuid import uuid4

import pytest

from app.governance.catalog import load_identity_catalog
from app.observability.audit.models import AuditActorReference
from app.policies.compiler import (
    PolicyChunkExtraction,
    PolicyCompilationError,
    ProposedRoleRule,
    compile_policy_candidate,
)
from app.policies.crypto import verify_candidate
from app.policies.models import PolicyTextChunk


def _chunk(text: str = "policy") -> PolicyTextChunk:
    return PolicyTextChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        page_number=1,
        ordinal=1,
        text=text,
        plaintext_sha256="a" * 64,
    )


@pytest.mark.asyncio
async def test_compiler_emits_a_sealed_source_bound_candidate(monkeypatch):
    chunk = _chunk()

    async def extract(_):
        return PolicyChunkExtraction(
            rules=(
                ProposedRoleRule(
                    role="faculty",
                    department_scope="own",
                    max_sensitivity="internal",
                ),
            ),
            default_rule=ProposedRoleRule(
                role="default",
                department_scope="own",
                max_sensitivity="public",
            ),
        )

    monkeypatch.setattr("app.policies.compiler._extract_chunk", extract)
    candidate = await compile_policy_candidate(
        (chunk,),
        source_document_ids=(chunk.document_id,),
        actor=AuditActorReference(actor_type="user", actor_id_hmac="b" * 64),
        catalog=load_identity_catalog(),
    )

    assert verify_candidate(candidate.model_dump(mode="json")) is True
    assert candidate.rules.roles["faculty"].source_chunk_ids == (chunk.chunk_id,)
    assert candidate.rules.default.source_chunk_ids == (chunk.chunk_id,)


@pytest.mark.asyncio
async def test_compiler_records_conflicting_rules_and_blocks_approval_input(monkeypatch):
    chunks = (_chunk("one"), _chunk("two"))
    chunks = (
        chunks[0],
        chunks[1].model_copy(update={"document_id": chunks[0].document_id}),
    )

    async def extract(chunk):
        sensitivity = "internal" if chunk.text == "one" else "confidential"
        return PolicyChunkExtraction(
            rules=(
                ProposedRoleRule(
                    role="faculty",
                    department_scope="own",
                    max_sensitivity=sensitivity,
                ),
            ),
            default_rule=(
                ProposedRoleRule(
                    role="default",
                    department_scope="own",
                    max_sensitivity="public",
                )
                if chunk.text == "one"
                else None
            ),
        )

    monkeypatch.setattr("app.policies.compiler._extract_chunk", extract)
    candidate = await compile_policy_candidate(
        chunks,
        source_document_ids=(chunks[0].document_id,),
        actor=AuditActorReference(actor_type="user", actor_id_hmac="c" * 64),
    )

    assert len(candidate.conflicts) == 1
    assert candidate.conflicts[0].rule_path == "roles.faculty"


@pytest.mark.asyncio
async def test_compiler_rejects_unknown_identity_values(monkeypatch):
    chunk = _chunk()

    async def extract(_):
        return PolicyChunkExtraction(
            rules=(
                ProposedRoleRule(
                    role="unknown_role",
                    department_scope="all",
                    max_sensitivity="restricted",
                ),
            ),
            default_rule=ProposedRoleRule(
                role="default", department_scope="own", max_sensitivity="public"
            ),
        )

    monkeypatch.setattr("app.policies.compiler._extract_chunk", extract)
    with pytest.raises(PolicyCompilationError, match="Unknown role"):
        await compile_policy_candidate(
            (chunk,),
            source_document_ids=(chunk.document_id,),
            actor=AuditActorReference(actor_type="user", actor_id_hmac="d" * 64),
        )

