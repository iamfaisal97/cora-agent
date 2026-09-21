"""Opt-in verification for the separate authoritative audit PostgreSQL store."""

import os
from datetime import UTC, datetime
from uuid import uuid4

import asyncpg
import pytest

from app.core.config import settings
from app.observability.audit.anchors import DirectoryAnchorSink
from app.observability.audit.chain import AuditChainService
from app.observability.audit.crypto import (
    decrypt_audit_artifact,
    encrypt_audit_artifact,
)
from app.observability.audit.export import AuditExportService, verify_audit_bundle
from app.observability.audit.integrity import audit_reference_hmac
from app.observability.audit.models import (
    AuditActorReference,
    AuditEventDraft,
    AuditPrincipal,
)
from app.observability.audit.query import AuditQueryService
from app.observability.audit.repository import AuditDatabasePool, AuditRepository


pytestmark = pytest.mark.audit_integration


if os.getenv("RUN_AUDIT_POSTGRES_INTEGRATION") != "1":
    pytest.skip(
        "Set RUN_AUDIT_POSTGRES_INTEGRATION=1 to test the separate audit store",
        allow_module_level=True,
    )


@pytest.mark.asyncio
async def test_live_audit_store_complete_layer9_contract(tmp_path):
    if not settings.AUDIT_DATABASE_URL.strip():
        pytest.fail("AUDIT_DATABASE_URL must be configured for audit integration tests")

    pool = AuditDatabasePool()
    repository = AuditRepository(pool)
    trace_id = f"audit-integration-{uuid4()}"
    actor = AuditActorReference(
        actor_type="system",
        actor_id_hmac=audit_reference_hmac("actor", "audit-integration"),
    )
    draft = AuditEventDraft(
        trace_id=trace_id,
        occurred_at=datetime.now(UTC),
        actor=actor,
        event_type="workflow_started",
        action="Audit integration workflow started",
        idempotency_key=f"{trace_id}:workflow:start:1",
    )

    try:
        first = await repository.append(draft)
        duplicate = await repository.append(draft)
        encrypted = encrypt_audit_artifact(
            {"synthetic": "audit integration artifact"},
            trace_id=trace_id,
            artifact_type="writer_draft",
        )
        artifact_receipt = await repository.store_artifact(encrypted)
        duplicate_artifact = await repository.store_artifact(encrypted)
        await repository.append(
            AuditEventDraft(
                trace_id=trace_id,
                occurred_at=datetime.now(UTC),
                actor=actor,
                event_type="artifact_created",
                action="Synthetic integration artifact persisted",
                artifact_references=(artifact_receipt.artifact,),
                idempotency_key=f"{trace_id}:artifact:1",
            )
        )
        persisted_artifact = await repository.read_artifact(
            artifact_receipt.artifact.artifact_id
        )
        plaintext = decrypt_audit_artifact(
            persisted_artifact,
            keys={
                settings.AUDIT_ARTIFACT_KEY_ID: (
                    settings.AUDIT_ARTIFACT_ENCRYPTION_KEY
                )
            },
        )
        chain = AuditChainService(
            repository,
            DirectoryAnchorSink(tmp_path),
            event_keys={settings.AUDIT_HMAC_KEY_ID: settings.AUDIT_HMAC_KEY},
        )
        await chain.anchor_current_head(trace_id)
        principal = AuditPrincipal(
            actor=actor,
            roles=("audit_admin",),
            is_authorized=True,
        )
        export_service = AuditExportService(
            repository,
            chain,
            event_keys={settings.AUDIT_HMAC_KEY_ID: settings.AUDIT_HMAC_KEY},
            anchor_keys={
                settings.AUDIT_ANCHOR_KEY_ID: settings.AUDIT_ANCHOR_HMAC_KEY
            },
        )
        bundle, export_receipt, _ = await export_service.export_trace(
            trace_id,
            principal,
            reason="Layer 9 integration verification",
        )
        query = AuditQueryService(
            repository,
            DirectoryAnchorSink(tmp_path),
            event_keys={settings.AUDIT_HMAC_KEY_ID: settings.AUDIT_HMAC_KEY},
            anchor_keys={
                settings.AUDIT_ANCHOR_KEY_ID: settings.AUDIT_ANCHOR_HMAC_KEY
            },
            artifact_keys={
                settings.AUDIT_ARTIFACT_KEY_ID: (
                    settings.AUDIT_ARTIFACT_ENCRYPTION_KEY
                )
            },
        )
        events, verification, anchor = await query.verified_trace(
            trace_id,
            principal,
        )
        async with pool.connection() as connection:
            constraints = await connection.fetch(
                """
                SELECT conname
                FROM pg_constraint
                WHERE connamespace = 'cora_audit'::regnamespace
                """
            )
            triggers = {
                row["tgname"]
                for row in await connection.fetch(
                    """
                    SELECT tgname
                    FROM pg_trigger
                    WHERE tgrelid IN (
                        'cora_audit.audit_events'::regclass,
                        'cora_audit.audit_artifacts'::regclass,
                        'cora_audit.human_review_queue'::regclass,
                        'cora_audit.workflow_checkpoints'::regclass
                    ) AND NOT tgisinternal
                    """
                )
            }
            with pytest.raises(asyncpg.PostgresError):
                await connection.execute(
                    "UPDATE cora_audit.audit_events "
                    "SET event_payload = event_payload "
                    "WHERE event_id = $1",
                    first.event_id,
                )
    finally:
        await pool.close()

    assert first.duplicate is False
    assert duplicate.duplicate is True
    assert duplicate.event_id == first.event_id
    assert artifact_receipt.duplicate is False
    assert duplicate_artifact.duplicate is True
    assert b"audit integration artifact" in plaintext
    assert len(events) == 3
    assert verification.valid is True
    assert anchor.event_count == 3
    assert export_receipt.trace_id == trace_id
    assert verify_audit_bundle(bundle, key=settings.AUDIT_HMAC_KEY) is True
    constraint_names = {row["conname"] for row in constraints}
    assert "human_review_queue_state_valid" in constraint_names
    assert "workflow_checkpoint_state_valid" in constraint_names
    assert "audit_events_reject_mutation" in triggers
    assert "audit_artifacts_reject_mutation" in triggers
    assert "human_review_queue_guard_transition" in triggers
    assert "workflow_checkpoints_guard_transition" in triggers
