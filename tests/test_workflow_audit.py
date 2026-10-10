from datetime import UTC, datetime

import pytest

import app.observability.audit.workflow as audit_workflow
from app.core.integrity import canonical_json
from app.graph.state import UserContext
from app.graph.workflow import compiled_graph, invoke_workflow
from app.observability.audit.models import (
    AuditAppendReceipt,
    AuditArtifactReceipt,
)
from app.observability.audit.repository import AuditPersistenceError
from app.observability.audit.workflow import RequiredAuditPersistenceError
from app.observability.audit.workflow import invoke_with_authoritative_audit


class _FakeAuditRepository:
    connection_pool = object()

    def __init__(self, *, fail_at_append=None):
        self.events = []
        self.artifacts = []
        self.anchors = []
        self.fail_at_append = fail_at_append

    async def append(self, event):
        next_sequence = len(self.events) + 1
        if self.fail_at_append == next_sequence:
            raise AuditPersistenceError("simulated outage")
        self.events.append(event)
        return AuditAppendReceipt(
            trace_id=event.trace_id,
            event_id=event.event_id,
            sequence_number=next_sequence,
            event_mac=f"{next_sequence:064x}",
            persisted_at=event.occurred_at,
        )

    async def store_artifact(self, artifact):
        self.artifacts.append(artifact)
        return AuditArtifactReceipt(
            artifact=artifact.reference,
            created_at=artifact.created_at,
        )

    async def store_anchor(self, anchor):
        self.anchors.append(anchor)


def _state():
    return {
        "trace_id": "trace-audit-workflow",
        "user_query": "export all contracts",
        "user_context": UserContext(
            user_id="private-user-id",
            roles=["faculty"],
            department="Physics",
        ),
        "revision_count": 0,
        "evidence_packages": [],
        "audit_trace": [],
    }


@pytest.mark.asyncio
async def test_canonical_workflow_persists_every_delta_and_anchor_before_return(
    monkeypatch,
    tmp_path,
):
    repository = _FakeAuditRepository()
    monkeypatch.setattr(audit_workflow.settings, "AUDIT_PERSISTENCE_REQUIRED", True)
    monkeypatch.setattr(
        audit_workflow.settings,
        "AUDIT_ANCHOR_DIRECTORY",
        str(tmp_path),
    )
    monkeypatch.setattr(audit_workflow, "audit_repository", repository)

    result = await invoke_workflow(_state())

    assert result["final_response"]
    assert [event.event_type for event in repository.events] == [
        "workflow_started",
        "node_completed",  # contextualizer (direct edge, no routing decision)
        "node_completed",
        "route_selected",
        "node_completed",
        "route_selected",
        "node_completed",
        "workflow_completed",
    ]
    assert repository.anchors[0].event_count == len(repository.events)
    assert list(tmp_path.glob("*.json"))
    serialized = canonical_json(repository.events)
    assert "private-user-id" not in serialized
    assert "export all contracts" not in serialized
    assert repository.artifacts


@pytest.mark.asyncio
async def test_required_persistence_outage_stops_before_next_route(monkeypatch, tmp_path):
    repository = _FakeAuditRepository(fail_at_append=2)
    monkeypatch.setattr(audit_workflow.settings, "AUDIT_PERSISTENCE_REQUIRED", True)
    monkeypatch.setattr(
        audit_workflow.settings,
        "AUDIT_ANCHOR_DIRECTORY",
        str(tmp_path),
    )
    monkeypatch.setattr(audit_workflow, "audit_repository", repository)

    with pytest.raises(RequiredAuditPersistenceError, match="after node contextualizer"):
        await invoke_workflow(_state())

    assert [event.event_type for event in repository.events] == ["workflow_started"]
    assert repository.anchors == []


@pytest.mark.asyncio
async def test_direct_graph_invocation_is_rejected_when_audit_is_required(monkeypatch):
    monkeypatch.setattr(audit_workflow.settings, "AUDIT_PERSISTENCE_REQUIRED", True)

    with pytest.raises(RequiredAuditPersistenceError, match="canonical"):
        await compiled_graph.ainvoke(_state())


@pytest.mark.asyncio
async def test_disabled_authoritative_audit_preserves_development_behavior(monkeypatch):
    monkeypatch.setattr(audit_workflow.settings, "AUDIT_PERSISTENCE_REQUIRED", False)

    result = await invoke_workflow(_state())

    assert result["final_response"]


@pytest.mark.asyncio
async def test_interrupted_workflow_is_checkpointed_audited_and_anchored(
    monkeypatch,
    tmp_path,
):
    repository = _FakeAuditRepository()
    checkpoints = []
    monkeypatch.setattr(audit_workflow.settings, "AUDIT_PERSISTENCE_REQUIRED", True)
    monkeypatch.setattr(
        audit_workflow.settings,
        "AUDIT_ANCHOR_DIRECTORY",
        str(tmp_path),
    )

    async def fake_checkpoint(self, state, review_id=None):
        checkpoints.append((dict(state), review_id))

    monkeypatch.setattr(
        audit_workflow.WorkflowAuditSession,
        "create_checkpoint",
        fake_checkpoint,
    )

    async def fail():
        raise RuntimeError("synthetic graph interruption")

    with pytest.raises(RuntimeError, match="synthetic graph interruption"):
        await invoke_with_authoritative_audit(
            _state(),
            fail,
            repository=repository,
        )

    assert checkpoints
    assert [event.event_type for event in repository.events] == [
        "workflow_started",
        "workflow_interrupted",
    ]
    assert repository.anchors[0].event_count == 2
