"""Fail-closed authoritative audit orchestration for canonical graph execution."""

from __future__ import annotations

import asyncio
import contextvars
from datetime import datetime
from typing import Any, Mapping

from pydantic import ValidationError

from app.core.config import settings
from app.core.integrity import artifact_digest
from app.graph.state import AuditRecord, HumanReviewRequest, UserContext
from app.observability.audit.anchors import (
    AuditAnchorError,
    DirectoryAnchorSink,
    create_chain_anchor,
)
from app.observability.audit.checkpoints import (
    CheckpointRepository,
    checkpoint_identity,
)
from app.observability.audit.crypto import encrypt_audit_artifact
from app.observability.audit.integrity import audit_reference_hmac
from app.observability.audit.models import (
    AuditActorReference,
    AuditCheckpoint,
    AuditEventDraft,
    AuditRecordReference,
    HumanReviewQueueItem,
    utc_now,
)
from app.observability.audit.repository import (
    AuditPersistenceError,
    AuditRepository,
    audit_repository,
)
from app.observability.audit.reviews import HumanReviewRepository


class RequiredAuditPersistenceError(RuntimeError):
    """Raised when publication must stop because authoritative audit failed."""


_ARTIFACT_FIELDS = {
    "draft_response": "writer_draft",
    "critic_verdict": "critic_verdict",
    "final_response": "final_response",
    "human_review_request": "human_review_request",
}


def _timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("AuditRecord timestamp must include a timezone")
    return parsed


def _event_type(record: AuditRecord) -> str:
    action = record.action.lower()
    if "fail" in action or "error" in action:
        return "node_failed"
    return "node_completed"


class WorkflowAuditSession:
    """Persist each graph delta before routing or publication can continue."""

    def __init__(
        self,
        initial_state: Mapping[str, Any],
        repository: AuditRepository,
        anchor_sink: DirectoryAnchorSink,
        *,
        clock=utc_now,
    ) -> None:
        self.repository = repository
        self.review_repository = HumanReviewRepository(repository, clock=clock)
        self.checkpoint_repository = CheckpointRepository(repository, clock=clock)
        self.anchor_sink = anchor_sink
        self.clock = clock
        self.trace_id = str(initial_state.get("trace_id") or "")
        self.actor = self._actor(initial_state)
        self.latest_state: dict[str, Any] = dict(initial_state)

    @staticmethod
    def _actor(state: Mapping[str, Any]) -> AuditActorReference:
        try:
            user = UserContext.model_validate(state.get("user_context"))
            return AuditActorReference(
                actor_type="user",
                actor_id_hmac=audit_reference_hmac("actor", user.user_id),
            )
        except (ValidationError, AttributeError, TypeError):
            return AuditActorReference(
                actor_type="system",
                actor_id_hmac=audit_reference_hmac("actor", "cora-system"),
            )

    async def start(self) -> None:
        if not self.trace_id:
            raise RequiredAuditPersistenceError(
                "Canonical workflow requires a trace_id for durable auditing"
            )
        await self.repository.append(
            AuditEventDraft(
                trace_id=self.trace_id,
                occurred_at=self.clock(),
                actor=self.actor,
                event_type="workflow_started",
                action="Governed contract workflow started",
                idempotency_key=f"{self.trace_id}:workflow:started",
            )
        )

    async def _store_artifact(
        self,
        value: object,
        artifact_type: str,
    ):
        encrypted = encrypt_audit_artifact(
            value,
            trace_id=self.trace_id,
            artifact_type=artifact_type,
            created_at=self.clock(),
        )
        return (await self.repository.store_artifact(encrypted)).artifact

    async def persist_node_result(
        self,
        node_name: str,
        state: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> None:
        records = result.get("audit_trace")
        if not isinstance(records, (list, tuple)) or not records:
            raise RequiredAuditPersistenceError(
                f"Node {node_name} did not emit a durable AuditRecord"
            )
        prior_count = len(state.get("audit_trace", ()))
        merged = dict(state)
        merged.update(result)
        merged["audit_trace"] = [*state.get("audit_trace", ()), *records]
        self.latest_state = merged

        evidence_reference = None
        if node_name == "evidence" and result.get("evidence_packages"):
            evidence_reference = await self._store_artifact(
                result["evidence_packages"], "evidence_package"
            )

        for offset, raw_record in enumerate(records, start=1):
            record = AuditRecord.model_validate(raw_record)
            if record.node_name != node_name:
                raise RequiredAuditPersistenceError(
                    "AuditRecord node name does not match executing node"
                )
            artifact_references = []
            if evidence_reference is not None:
                artifact_references.append(evidence_reference)
            for field, artifact_type in _ARTIFACT_FIELDS.items():
                value = result.get(field)
                expected_digest = record.artifact_digests.get(field)
                if value is None or expected_digest is None:
                    continue
                if artifact_digest(value) != expected_digest:
                    raise RequiredAuditPersistenceError(
                        f"Audit artifact digest mismatch for {field}"
                    )
                artifact_references.append(
                    await self._store_artifact(value, artifact_type)
                )
            record_references = tuple(
                AuditRecordReference(
                    record_id_hmac=audit_reference_hmac("record", record_id)
                )
                for record_id in dict.fromkeys(record.records_accessed)
            )
            ordinal = prior_count + offset
            event = AuditEventDraft(
                trace_id=self.trace_id,
                occurred_at=_timestamp(record.timestamp),
                actor=self.actor,
                event_type=_event_type(record),
                node_name=node_name,
                action=record.action,
                tools_invoked=tuple(record.tools_invoked),
                policy_decisions=tuple(record.policy_decisions),
                record_references=record_references,
                artifact_references=tuple(artifact_references),
                idempotency_key=f"{self.trace_id}:node:{ordinal}:{node_name}",
            )
            await self.repository.append(event)

        if node_name == "human_review":
            await self._persist_human_review(merged)

    async def persist_route(
        self,
        source_node: str,
        route: str,
        state: Mapping[str, Any],
    ) -> None:
        ordinal = len(state.get("audit_trace", ()))
        await self.repository.append(
            AuditEventDraft(
                trace_id=self.trace_id,
                occurred_at=self.clock(),
                actor=AuditActorReference(
                    actor_type="system",
                    actor_id_hmac=audit_reference_hmac("actor", "cora-router"),
                ),
                event_type="route_selected",
                node_name=source_node,
                action="Workflow route selected",
                policy_decisions=(f"route={route}",),
                idempotency_key=(
                    f"{self.trace_id}:route:{source_node}:{ordinal}:"
                    f"{state.get('revision_count', 0)}"
                ),
            )
        )

    async def _persist_human_review(self, state: Mapping[str, Any]) -> None:
        request = HumanReviewRequest.model_validate(state.get("human_review_request"))
        request_reference = await self._store_artifact(
            request, "human_review_request"
        )
        item = HumanReviewQueueItem(
            review_id=request.review_id,
            trace_id=self.trace_id,
            request_artifact=request_reference,
            request_digest=artifact_digest(request),
            status="pending",
            requested_at=request.requested_at,
            version=1,
        )
        await self.review_repository.enqueue(
            item,
            AuditEventDraft(
                trace_id=self.trace_id,
                occurred_at=request.requested_at,
                actor=self.actor,
                event_type="human_review_requested",
                node_name="human_review",
                action="Human review durably queued",
                policy_decisions=tuple(request.issues),
                artifact_references=(request_reference,),
                idempotency_key=f"{self.trace_id}:review:{request.review_id}:queued",
            ),
        )
        await self.create_checkpoint(state, review_id=request.review_id)

    async def create_checkpoint(
        self,
        state: Mapping[str, Any],
        *,
        review_id: str | None = None,
    ) -> AuditCheckpoint:
        state_digest = artifact_digest(state)
        reference = await self._store_artifact(state, "checkpoint")
        created_at = self.clock()
        checkpoint = AuditCheckpoint(
            checkpoint_id=checkpoint_identity(self.trace_id, state_digest),
            source_trace_id=self.trace_id,
            state_artifact=reference,
            state_digest=state_digest,
            status="interrupted",
            review_id=review_id,
            created_at=created_at,
            version=1,
        )
        event = AuditEventDraft(
            trace_id=self.trace_id,
            occurred_at=created_at,
            actor=self.actor,
            event_type="checkpoint_created",
            action="Encrypted workflow checkpoint created",
            policy_decisions=(
                "human_review_checkpoint"
                if review_id is not None
                else "interrupted_workflow_checkpoint",
            ),
            artifact_references=(reference,),
            idempotency_key=(
                f"{self.trace_id}:checkpoint:{checkpoint.checkpoint_id}:created"
            ),
        )
        return await self.checkpoint_repository.create(checkpoint, event)

    async def interrupt(self, error: BaseException) -> None:
        if isinstance(error, (AuditPersistenceError, RequiredAuditPersistenceError)):
            return
        await self.create_checkpoint(self.latest_state)
        receipt = await self.repository.append(
            AuditEventDraft(
                trace_id=self.trace_id,
                occurred_at=self.clock(),
                actor=self.actor,
                event_type="workflow_interrupted",
                action="Workflow interrupted before a terminal outcome",
                policy_decisions=(f"error_type={type(error).__name__}",),
                idempotency_key=f"{self.trace_id}:workflow:interrupted",
            )
        )
        anchor = create_chain_anchor(
            trace_id=self.trace_id,
            event_count=receipt.sequence_number,
            head_event_mac=receipt.event_mac,
            anchored_at=self.clock(),
        )
        await self.anchor_sink.publish(anchor)
        await self.repository.store_anchor(anchor)

    async def complete(self, result: Mapping[str, Any]) -> None:
        final_response = result.get("final_response")
        references = ()
        if isinstance(final_response, str):
            references = (
                await self._store_artifact(final_response, "final_response"),
            )
        receipt = await self.repository.append(
            AuditEventDraft(
                trace_id=self.trace_id,
                occurred_at=self.clock(),
                actor=self.actor,
                event_type="workflow_completed",
                action="Governed contract workflow reached a terminal outcome",
                policy_decisions=(
                    "response_present=true"
                    if isinstance(final_response, str)
                    else "response_present=false",
                ),
                artifact_references=references,
                idempotency_key=f"{self.trace_id}:workflow:completed",
            )
        )
        anchor = create_chain_anchor(
            trace_id=self.trace_id,
            event_count=receipt.sequence_number,
            head_event_mac=receipt.event_mac,
            anchored_at=self.clock(),
        )
        await self.anchor_sink.publish(anchor)
        await self.repository.store_anchor(anchor)


_CURRENT_SESSION: contextvars.ContextVar[WorkflowAuditSession | None] = (
    contextvars.ContextVar("cora_workflow_audit_session", default=None)
)


def current_workflow_audit_session() -> WorkflowAuditSession | None:
    return _CURRENT_SESSION.get()


def require_workflow_audit_session() -> WorkflowAuditSession | None:
    session = current_workflow_audit_session()
    if settings.AUDIT_PERSISTENCE_REQUIRED and session is None:
        raise RequiredAuditPersistenceError(
            "Required audit persistence is missing from canonical workflow execution"
        )
    return session


async def invoke_with_authoritative_audit(
    initial_state: Mapping[str, Any],
    invoke,
    *,
    repository: AuditRepository | None = None,
) -> dict[str, Any]:
    """Run one workflow and withhold its response until audit and anchor commit."""
    if not settings.AUDIT_PERSISTENCE_REQUIRED:
        return await invoke()
    resolved_repository = repository or audit_repository
    if not settings.AUDIT_ANCHOR_DIRECTORY.strip():
        raise RequiredAuditPersistenceError(
            "AUDIT_ANCHOR_DIRECTORY is required when persistence is required"
        )
    session = WorkflowAuditSession(
        initial_state,
        resolved_repository,
        DirectoryAnchorSink(settings.AUDIT_ANCHOR_DIRECTORY),
    )
    try:
        await session.start()
    except Exception as exc:
        raise RequiredAuditPersistenceError(
            f"Authoritative audit start failed: {type(exc).__name__}"
        ) from exc
    token = _CURRENT_SESSION.set(session)
    graph_completed = False
    try:
        result = await invoke()
        graph_completed = True
        await session.complete(result)
        return result
    except BaseException as exc:
        try:
            await asyncio.shield(session.interrupt(exc))
        except (AuditPersistenceError, AuditAnchorError):
            pass
        if isinstance(exc, asyncio.CancelledError):
            raise
        if isinstance(exc, RequiredAuditPersistenceError):
            raise
        if graph_completed or isinstance(
            exc, (AuditPersistenceError, AuditAnchorError)
        ):
            raise RequiredAuditPersistenceError(
                f"Authoritative audit persistence failed: {type(exc).__name__}"
            ) from exc
        raise
    finally:
        _CURRENT_SESSION.reset(token)
