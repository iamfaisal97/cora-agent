"""Authoritative, content-free policy control-plane audit events."""

from __future__ import annotations

from datetime import datetime

from app.core.config import settings
from app.observability.audit.models import (
    AuditActorReference,
    AuditEventDraft,
    AuditEventType,
)
from app.observability.audit.repository import AuditRepository, audit_repository


async def append_policy_event(
    *,
    trace_id: str,
    actor: AuditActorReference,
    event_type: AuditEventType,
    action: str,
    idempotency_key: str,
    occurred_at: datetime,
    decisions: tuple[str, ...] = (),
    repository: AuditRepository = audit_repository,
) -> None:
    """Persist a policy event when authoritative auditing is required."""
    if not settings.AUDIT_PERSISTENCE_REQUIRED:
        return
    await repository.append(
        AuditEventDraft(
            trace_id=trace_id,
            occurred_at=occurred_at,
            actor=actor,
            event_type=event_type,
            action=action,
            policy_decisions=decisions,
            idempotency_key=idempotency_key,
        )
    )
