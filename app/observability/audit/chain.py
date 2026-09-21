"""Verification and external anchoring for post-workflow audit actions."""

from __future__ import annotations

from app.observability.audit.anchors import DirectoryAnchorSink, create_chain_anchor
from app.observability.audit.integrity import verify_audit_chain
from app.observability.audit.models import AuditChainAnchor, utc_now
from app.observability.audit.repository import AuditIntegrityError, AuditRepository


class AuditChainService:
    def __init__(
        self,
        repository: AuditRepository,
        anchor_sink: DirectoryAnchorSink,
        *,
        event_keys: dict[str, object],
        clock=utc_now,
    ) -> None:
        self._repository = repository
        self._anchor_sink = anchor_sink
        self._event_keys = event_keys
        self._clock = clock

    async def anchor_current_head(self, trace_id: str) -> AuditChainAnchor:
        events = await self._repository.read_trace(trace_id)
        verification = verify_audit_chain(events, keys=self._event_keys)
        if not verification.valid or verification.head_event_mac is None:
            raise AuditIntegrityError("Cannot anchor an invalid or empty audit chain")
        anchor = create_chain_anchor(
            trace_id=trace_id,
            event_count=verification.event_count,
            head_event_mac=verification.head_event_mac,
            anchored_at=self._clock(),
        )
        await self._anchor_sink.publish(anchor)
        await self._repository.store_anchor(anchor)
        return anchor

    async def latest_external_anchor(
        self,
        trace_id: str,
    ) -> AuditChainAnchor | None:
        return await self._anchor_sink.read_latest(trace_id)
