"""Request-scoped, content-free workflow event delivery."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar, Token
from typing import Literal


EventType = Literal[
    "run_started",
    "node_started",
    "node_completed",
    "route_selected",
    "run_completed",
    "run_failed",
]
EventStatus = Literal["started", "succeeded", "failed", "blocked"]
WorkflowEventSink = Callable[
    [EventType, str | None, EventStatus, dict[str, object]],
    Awaitable[None],
]


_EVENT_SINK: ContextVar[WorkflowEventSink | None] = ContextVar(
    "cora_workflow_event_sink", default=None
)


def bind_workflow_event_sink(sink: WorkflowEventSink | None) -> Token:
    return _EVENT_SINK.set(sink)


def reset_workflow_event_sink(token: Token) -> None:
    _EVENT_SINK.reset(token)


async def emit_workflow_event(
    event_type: EventType,
    *,
    node_name: str | None,
    status: EventStatus,
    safe_details: dict[str, object] | None = None,
) -> None:
    sink = _EVENT_SINK.get()
    if sink is not None:
        await sink(event_type, node_name, status, safe_details or {})

