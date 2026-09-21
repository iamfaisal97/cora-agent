"""Shared, bounded retry policy for OpenAI-compatible gateway operations."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from openai import APIConnectionError, APIStatusError, BadRequestError, RateLimitError

from app.core.config import settings
from app.observability.models import TelemetryComponent
from app.observability.tracing import annotate_current_observation, trace_metadata


logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class GatewayRetryPolicy:
    """Deterministic retry limits for one gateway operation."""

    max_attempts: int
    base_delay_seconds: float
    max_delay_seconds: float

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay_seconds < 0 or self.max_delay_seconds < 0:
            raise ValueError("retry delays cannot be negative")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds cannot be less than base_delay_seconds")

    @classmethod
    def from_settings(cls) -> "GatewayRetryPolicy":
        return cls(
            max_attempts=settings.GATEWAY_MAX_ATTEMPTS,
            base_delay_seconds=settings.GATEWAY_RETRY_BASE_DELAY_SECONDS,
            max_delay_seconds=settings.GATEWAY_RETRY_MAX_DELAY_SECONDS,
        )

    def delay_after(self, failed_attempt: int) -> float:
        return min(
            self.base_delay_seconds * (2 ** (failed_attempt - 1)),
            self.max_delay_seconds,
        )


def is_retryable_gateway_error(exc: BaseException) -> bool:
    """Return true only for explicitly transient transport/service failures."""
    if isinstance(exc, (APIConnectionError, RateLimitError, TimeoutError)):
        return True
    return isinstance(exc, APIStatusError) and exc.status_code >= 500


def is_unsupported_response_format(exc: BadRequestError) -> bool:
    """Identify the narrow 400 response that permits JSON-mode compatibility."""
    detail = f"{exc} {exc.body!r}".lower()
    names_format = "response_format" in detail or "json_schema" in detail
    says_unsupported = "unsupported" in detail or "not support" in detail
    return names_format and says_unsupported


async def retry_gateway_call(
    operation: Callable[[], Awaitable[T]],
    *,
    operation_name: str,
    policy: GatewayRetryPolicy | None = None,
    sleeper: Callable[[float], Awaitable[None]] | None = None,
    telemetry_component: TelemetryComponent | None = None,
) -> T:
    """Run an async gateway operation with bounded exponential backoff."""
    active_policy = policy or GatewayRetryPolicy.from_settings()
    sleep = sleeper or asyncio.sleep

    for attempt in range(1, active_policy.max_attempts + 1):
        try:
            result = await operation()
            if telemetry_component is not None:
                annotate_current_observation(
                    trace_metadata(
                        telemetry_component,
                        gateway_attempt_count=attempt,
                        gateway_retried=attempt > 1,
                        gateway_exhausted=False,
                    )
                )
            return result
        except Exception as exc:
            if (
                not is_retryable_gateway_error(exc)
                or attempt >= active_policy.max_attempts
            ):
                if telemetry_component is not None:
                    annotate_current_observation(
                        trace_metadata(
                            telemetry_component,
                            error_type=type(exc).__name__,
                            gateway_attempt_count=attempt,
                            gateway_retried=attempt > 1,
                            gateway_exhausted=(
                                is_retryable_gateway_error(exc)
                                and attempt >= active_policy.max_attempts
                            ),
                        )
                    )
                raise
            delay = active_policy.delay_after(attempt)
            logger.warning(
                "%s transiently failed on attempt %d/%d (%s); retrying in %.3fs",
                operation_name,
                attempt,
                active_policy.max_attempts,
                type(exc).__name__,
                delay,
            )
            await sleep(delay)

    raise RuntimeError("unreachable gateway retry state")
