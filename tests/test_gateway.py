import asyncio

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from app.core.gateway import GatewayRetryPolicy, retry_gateway_call


_REQUEST = httpx.Request("POST", "https://gateway.test/v1/operation")


def _status_error(error_type, status_code):
    response = httpx.Response(status_code, request=_REQUEST)
    return error_type("gateway error", response=response, body={"error": "test"})


def _no_delay_sleep(delays):
    async def sleep(delay):
        delays.append(delay)

    return sleep


@pytest.mark.asyncio
async def test_transient_failures_retry_with_bounded_exponential_backoff():
    outcomes = [
        APIConnectionError(request=_REQUEST),
        APITimeoutError(_REQUEST),
        "success",
    ]
    calls = 0
    delays = []

    async def operation():
        nonlocal calls
        outcome = outcomes[calls]
        calls += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    result = await retry_gateway_call(
        operation,
        operation_name="test operation",
        policy=GatewayRetryPolicy(3, 0.25, 0.4),
        sleeper=_no_delay_sleep(delays),
    )

    assert result == "success"
    assert calls == 3
    assert delays == [0.25, 0.4]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        _status_error(RateLimitError, 429),
        _status_error(InternalServerError, 503),
        TimeoutError("operation timed out"),
    ],
)
async def test_each_supported_transient_category_is_retried(error):
    calls = 0
    delays = []

    async def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise error
        return "success"

    result = await retry_gateway_call(
        operation,
        operation_name="test operation",
        policy=GatewayRetryPolicy(2, 0.1, 0.1),
        sleeper=_no_delay_sleep(delays),
    )

    assert result == "success"
    assert calls == 2
    assert delays == [0.1]


class _StrictPayload(BaseModel):
    value: int


def _validation_error() -> ValidationError:
    try:
        _StrictPayload(value="invalid")
    except ValidationError as exc:
        return exc
    raise AssertionError("invalid payload unexpectedly validated")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        _status_error(BadRequestError, 400),
        _validation_error(),
        RuntimeError("malformed response"),
    ],
)
async def test_client_and_validation_failures_are_never_retried(error):
    calls = 0
    delays = []

    async def operation():
        nonlocal calls
        calls += 1
        raise error

    with pytest.raises(type(error)):
        await retry_gateway_call(
            operation,
            operation_name="test operation",
            policy=GatewayRetryPolicy(3, 0.1, 0.2),
            sleeper=_no_delay_sleep(delays),
        )

    assert calls == 1
    assert delays == []


@pytest.mark.asyncio
async def test_retry_exhaustion_raises_original_error_after_bounded_attempts():
    error = APITimeoutError(_REQUEST)
    calls = 0
    delays = []

    async def operation():
        nonlocal calls
        calls += 1
        raise error

    with pytest.raises(APITimeoutError) as captured:
        await retry_gateway_call(
            operation,
            operation_name="test operation",
            policy=GatewayRetryPolicy(3, 0.1, 0.2),
            sleeper=_no_delay_sleep(delays),
        )

    assert captured.value is error
    assert calls == 3
    assert delays == [0.1, 0.2]


@pytest.mark.asyncio
async def test_gateway_retry_does_not_swallow_cancellation():
    async def operation():
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await retry_gateway_call(
            operation,
            operation_name="test operation",
            policy=GatewayRetryPolicy(3, 0, 0),
        )


@pytest.mark.asyncio
async def test_gateway_retry_exports_deterministic_attempt_outcome(monkeypatch):
    metadata = []
    calls = 0

    def capture(value):
        metadata.append(value)

    async def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise APIConnectionError(request=_REQUEST)
        return "success"

    monkeypatch.setattr("app.core.gateway.annotate_current_observation", capture)
    result = await retry_gateway_call(
        operation,
        operation_name="test operation",
        policy=GatewayRetryPolicy(2, 0, 0),
        sleeper=_no_delay_sleep([]),
        telemetry_component="planner",
    )

    assert result == "success"
    assert metadata[-1].gateway_attempt_count == 2
    assert metadata[-1].gateway_retried is True
    assert metadata[-1].gateway_exhausted is False


@pytest.mark.asyncio
async def test_gateway_retry_exports_exhaustion_without_error_content(monkeypatch):
    metadata = []
    error = APITimeoutError(_REQUEST)

    async def operation():
        raise error

    monkeypatch.setattr(
        "app.core.gateway.annotate_current_observation", metadata.append
    )
    with pytest.raises(APITimeoutError):
        await retry_gateway_call(
            operation,
            operation_name="test operation",
            policy=GatewayRetryPolicy(2, 0, 0),
            sleeper=_no_delay_sleep([]),
            telemetry_component="writer",
        )

    exported = metadata[-1].export()
    assert exported["gateway_attempt_count"] == 2
    assert exported["gateway_retried"] is True
    assert exported["gateway_exhausted"] is True
    assert exported["error_type"] == "APITimeoutError"
    assert "gateway error" not in str(exported)
