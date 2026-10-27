"""LLM client factory: one cached client per selectable model.

ConfidentialMind issues a separate API key per model, so the client for a
model is built from its catalogue entry. ``llm_target`` bundles the client
with the gateway model id and any per-model request options (for example
disabling a thinking model's hidden reasoning) so call sites never read
settings directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import httpx
from openai import LengthFinishReasonError
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.observability.tracing import initialize_tracing

# The Langfuse class is a drop-in OpenAI client and preserves the SDK types.
from langfuse.openai import AsyncOpenAI


def resolved_model_id(model_id: str | None) -> str:
    """The gateway model id for a selection; unknown or empty means the default."""
    if model_id and any(entry.id == model_id for entry in settings.LLM_MODEL_CATALOG):
        return model_id
    return settings.LLM_MODEL


def model_extra_body(model_id: str | None) -> dict[str, Any] | None:
    for entry in settings.LLM_MODEL_CATALOG:
        if entry.id == model_id:
            return dict(entry.extra_body) or None
    return None


def model_json_object_mode(model_id: str | None) -> bool:
    """Whether a model must use json_object output instead of schema enforcement."""
    for entry in settings.LLM_MODEL_CATALOG:
        if entry.id == model_id:
            return entry.structured_output == "json_object"
    return False


def llm_timeout() -> httpx.Timeout:
    """Per-request budget: a short connect limit, the full limit for the reply."""
    return httpx.Timeout(
        settings.LLM_TIMEOUT_SECONDS, connect=settings.LLM_CONNECT_TIMEOUT_SECONDS
    )


@lru_cache
def _client_for(model_id: str) -> AsyncOpenAI:
    initialize_tracing()
    api_key, base_url = settings.LLM_API_KEY, settings.LLM_BASE_URL
    for entry in settings.LLM_MODEL_CATALOG:
        if entry.id == model_id:
            api_key = entry.api_key.get_secret_value()
            base_url = entry.base_url or settings.LLM_BASE_URL
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url or None,
        timeout=llm_timeout(),
        max_retries=0,
    )


def reasoning_options(effort: str, model: str) -> dict[str, Any]:
    """``reasoning_effort`` for the default model only; others may reject it."""
    if effort == "default" or model != settings.LLM_MODEL:
        return {}
    return {"reasoning_effort": effort}


def get_llm_client(model_id: str | None = None) -> AsyncOpenAI:
    """The cached asynchronous client for a model (the default when None)."""
    return _client_for(resolved_model_id(model_id))


@dataclass(frozen=True)
class LLMTarget:
    """Everything one chat call needs for the selected model."""

    client: AsyncOpenAI
    model: str
    extra_body: dict[str, Any] | None = field(default=None)
    json_object_mode: bool = False


def llm_target(model_id: str | None = None) -> LLMTarget:
    return LLMTarget(
        client=get_llm_client(model_id),
        model=resolved_model_id(model_id),
        extra_body=model_extra_body(model_id),
        json_object_mode=model_json_object_mode(model_id),
    )


# Worded as an instance, not a schema: shown a bare JSON Schema, Gemma4 copied
# the schema document back ({"description": ..., "properties": {...}}).
_SCHEMA_INSTRUCTION = (
    "\nRespond with one JSON object that is an INSTANCE of the JSON Schema below: "
    "use the property names as keys and put the values in them. Do not repeat the "
    'schema itself (no "type", "properties" or "description" keys).\nJSON Schema:\n'
)


def _validate_instance(response_format: type[BaseModel], content: str) -> BaseModel:
    """Validate the reply; accept values wrapped in a copied schema envelope.

    Some models answer {"description": ..., "properties": {<the values>}}. The
    inner object is validated against the same model, so nothing unchecked
    is accepted; anything else raises the original validation error.
    """
    try:
        return response_format.model_validate_json(content)
    except ValidationError:
        try:
            data = json.loads(content)
        except ValueError:
            raise
        inner = data.get("properties") if isinstance(data, dict) else None
        if isinstance(inner, dict):
            try:
                return response_format.model_validate(inner)
            except ValidationError:
                pass
        raise


async def parse_completion(
    target: LLMTarget,
    *,
    messages: list[dict[str, Any]],
    response_format: type[BaseModel],
    **kwargs: Any,
) -> Any:
    """Structured chat completion honouring the model's output mode.

    Returns an object whose ``choices[0].message.parsed`` holds the validated
    model, like ``beta.chat.completions.parse``. In json_object mode the schema
    is appended to the system prompt and the reply validated here; a reply cut
    off by the token limit still raises ``LengthFinishReasonError`` so callers'
    recovery paths behave identically in both modes.
    """
    if not target.json_object_mode:
        return await target.client.beta.chat.completions.parse(
            model=target.model,
            extra_body=target.extra_body,
            messages=messages,
            response_format=response_format,
            **kwargs,
        )
    prompt = [dict(message) for message in messages]
    prompt[0]["content"] = (
        prompt[0]["content"]
        + _SCHEMA_INSTRUCTION
        + json.dumps(response_format.model_json_schema(), ensure_ascii=False)
    )
    completion = await target.client.chat.completions.create(
        model=target.model,
        extra_body=target.extra_body,
        messages=prompt,
        response_format={"type": "json_object"},
        **kwargs,
    )
    choice = completion.choices[0]
    if choice.finish_reason == "length":
        raise LengthFinishReasonError(completion=completion)
    parsed = _validate_instance(response_format, choice.message.content or "")
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=choice.message.content), finish_reason=choice.finish_reason)],
        usage=completion.usage,
    )
