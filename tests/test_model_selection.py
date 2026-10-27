"""Model catalogue: selection reaches the answering nodes, never the Critic."""

from __future__ import annotations

from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr, ValidationError

import app.api.routes.chat as chat_module
from app.core import llm
from app.core.config import ModelCatalogEntry, Settings, settings
from tests.test_api_chat import TOKEN, authenticated_api  # noqa: F401

ALT = ModelCatalogEntry(
    id="alt-model", label="Alt 27B", provider="alibaba", api_key=SecretStr("alt-key"),
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)


@pytest.fixture
def catalogue(monkeypatch):
    monkeypatch.setattr(settings, "LLM_MODEL", "default-model")
    monkeypatch.setattr(settings, "LLM_MODEL_LABEL", "Default 120B")
    monkeypatch.setattr(settings, "LLM_MODEL_PROVIDER", "openai")
    monkeypatch.setattr(settings, "LLM_API_KEY", "default-key")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setattr(settings, "LLM_MODEL_CATALOG", [ALT])
    llm._client_for.cache_clear()
    yield
    llm._client_for.cache_clear()


def test_catalogue_rejects_duplicates_and_the_default():
    base = Settings.model_construct(LLM_MODEL="d")
    with pytest.raises(ValidationError, match="duplicate"):
        Settings.__pydantic_validator__.validate_assignment(base, "LLM_MODEL_CATALOG", [ALT, ALT])
    dup = ModelCatalogEntry(id="d", label="x", api_key=SecretStr("k"))
    with pytest.raises(ValidationError, match="default"):
        Settings.__pydantic_validator__.validate_assignment(base, "LLM_MODEL_CATALOG", [dup])


def test_each_model_gets_its_own_client_and_request_options(catalogue):
    default = llm.llm_target(None)
    alt = llm.llm_target("alt-model")
    unknown = llm.llm_target("not-in-catalogue")

    assert (default.model, default.extra_body) == ("default-model", None)
    assert default.client.api_key == "default-key"
    assert (alt.model, alt.client.api_key) == ("alt-model", "alt-key")
    assert alt.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    # Unknown ids fall back to the default rather than failing mid-answer.
    assert unknown.model == "default-model" and unknown.client is default.client


def test_options_list_default_first_and_labels(catalogue):
    assert settings.model_options() == [
        {"id": "default-model", "label": "Default 120B", "provider": "openai", "default": True},
        {"id": "alt-model", "label": "Alt 27B", "provider": "alibaba", "default": False},
    ]
    assert settings.model_label("alt-model") == "Alt 27B"
    assert settings.is_selectable_model("zzz") is False


@pytest.mark.asyncio
async def test_models_endpoint_never_exposes_keys(authenticated_api, catalogue):
    transport = httpx.ASGITransport(app=authenticated_api)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/models", headers={"authorization": f"Bearer {TOKEN}"})
    assert response.status_code == 200
    assert response.json() == [
        {"id": "default-model", "label": "Default 120B", "provider": "openai", "default": True},
        {"id": "alt-model", "label": "Alt 27B", "provider": "alibaba", "default": False},
    ]
    assert "alt-key" not in response.text and "default-key" not in response.text


@pytest.mark.asyncio
async def test_chat_validates_the_selection_and_reports_the_model_used(
    authenticated_api, catalogue, monkeypatch
):
    captured = {}

    async def fake_workflow(state):
        captured.update(state)
        return {**state, "final_response": "Planning stopped.",
                "planning_metadata": {"status": "failed", "failure_reason": "x"}}

    monkeypatch.setattr(chat_module, "invoke_workflow", fake_workflow)
    transport = httpx.ASGITransport(app=authenticated_api)
    headers = {"authorization": f"Bearer {TOKEN}"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        chosen = await client.post("/api/v1/chat", headers=headers, json={
            "message": "hi", "thread_id": str(UUID(int=9)), "model_id": "alt-model"})
        unknown = await client.post("/api/v1/chat", headers=headers, json={
            "message": "hi", "thread_id": str(UUID(int=9)), "model_id": "not-a-model"})
        stream_unknown = await client.post("/api/v1/chat/stream", headers=headers, json={
            "message": "hi", "thread_id": str(UUID(int=9)), "model_id": "not-a-model"})

    assert chosen.status_code == 200
    assert captured["model_id"] == "alt-model"
    assert chosen.json()["model"] == {"id": "alt-model", "label": "Alt 27B", "default": False}
    assert unknown.status_code == 422 and stream_unknown.status_code == 422


@pytest.mark.asyncio
async def test_planner_and_writer_use_the_selection_and_the_critic_stays_fixed(
    catalogue, monkeypatch
):
    from app.graph.nodes import critic, planner, writer
    from app.graph.nodes.planner import QueryAnalysis
    from app.graph.state import UserContext
    seen = {}

    async def analysis(query, model_id=None):
        seen["planner"] = model_id
        return QueryAnalysis(intent="lookup", retrieval_strategy="hybrid")

    monkeypatch.setattr(settings, "PLANNER_HEURISTIC_MODE", False)
    monkeypatch.setattr(planner, "_analyze_query", analysis)
    user = UserContext(user_id="u", roles=["legal"], department="Legal")
    result = await planner.planner_node(
        {"user_query": "q", "user_context": user, "audit_trace": [], "model_id": "alt-model"}
    )
    assert seen["planner"] == "alt-model"
    assert "model=alt-model" in result["audit_trace"][0].policy_decisions

    target = writer._writer_target("alt-model")
    assert target.model == "alt-model" and target.extra_body is not None
    # The Critic module has no per-model client path: it always verifies with the default.
    assert not hasattr(critic, "llm_target") and not hasattr(critic, "_target")


class _FakeCompletions:
    def __init__(self, content, finish_reason="stop"):
        self.content, self.finish_reason, self.calls = content, finish_reason, []

    async def create(self, **kwargs):
        from types import SimpleNamespace as NS
        self.calls.append(kwargs)
        return NS(choices=[NS(message=NS(content=self.content), finish_reason=self.finish_reason)], usage=None)


def _json_target(completions):
    from types import SimpleNamespace as NS
    return llm.LLMTarget(client=NS(chat=NS(completions=completions)), model="gemma", json_object_mode=True)


@pytest.mark.asyncio
async def test_json_object_mode_describes_the_schema_and_validates_the_reply():
    from app.graph.nodes.planner import QueryAnalysis

    completions = _FakeCompletions('{"intent": "lookup", "retrieval_strategy": "sql", "clause_types": ["Non-Compete"]}')
    result = await llm.parse_completion(
        _json_target(completions),
        messages=[{"role": "system", "content": "Extract intent."}, {"role": "user", "content": "q"}],
        response_format=QueryAnalysis,
        temperature=0.0,
    )

    assert result.choices[0].message.parsed.clause_types == ["Non-Compete"]
    call = completions.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert "INSTANCE of the JSON Schema" in call["messages"][0]["content"]
    assert call["messages"][1] == {"role": "user", "content": "q"}  # caller's messages untouched


@pytest.mark.asyncio
async def test_json_object_mode_keeps_the_length_and_validation_contracts():
    from openai import LengthFinishReasonError
    from app.graph.nodes.planner import QueryAnalysis

    truncated = _FakeCompletions('{"intent": "loo', finish_reason="length")
    with pytest.raises(LengthFinishReasonError):
        await llm.parse_completion(_json_target(truncated), messages=[{"role": "system", "content": "s"}], response_format=QueryAnalysis)
    invalid = _FakeCompletions('{"intent": "not-an-intent", "retrieval_strategy": "sql"}')
    with pytest.raises(ValidationError):
        await llm.parse_completion(_json_target(invalid), messages=[{"role": "system", "content": "s"}], response_format=QueryAnalysis)


def test_output_mode_is_per_model(catalogue, monkeypatch):
    gemma = ModelCatalogEntry(id="gemma", label="Gemma4 31B", api_key=SecretStr("g"), structured_output="json_object")
    monkeypatch.setattr(settings, "LLM_MODEL_CATALOG", [ALT, gemma])
    assert llm.llm_target("gemma").json_object_mode is True
    assert llm.llm_target("alt-model").json_object_mode is False
    assert llm.llm_target(None).json_object_mode is False


@pytest.mark.asyncio
async def test_values_wrapped_in_a_copied_schema_envelope_are_still_validated():
    # Gemma4 sometimes answered {"description": ..., "properties": {<values>}}.
    from app.graph.nodes.planner import QueryAnalysis

    wrapped = _FakeCompletions(
        '{"description": "Structured intent", "properties": {"intent": "lookup", "retrieval_strategy": "hybrid", "target_vendors": ["Oxbow"]}}'
    )
    result = await llm.parse_completion(_json_target(wrapped), messages=[{"role": "system", "content": "s"}], response_format=QueryAnalysis)
    assert result.choices[0].message.parsed.target_vendors == ["Oxbow"]

    wrong_inside = _FakeCompletions('{"properties": {"intent": "nonsense"}}')
    with pytest.raises(ValidationError):
        await llm.parse_completion(_json_target(wrong_inside), messages=[{"role": "system", "content": "s"}], response_format=QueryAnalysis)


def test_reasoning_effort_is_sent_only_to_the_default_model(monkeypatch):
    from app.core.config import settings
    from app.core.llm import reasoning_options

    monkeypatch.setattr(settings, "LLM_MODEL", "default-model")
    assert reasoning_options("default", "default-model") == {}
    assert reasoning_options("low", "default-model") == {"reasoning_effort": "low"}
    assert reasoning_options("low", "Qwen3.8-27B") == {}  # catalogue models never get it


@pytest.mark.asyncio
async def test_claim_verifier_passes_the_critic_reasoning_effort(monkeypatch):
    from types import SimpleNamespace

    from app.core.config import settings
    from app.graph.nodes import critic_claims

    captured = {}

    class _Completions:
        async def parse(self, **kwargs):
            captured.update(kwargs)
            review = critic_claims.ClaimReview.model_validate({"claims": []})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=review))])

    client = SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=_Completions())))
    monkeypatch.setattr(settings, "CRITIC_REASONING_EFFORT", "low")
    await critic_claims._call_verifier(client, "{}", strict_json=False)
    assert captured["reasoning_effort"] == "low"

    captured.clear()
    monkeypatch.setattr(settings, "CRITIC_REASONING_EFFORT", "default")
    await critic_claims._call_verifier(client, "{}", strict_json=False)
    assert "reasoning_effort" not in captured
