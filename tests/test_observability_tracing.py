from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier
from pydantic import ValidationError

import app.graph.workflow as workflow_module
from app.core.config import settings
from app.observability.models import TraceMetadata
from app.observability.tracing import (
    _mask_otel_spans,
    _mask_langfuse_data,
    _record_workflow_scores,
    _safe_trace_input,
    _safe_trace_output,
    _telemetry_digest,
    observed_operation,
    telemetry_identifier,
    trace_metadata,
    workflow_trace,
)


def _span(*, name: str, attributes: dict[str, object]) -> OtelSpanData:
    return OtelSpanData(
        trace_id="1" * 32,
        span_id="2" * 16,
        parent_span_id=None,
        name=name,
        instrumentation_scope_name="langfuse",
        instrumentation_scope_version="4.15.1",
        attributes=attributes,
        resource_attributes={},
    )


def test_telemetry_digest_is_deterministic_and_keyed(monkeypatch):
    first = _telemetry_digest({"query": "confidential text"})
    second = _telemetry_digest({"query": "confidential text"})

    monkeypatch.setattr(
        settings,
        "INTEGRITY_HMAC_KEY",
        type(settings.INTEGRITY_HMAC_KEY)("another-key-with-at-least-32-characters"),
    )
    changed_key = _telemetry_digest({"query": "confidential text"})

    assert first == second
    assert changed_key != first
    assert "confidential" not in first


def test_telemetry_identifiers_are_domain_separated():
    source = {"document_id": "sensitive-document", "clause_id": 7}

    record = telemetry_identifier("record", source)
    artifact = telemetry_identifier("artifact", source)

    assert record != artifact
    assert record == telemetry_identifier("record", source)
    assert "sensitive-document" not in record


def test_trace_metadata_forbids_content_and_unsupported_tools():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        TraceMetadata(component="writer", query="raw query")

    with pytest.raises(ValidationError, match="unsupported retrieval tool"):
        TraceMetadata(component="retrieval", selected_tools=("drop_database",))


def test_capture_time_mask_preserves_only_allowlisted_telemetry():
    safe = {"component": "retrieval", "result_count": 2}

    assert _mask_langfuse_data(data=safe) == safe
    assert _mask_langfuse_data(data={"user_query": "secret"}) == (
        "<redacted-by-cora>"
    )
    assert _mask_langfuse_data(data=[{"role": "user", "content": "secret"}]) == (
        "<redacted-by-cora>"
    )


def test_defensive_metadata_builder_drops_malformed_values():
    metadata = trace_metadata(
        "retrieval",
        selected_tools=("untrusted free-form content",),
        result_count=-1,
    )

    assert metadata == TraceMetadata(component="retrieval")


def test_safe_trace_contract_uses_only_digests_counts_and_outcomes():
    state = {
        "user_query": "Show confidential termination terms",
        "final_response": "The secret contract response",
        "audit_trace": [object(), object()],
        "critic_verdict": {"decision": "approve"},
        "governance_metadata": {"is_compliant": True},
    }

    safe_input = _safe_trace_input(state)
    safe_output = _safe_trace_output(state)
    serialized = f"{safe_input}{safe_output}"

    assert safe_input["query_characters"] == len(state["user_query"])
    assert safe_output["audit_event_count"] == 2
    assert safe_output["critic_decision"] == "approve"
    assert safe_output["governance_compliant"] is True
    assert safe_output["response_character_count"] == len(
        state["final_response"]
    )
    assert "artifact_hmac" in safe_output
    assert "confidential termination" not in serialized
    assert "secret contract" not in serialized


def test_export_mask_removes_graph_and_model_content_but_keeps_operational_data():
    identifier = OtelSpanIdentifier(trace_id="1" * 32, span_id="2" * 16)
    span = _span(
        name="generate-grounded-response",
        attributes={
            "langfuse.observation.input": "raw evidence",
            "langfuse.observation.output": "raw answer",
            "gen_ai.prompt.0.content": "raw prompt",
            "gen_ai.completion.0.content": "raw completion",
            "langfuse.observation.model.name": "test-model",
            "langfuse.observation.usage_details": '{"input":10,"output":4}',
        },
    )

    result = _mask_otel_spans(
        params=MaskOtelSpansParams(spans={identifier: span})
    )
    patch = result.span_patches[identifier]

    assert patch is not None
    assert set(patch.delete_attributes) == {
        "langfuse.observation.input",
        "langfuse.observation.output",
        "gen_ai.prompt.0.content",
        "gen_ai.completion.0.content",
    }
    assert "langfuse.observation.model.name" not in patch.delete_attributes
    assert "langfuse.observation.usage_details" not in patch.delete_attributes
    assert patch.set_attributes["cora.telemetry.content_redacted"] is True


def test_export_mask_preserves_only_the_minimized_root_input_and_output():
    identifier = OtelSpanIdentifier(trace_id="1" * 32, span_id="2" * 16)
    span = _span(
        name="process-contract-query",
        attributes={
            "langfuse.trace.input": '{"query_hmac":"abc"}',
            "langfuse.trace.output": '{"outcome":"completed"}',
            "langfuse.observation.input": '{"query_hmac":"abc"}',
            "langfuse.observation.output": '{"outcome":"completed"}',
            "gen_ai.prompt.0.content": "must still be removed",
        },
    )

    result = _mask_otel_spans(
        params=MaskOtelSpansParams(spans={identifier: span})
    )
    patch = result.span_patches[identifier]

    assert patch is not None
    assert patch.delete_attributes == ("gen_ai.prompt.0.content",)


def test_export_mask_preserves_validated_child_io_but_still_removes_model_content():
    identifier = OtelSpanIdentifier(trace_id="1" * 32, span_id="2" * 16)
    span = _span(
        name="query-semantic-contracts",
        attributes={
            "langfuse.observation.metadata.cora_safe_io": True,
            "langfuse.observation.input": '{"result_count":2}',
            "langfuse.observation.output": '{"result_count":1}',
            "gen_ai.prompt.0.content": "must be removed",
        },
    )

    result = _mask_otel_spans(
        params=MaskOtelSpansParams(spans={identifier: span})
    )
    patch = result.span_patches[identifier]

    assert patch.delete_attributes == ("gen_ai.prompt.0.content",)


def test_manual_observation_is_noop_without_canonical_active_trace(monkeypatch):
    monkeypatch.setattr(settings, "LANGFUSE_TRACING_ENABLED", True)
    monkeypatch.setattr(
        "app.observability.tracing._has_active_trace", lambda: False
    )

    def must_not_create_client():
        raise AssertionError("orphan Langfuse trace was created")

    monkeypatch.setattr(
        "app.observability.tracing.get_langfuse_client", must_not_create_client
    )

    with observed_operation(
        "standalone-node",
        "span",
        input_metadata=TraceMetadata(component="workflow"),
    ) as observation:
        observation.update(TraceMetadata(component="workflow", outcome="success"))


def test_manual_observation_setup_failure_does_not_change_business_result(monkeypatch):
    monkeypatch.setattr(settings, "LANGFUSE_TRACING_ENABLED", True)
    monkeypatch.setattr(
        "app.observability.tracing._has_active_trace", lambda: True
    )
    monkeypatch.setattr(
        "app.observability.tracing.get_langfuse_client",
        lambda: SimpleNamespace(
            start_as_current_observation=lambda **kwargs: (_ for _ in ()).throw(
                RuntimeError("telemetry unavailable")
            )
        ),
    )

    with observed_operation(
        "safe-operation",
        "span",
        input_metadata=TraceMetadata(component="workflow"),
    ):
        result = "business result"

    assert result == "business result"


def test_workflow_trace_setup_failure_degrades_to_untraced_execution(monkeypatch):
    monkeypatch.setattr(settings, "LANGFUSE_TRACING_ENABLED", True)
    monkeypatch.setattr(
        "app.observability.tracing.get_langfuse_client",
        lambda: (_ for _ in ()).throw(RuntimeError("collector unavailable")),
    )

    with workflow_trace({"trace_id": "trace-1", "user_query": "query"}) as trace:
        assert trace is None


def test_workflow_scores_cover_governance_quality_and_publication(monkeypatch):
    calls = []
    client = SimpleNamespace(create_score=lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(
        "app.observability.tracing.get_langfuse_client", lambda: client
    )
    citation = SimpleNamespace(document_id="document-1")
    state = {
        "risk_level": "Low",
        "governance_metadata": SimpleNamespace(is_compliant=True),
        "evidence_packages": [SimpleNamespace(citations=(citation,))],
        "critic_verdict": SimpleNamespace(
            decision="approve",
            citations_ok=True,
            grounding_ok=True,
            policy_ok=True,
            leakage_ok=True,
        ),
        "draft_response": "approved response",
        "final_response": "approved response",
    }

    _record_workflow_scores("1" * 32, state)

    values = {call["name"]: call["value"] for call in calls}
    assert values == {
        "governance_compliance": 1.0,
        "citation_validity": 1.0,
        "grounding": 1.0,
        "policy_compliance": 1.0,
        "leakage_protection": 1.0,
        "evidence_coverage": 1.0,
        "publication_approved": 1.0,
    }
    assert all(call["trace_id"] == "1" * 32 for call in calls)


def test_workflow_trace_is_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(settings, "LANGFUSE_TRACING_ENABLED", False)

    with workflow_trace({"trace_id": "trace-1", "user_query": "query"}) as trace:
        assert trace is None


@pytest.mark.asyncio
async def test_canonical_workflow_invocation_attaches_trace_and_sets_safe_output(
    monkeypatch,
):
    class FakeObservation:
        def __init__(self):
            self.outputs = []

        def update(self, **kwargs):
            self.outputs.append(kwargs["output"])

    class FakeGraph:
        def __init__(self):
            self.calls = []

        async def ainvoke(self, state, config=None):
            self.calls.append((state, config))
            return {
                **state,
                "final_response": "sensitive response",
                "audit_trace": [object()],
            }

    observation = FakeObservation()
    trace = SimpleNamespace(
        graph_config={"callbacks": ["langfuse"], "run_name": "workflow"},
        set_output=lambda state: observation.update(output=_safe_trace_output(state)),
    )

    @contextmanager
    def fake_workflow_trace(state):
        yield trace

    graph = FakeGraph()
    monkeypatch.setattr(workflow_module, "workflow_trace", fake_workflow_trace)
    monkeypatch.setattr(workflow_module, "compiled_graph", graph)

    result = await workflow_module.invoke_workflow(
        {"trace_id": "trace-1", "user_query": "sensitive query"}
    )

    assert graph.calls[0][1] == trace.graph_config
    assert result["final_response"] == "sensitive response"
    assert observation.outputs[0]["outcome"] == "completed"
    assert "sensitive response" not in str(observation.outputs[0])
