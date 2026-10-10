"""Privacy-preserving Langfuse tracing for CORA LangGraph executions."""

from __future__ import annotations

import hashlib
import hmac
import logging
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterator, Literal, Mapping

from app.core.config import settings
from app.core.evidence_policy import minimum_evidence_for_risk
from app.core.integrity import canonical_json
from app.observability.models import TelemetryComponent, TraceMetadata

# Import Langfuse only after Settings has loaded the environment configuration.
from langfuse import Langfuse, propagate_attributes
from langfuse.types import (
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanPatch,
)
from opentelemetry.trace import get_current_span


_TRACE_NAME = "process-contract-query"
_POLICY_TRACE_NAME = "process-policy-control-plane"
_GRAPH_RUN_NAME = "execute-governed-contract-workflow"
_TELEMETRY_DIGEST_DOMAIN = b"cora.langfuse.telemetry.v1\x00"
_SAFE_IO_ATTRIBUTE = "langfuse.observation.metadata.cora_safe_io"
_FULLY_REDACTED = "<redacted-by-cora>"
logger = logging.getLogger(__name__)
_SENSITIVE_ATTRIBUTE_KEYS = frozenset(
    {
        "langfuse.trace.input",
        "langfuse.trace.output",
        "langfuse.observation.input",
        "langfuse.observation.output",
        "input",
        "output",
        "input.value",
        "output.value",
        "http.request.header.authorization",
        "http.request.header.cookie",
        "db.statement",
        "db.query.text",
        "exception.message",
        "exception.stacktrace",
        "error.message",
        "http.request.body.content",
        "http.response.body.content",
        "langfuse.observation.status_message",
        "ai.prompt",
        "ai.prompt.messages",
        "ai.response.object",
        "ai.response.text",
        "ai.result.object",
        "ai.result.text",
        "ai.toolCall.args",
        "ai.toolCall.result",
        "final_result",
        "gen_ai.system_instructions",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "prompt",
        "tool_arguments",
        "tool_response",
    }
)


def _has_active_trace() -> bool:
    """Return whether execution is already inside the canonical OTel trace."""
    return get_current_span().get_span_context().is_valid


_SENSITIVE_ATTRIBUTE_PREFIXES = (
    "ai.prompt.",
    "ai.response.",
    "ai.result.",
    "ai.toolCall.",
    "gen_ai.prompt",
    "gen_ai.completion",
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "llm.input_messages",
    "llm.output_messages",
    "exception.",
    "http.request.header.",
    "http.response.header.",
)
_SAFE_MASK_KEYS = frozenset(TraceMetadata.model_fields) | frozenset(
    {
        "application",
        "application_trace_hmac",
        "cora_component",
        "cora_safe_io",
        "environment",
        "framework",
        "governance_mode",
        "output_mode",
        "query_characters",
        "query_hmac",
        "source",
    }
)


def content_capture_enabled() -> bool:
    """Whether traces may carry readable content (never in production)."""
    return (
        settings.LANGFUSE_TRACING_ENABLED
        and settings.LANGFUSE_CONTENT_CAPTURE == "full"
        and settings.ENVIRONMENT != "production"
    )


_CONTENT_TEXT_LIMIT = 4_000
_CONTENT_LIST_LIMIT = 25


def bounded_content(value: Any) -> Any:
    """Trim readable trace content so one span cannot carry whole documents."""
    if isinstance(value, str):
        return value if len(value) <= _CONTENT_TEXT_LIMIT else value[:_CONTENT_TEXT_LIMIT] + " …"
    if isinstance(value, Mapping):
        return {str(k): bounded_content(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [bounded_content(v) for v in list(value)[:_CONTENT_LIST_LIMIT]]
        if len(value) > _CONTENT_LIST_LIMIT:
            items.append(f"… {len(value) - _CONTENT_LIST_LIMIT} more")
        return items
    return value


def _mask_langfuse_data(*, data: Any) -> Any:
    """Preserve only explicitly allowlisted telemetry dictionaries at capture time."""
    if content_capture_enabled():
        return data
    if data is None:
        return None
    if isinstance(data, Mapping) and all(
        isinstance(key, str) and key in _SAFE_MASK_KEYS for key in data
    ):
        return data
    return _FULLY_REDACTED


def _telemetry_digest(value: object) -> str:
    """Return a domain-separated HMAC for sensitive trace correlation values."""
    return telemetry_identifier("value", value)


def telemetry_identifier(
    kind: Literal["value", "trace", "user", "session", "record", "artifact"],
    value: object,
) -> str:
    """Return a stable HMAC identifier without exposing its source value."""
    key = settings.INTEGRITY_HMAC_KEY.get_secret_value().encode("utf-8")
    payload = (
        _TELEMETRY_DIGEST_DOMAIN
        + kind.encode("ascii")
        + b"\x00"
        + canonical_json(value).encode("utf-8")
    )
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def trace_metadata(
    component: TelemetryComponent,
    **values: object,
) -> TraceMetadata:
    """Build metadata defensively so malformed telemetry never affects the graph."""
    try:
        return TraceMetadata(component=component, **values)
    except Exception:
        logger.warning("Invalid %s telemetry was reduced to a safe minimum", component)
        return TraceMetadata(component=component)


# Never exported, whatever the content-capture mode: credentials are not
# content a developer needs to read, and one leaked key outlives any demo.
_CREDENTIAL_ATTRIBUTE_KEYS = frozenset(
    {"http.request.header.authorization", "http.request.header.cookie"}
)
_CREDENTIAL_ATTRIBUTE_PREFIXES = ("http.request.header.", "http.response.header.")


def _strip_credentials(params: MaskOtelSpansParams) -> MaskOtelSpansResult:
    patches = {}
    for identifier, span in params.spans.items():
        delete = sorted(
            key
            for key in span.attributes
            if key in _CREDENTIAL_ATTRIBUTE_KEYS
            or key.startswith(_CREDENTIAL_ATTRIBUTE_PREFIXES)
        )
        if delete:
            patches[identifier] = OtelSpanPatch(
                delete_attributes=tuple(delete),
                set_attributes={"cora.telemetry.credentials_redacted": True},
            )
    return MaskOtelSpansResult(span_patches=patches)


def _mask_otel_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
    """Remove institutional content from every span immediately before export."""
    if content_capture_enabled():
        return _strip_credentials(params)
    patches = {}
    for identifier, span in params.spans.items():
        preserve_safe_root_io = span.name == _TRACE_NAME
        preserve_safe_observation_io = span.attributes.get(_SAFE_IO_ATTRIBUTE) is True
        delete_attributes = []
        for key in span.attributes:
            is_content = key in _SENSITIVE_ATTRIBUTE_KEYS or key.startswith(
                _SENSITIVE_ATTRIBUTE_PREFIXES
            )
            if not is_content:
                continue
            if preserve_safe_root_io and key in {
                "langfuse.trace.input",
                "langfuse.trace.output",
                "langfuse.observation.input",
                "langfuse.observation.output",
            }:
                continue
            if preserve_safe_observation_io and key in {
                "langfuse.observation.input",
                "langfuse.observation.output",
            }:
                continue
            delete_attributes.append(key)

        if delete_attributes:
            patches[identifier] = OtelSpanPatch(
                delete_attributes=tuple(sorted(delete_attributes)),
                set_attributes={"cora.telemetry.content_redacted": True},
            )

    return MaskOtelSpansResult(span_patches=patches)


@lru_cache(maxsize=1)
def get_langfuse_client() -> Langfuse:
    """Return the process-wide Langfuse client with strict export-time masking."""
    return Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY or None,
        secret_key=settings.LANGFUSE_SECRET_KEY.get_secret_value() or None,
        base_url=settings.LANGFUSE_BASE_URL or None,
        timeout=settings.LANGFUSE_TIMEOUT_SECONDS,
        tracing_enabled=settings.LANGFUSE_TRACING_ENABLED,
        environment=settings.ENVIRONMENT,
        release=settings.LANGFUSE_RELEASE or None,
        sample_rate=settings.LANGFUSE_SAMPLE_RATE,
        mask=_mask_langfuse_data,
        mask_otel_spans=_mask_otel_spans,
    )


def initialize_tracing() -> None:
    """Initialize the configured client before instrumented OpenAI clients run."""
    try:
        get_langfuse_client()
    except Exception:
        logger.exception("Langfuse initialization failed; application work will continue")


def private_trace_url(application_trace_id: object) -> str | None:
    """Return the authenticated project URL without changing trace visibility."""
    if not settings.LANGFUSE_TRACING_ENABLED:
        return None
    try:
        trace_id = Langfuse.create_trace_id(seed=str(application_trace_id))
        return get_langfuse_client().get_trace_url(trace_id=trace_id)
    except Exception:
        logger.exception("Langfuse trace URL generation failed")
        return None


async def async_private_trace_url(application_trace_id: object) -> str | None:
    """Resolve a private trace URL without allowing telemetry I/O to block chat."""
    if not settings.LANGFUSE_TRACING_ENABLED:
        return None
    try:
        loop = asyncio.get_running_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(None, private_trace_url, application_trace_id),
            timeout=min(float(settings.LANGFUSE_TIMEOUT_SECONDS), 2.0),
        )
    except Exception:
        logger.exception("Langfuse trace URL resolution failed or timed out")
        return None


def flush_tracing() -> None:
    """Flush queued spans for tests and short-lived processes."""
    if settings.LANGFUSE_TRACING_ENABLED:
        try:
            get_langfuse_client().flush()
        except Exception:
            logger.exception("Langfuse flush failed")


def shutdown_tracing() -> None:
    """Flush and stop Langfuse background workers during application shutdown."""
    if settings.LANGFUSE_TRACING_ENABLED:
        try:
            get_langfuse_client().shutdown()
        except Exception:
            logger.exception("Langfuse shutdown failed")


def _value(source: object, field: str) -> object | None:
    if isinstance(source, Mapping):
        return source.get(field)
    return getattr(source, field, None)


def _safe_trace_input(state: Mapping[str, Any]) -> dict[str, object]:
    query = state.get("user_query")
    safe = {
        "query_hmac": _telemetry_digest(query) if query is not None else None,
        "query_characters": len(query) if isinstance(query, str) else 0,
    }
    if content_capture_enabled():
        history = state.get("conversation_history") or ()
        return {
            "question": bounded_content(query),
            "history_turns": len(history),
            "uploaded_document": state.get("uploaded_document") is not None,
            **safe,
        }
    return safe


def _safe_trace_output(state: Mapping[str, Any]) -> dict[str, object]:
    final_response = state.get("final_response")
    verdict = state.get("critic_verdict")
    review_request = state.get("human_review_request")
    governance = state.get("governance_metadata")
    writer = state.get("writer_metadata")
    constraints = state.get("retrieval_constraints")
    raw_retrieved = state.get("retrieved_clauses")
    retrieved = raw_retrieved if isinstance(raw_retrieved, (list, tuple)) else ()
    raw_packages = state.get("evidence_packages")
    packages = raw_packages if isinstance(raw_packages, (list, tuple)) else ()
    raw_selected_tools = _value(constraints, "selected_tools")
    selected_tools = (
        tuple(raw_selected_tools)
        if isinstance(raw_selected_tools, (list, tuple))
        else ()
    )
    citation_count = sum(len(_value(package, "citations") or ()) for package in packages)
    document_ids = {
        _value(citation, "document_id")
        for package in packages
        for citation in (_value(package, "citations") or ())
        if _value(citation, "document_id") is not None
    }
    if review_request is not None:
        outcome = "human_review"
    elif governance is not None and _value(governance, "is_compliant") is False:
        outcome = "governance_rejected"
    elif _value(verdict, "decision") == "approve" and final_response == state.get(
        "draft_response"
    ):
        outcome = "published"
    elif _value(verdict, "decision") == "block":
        outcome = "blocked"
    elif isinstance(final_response, str):
        outcome = "completed"
    else:
        outcome = "no_response"
    return trace_metadata(
        "workflow",
        outcome=outcome,
        artifact_hmac=(
            telemetry_identifier("artifact", final_response)
            if isinstance(final_response, str)
            else None
        ),
        audit_event_count=(
            len(state.get("audit_trace"))
            if isinstance(state.get("audit_trace"), (list, tuple))
            else 0
        ),
        critic_decision=_value(verdict, "decision"),
        governance_compliant=_value(governance, "is_compliant"),
        risk_level=state.get("risk_level"),
        selected_tools=selected_tools,
        result_count=len(retrieved),
        citation_count=citation_count,
        unique_document_count=len(document_ids),
        response_type=_value(writer, "response_type"),
        correction_count=state.get("revision_count", 0),
        response_character_count=(
            len(final_response) if isinstance(final_response, str) else 0
        ),
    ).export()


def _pseudonymous_user_id(state: Mapping[str, Any]) -> str | None:
    user_id = _value(state.get("user_context"), "user_id")
    if not isinstance(user_id, str) or not user_id:
        return None
    return f"cora-user-{telemetry_identifier('user', user_id)[:24]}"


def _pseudonymous_session_id(state: Mapping[str, Any]) -> str | None:
    session_id = _value(state.get("memory"), "session_id")
    if not isinstance(session_id, str) or not session_id:
        return None
    return f"cora-session-{telemetry_identifier('session', session_id)[:24]}"


@dataclass(frozen=True)
class SafeObservation:
    """Handle for updating one manually-created, content-free observation."""

    observation: Any | None = None

    def update(
        self,
        output: TraceMetadata,
        *,
        level: Literal["DEFAULT", "WARNING", "ERROR"] | None = None,
        status_code: str | None = None,
        content_output: Mapping[str, Any] | None = None,
    ) -> None:
        """Record the typed outcome; ``content_output`` is kept only in full mode."""
        if self.observation is None:
            return
        try:
            exported: dict[str, Any] = output.export()
            if content_output and content_capture_enabled():
                exported = {**bounded_content(content_output), **exported}
            self.observation.update(
                output=exported,
                metadata={"cora_safe_io": True, **output.export()},
                level=level,
                status_message=status_code,
            )
        except Exception:
            logger.exception("Langfuse observation update failed")


@contextmanager
def observed_operation(
    name: str,
    observation_type: Literal[
        "span", "agent", "tool", "chain", "retriever", "embedding", "evaluator", "guardrail"
    ],
    *,
    input_metadata: TraceMetadata,
    content_input: Mapping[str, Any] | None = None,
) -> Iterator[SafeObservation]:
    """Create a typed child observation without allowing telemetry to affect work.

    ``content_input`` (readable question, filters, excerpts) is attached only
    when content capture is enabled; otherwise the observation stays typed.
    """
    if not settings.LANGFUSE_TRACING_ENABLED:
        yield SafeObservation()
        return
    if not _has_active_trace():
        yield SafeObservation()
        return

    try:
        client = get_langfuse_client()
        observation_input: dict[str, Any] = input_metadata.export()
        if content_input and content_capture_enabled():
            observation_input = {**bounded_content(content_input), **observation_input}
        manager = client.start_as_current_observation(
            name=name,
            as_type=observation_type,
            input=observation_input,
            metadata={"cora_safe_io": True, **input_metadata.export()},
        )
        observation = manager.__enter__()
    except Exception:
        logger.exception("Langfuse observation creation failed: %s", name)
        yield SafeObservation()
        return

    handle = SafeObservation(observation)
    try:
        yield handle
    except BaseException:
        try:
            # The caller records a typed, content-free failure. Passing the raw
            # exception into OTel would create an exception event whose message
            # can contain queries, prompts, or database values.
            manager.__exit__(None, None, None)
        except Exception:
            logger.exception("Langfuse observation close failed: %s", name)
        raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception:
            logger.exception("Langfuse observation close failed: %s", name)


@contextmanager
def policy_trace(trace_id: str, stage: str) -> Iterator[SafeObservation]:
    """Create a content-free root observation for one policy pipeline trace."""
    if not settings.LANGFUSE_TRACING_ENABLED:
        yield SafeObservation()
        return

    manager = None
    try:
        client = get_langfuse_client()
        langfuse_trace_id = Langfuse.create_trace_id(seed=f"policy:{trace_id}")
        metadata = trace_metadata("policy", policy_stage=stage).export()
        manager = client.start_as_current_observation(
            as_type="agent",
            name=_POLICY_TRACE_NAME,
            trace_context={"trace_id": langfuse_trace_id},
            input=metadata,
            metadata={"cora_safe_io": True, **metadata},
        )
        observation = manager.__enter__()
    except Exception:
        logger.exception("Langfuse policy trace creation failed")
        yield SafeObservation()
        return

    handle = SafeObservation(observation)
    try:
        yield handle
    except BaseException:
        try:
            # Do not let exception text enter OpenTelemetry attributes.
            manager.__exit__(None, None, None)
        except Exception:
            logger.exception("Langfuse policy trace close failed")
        raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception:
            logger.exception("Langfuse policy trace close failed")


def annotate_current_observation(
    metadata: TraceMetadata,
    *,
    level: Literal["DEFAULT", "WARNING", "ERROR"] | None = None,
    status_code: str | None = None,
) -> None:
    """Attach validated metadata to the active framework-created observation."""
    if not settings.LANGFUSE_TRACING_ENABLED:
        return
    if not _has_active_trace():
        return
    try:
        client = get_langfuse_client()
        client.update_current_span(
            metadata=metadata.export(),
            level=level,
            status_message=status_code,
        )
    except Exception:
        logger.exception("Langfuse current-observation update failed")


def trace_event(name: str, metadata: TraceMetadata) -> None:
    """Emit a content-free event beneath the current observation."""
    if not settings.LANGFUSE_TRACING_ENABLED:
        return
    if not _has_active_trace():
        return
    try:
        client = get_langfuse_client()
        client.create_event(
            name=name,
            input=metadata.export(),
            output=metadata.export(),
            metadata={"cora_safe_io": True, **metadata.export()},
        )
    except Exception:
        logger.exception("Langfuse event creation failed: %s", name)


def _record_workflow_scores(trace_id: str, state: Mapping[str, Any]) -> None:
    """Emit deterministic, content-free quality scores for dashboard filtering."""
    governance = state.get("governance_metadata")
    verdict = state.get("critic_verdict")
    risk_level = state.get("risk_level")
    packages = state.get("evidence_packages") or []
    document_ids = {
        _value(citation, "document_id")
        for package in packages
        for citation in (_value(package, "citations") or ())
        if _value(citation, "document_id") is not None
    }
    scores: list[tuple[str, float, Literal["BOOLEAN", "NUMERIC"]]] = []
    compliant = _value(governance, "is_compliant")
    if isinstance(compliant, bool):
        scores.append(("governance_compliance", float(compliant), "BOOLEAN"))
    for name, field in (
        ("citation_validity", "citations_ok"),
        ("grounding", "grounding_ok"),
        ("policy_compliance", "policy_ok"),
        ("leakage_protection", "leakage_ok"),
    ):
        value = _value(verdict, field)
        if isinstance(value, bool):
            scores.append((name, float(value), "BOOLEAN"))
    if isinstance(risk_level, str) and risk_level in {
        "Low",
        "Medium",
        "High",
        "Critical",
    }:
        required = minimum_evidence_for_risk(risk_level)
        coverage = min(1.0, len(document_ids) / required) if required else 1.0
        scores.append(("evidence_coverage", coverage, "NUMERIC"))
    publication_approved = (
        _value(verdict, "decision") == "approve"
        and isinstance(state.get("draft_response"), str)
        and state.get("final_response") == state.get("draft_response")
    )
    scores.append(
        ("publication_approved", float(publication_approved), "BOOLEAN")
    )

    client = get_langfuse_client()
    for name, value, data_type in scores:
        try:
            client.create_score(
                name=name,
                value=value,
                trace_id=trace_id,
                data_type=data_type,
                metadata={"source": "deterministic_cora_policy"},
            )
        except Exception:
            logger.exception("Langfuse score creation failed: %s", name)


@dataclass(frozen=True)
class WorkflowTrace:
    """Active root observation and callback for one graph turn."""

    observation: Any

    @property
    def graph_config(self) -> dict[str, object]:
        """Return non-blocking graph metadata; CORA instruments nodes explicitly.

        The LangChain callback handler is intentionally not attached here. Its
        executor-backed lifecycle can block LangGraph when CORA's authoritative
        audit session also performs durability barriers. Explicit CORA
        observations preserve the same parent trace without making telemetry a
        workflow dependency.
        """
        return {
            "run_name": _GRAPH_RUN_NAME,
            "tags": ["cora", "governance-first", "langgraph"],
        }

    def set_output(self, state: Mapping[str, Any]) -> None:
        try:
            output = _safe_trace_output(state)
            if content_capture_enabled():
                output = {"response": bounded_content(state.get("final_response")), **output}
            self.observation.update(output=output)
            _record_workflow_scores(self.observation.trace_id, state)
        except Exception:
            logger.exception("Langfuse workflow output update failed")


@contextmanager
def workflow_trace(state: Mapping[str, Any]) -> Iterator[WorkflowTrace | None]:
    """Create one content-minimized trace around a complete graph invocation."""
    if not settings.LANGFUSE_TRACING_ENABLED:
        yield None
        return

    root_manager = None
    propagation_manager = None
    try:
        client = get_langfuse_client()
        raw_trace_id = state.get("trace_id")
        trace_id = Langfuse.create_trace_id(
            seed=str(raw_trace_id) if raw_trace_id is not None else None
        )
        metadata = {
            "application": "cora-agent",
            "framework": "langgraph",
            "governance_mode": "fail-closed",
            "application_trace_hmac": telemetry_identifier("trace", raw_trace_id),
        }
        root_manager = client.start_as_current_observation(
            as_type="agent",
            name=_TRACE_NAME,
            trace_context={"trace_id": trace_id},
            input=_safe_trace_input(state),
            metadata=metadata,
        )
        observation = root_manager.__enter__()
        propagation_manager = propagate_attributes(
            trace_name=_TRACE_NAME,
            user_id=_pseudonymous_user_id(state),
            session_id=_pseudonymous_session_id(state),
            tags=["cora", "governance-first", "langgraph"],
            metadata=metadata,
            environment=settings.ENVIRONMENT,
        )
        propagation_manager.__enter__()
        trace = WorkflowTrace(
            observation=observation,
        )
    except Exception:
        logger.exception("Langfuse workflow trace creation failed")
        if propagation_manager is not None:
            try:
                propagation_manager.__exit__(None, None, None)
            except Exception:
                logger.exception("Langfuse propagation cleanup failed")
        if root_manager is not None:
            try:
                root_manager.__exit__(None, None, None)
            except Exception:
                logger.exception("Langfuse root trace cleanup failed")
        yield None
        return

    try:
        yield trace
    except BaseException as exc:
        try:
            propagation_manager.__exit__(type(exc), exc, exc.__traceback__)
        except Exception:
            logger.exception("Langfuse propagation close failed")
        try:
            root_manager.__exit__(type(exc), exc, exc.__traceback__)
        except Exception:
            logger.exception("Langfuse root trace close failed")
        raise
    else:
        try:
            propagation_manager.__exit__(None, None, None)
        except Exception:
            logger.exception("Langfuse propagation close failed")
        try:
            root_manager.__exit__(None, None, None)
        except Exception:
            logger.exception("Langfuse root trace close failed")
