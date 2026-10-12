"""Bounded OpenAI-compatible embeddings for encrypted policy chunks."""

from __future__ import annotations

from functools import lru_cache

from langfuse.openai import AsyncOpenAI

from app.core.config import settings
from app.core.llm import llm_timeout
from app.core.embedding_input import embed_within_context
from app.core.gateway import retry_gateway_call
from app.observability.tracing import initialize_tracing, observed_operation, trace_metadata


@lru_cache
def get_policy_embedding_client() -> AsyncOpenAI:
    if not settings.EMBEDDING_API_KEY or not settings.EMBEDDING_BASE_URL:
        raise RuntimeError("Embedding gateway must be configured for policy indexing")
    initialize_tracing()
    return AsyncOpenAI(
        api_key=settings.EMBEDDING_API_KEY,
        base_url=settings.EMBEDDING_BASE_URL,
        timeout=llm_timeout(),
        max_retries=0,
    )


async def _embed_policy_batch(batch: list[str]) -> list[tuple[float, ...]]:
    response = await retry_gateway_call(
        lambda: get_policy_embedding_client().embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=batch,
            name="embed-policy-chunks",
            metadata={"cora_component": "policy"},
        ),
        operation_name="Policy chunk embedding",
        telemetry_component="policy",
    )
    if len(response.data) != len(batch):
        raise RuntimeError("Embedding gateway returned the wrong policy vector count")
    vectors: list[tuple[float, ...]] = []
    for item in response.data:
        vector = tuple(float(value) for value in item.embedding)
        if len(vector) != settings.EMBEDDING_DIMENSIONS:
            raise RuntimeError("Embedding gateway returned the wrong policy vector dimension")
        vectors.append(vector)
    return vectors


async def embed_policy_texts(texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
    if not texts or any(not text.strip() for text in texts):
        raise ValueError("Policy embedding input must contain nonblank text")
    vectors: list[tuple[float, ...]] = []
    with observed_operation(
        "embed-policy-chunks",
        "embedding",
        input_metadata=trace_metadata("policy", input_record_count=len(texts)),
    ) as observation:
        for offset in range(0, len(texts), settings.POLICY_EMBEDDING_BATCH_SIZE):
            batch = texts[offset : offset + settings.POLICY_EMBEDDING_BATCH_SIZE]
            vectors.extend(await embed_within_context(batch, _embed_policy_batch))
        observation.update(trace_metadata("policy", outcome="success", result_count=len(vectors)))
    return tuple(vectors)
