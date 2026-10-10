"""Bounded embedding generation for uploaded-document chunks."""

from __future__ import annotations

from app.core.config import settings
from app.core.embedding_input import embed_within_context
from app.core.gateway import retry_gateway_call
from app.observability.tracing import observed_operation, trace_metadata
from app.retrieval.semantic import get_embedding_client


async def _embed_batch(batch: list[str]) -> list[tuple[float, ...]]:
    response = await retry_gateway_call(
        lambda: get_embedding_client().embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=batch,
            name="embed-uploaded-document",
            metadata={"cora_component": "document"},
        ),
        operation_name="Uploaded document embedding",
        telemetry_component="document",
    )
    if len(response.data) != len(batch):
        raise RuntimeError("Embedding gateway returned the wrong vector count")
    ordered = sorted(response.data, key=lambda item: item.index)
    if [item.index for item in ordered] != list(range(len(batch))):
        raise RuntimeError("Embedding gateway returned invalid vector indexes")
    vectors: list[tuple[float, ...]] = []
    for item in ordered:
        vector = tuple(float(value) for value in item.embedding)
        if len(vector) != settings.EMBEDDING_DIMENSIONS:
            raise RuntimeError(
                "Embedding gateway returned the wrong document vector dimension"
            )
        vectors.append(vector)
    return vectors


async def embed_document_texts(
    texts: tuple[str, ...],
) -> tuple[tuple[float, ...], ...]:
    if not texts or any(not text.strip() for text in texts):
        raise ValueError("Document embedding input must contain nonblank text")
    vectors: list[tuple[float, ...]] = []
    with observed_operation(
        "embed-uploaded-document",
        "embedding",
        input_metadata=trace_metadata("document", input_record_count=len(texts)),
    ) as observation:
        for offset in range(0, len(texts), settings.APP_UPLOAD_EMBEDDING_BATCH_SIZE):
            batch = texts[offset : offset + settings.APP_UPLOAD_EMBEDDING_BATCH_SIZE]
            vectors.extend(await embed_within_context(batch, _embed_batch))
        observation.update(
            trace_metadata("document", outcome="success", result_count=len(vectors))
        )
    return tuple(vectors)
