"""Embedding inputs that exceed the model's 512-token window.

Character-bounded chunks can exceed the token limit when the text is dense
(redacted legal language, financial tables). One such chunk used to fail its
whole batch and therefore the whole PDF upload or policy index.
"""

from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

from app.core.config import settings
from app.core.embedding_input import embed_within_context
from app.documents.embeddings import embed_document_texts

_LIMIT = 900


def _error(message: str) -> BadRequestError:
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://gateway.test/v1/embeddings")
    )
    return BadRequestError(message, response=response, body={"error": message})


_CONTEXT = "This model's maximum context length is 512 tokens."


def _fake_embed(calls):
    async def embed(batch):
        calls.append([len(text) for text in batch])
        if any(len(text) > _LIMIT for text in batch):
            raise _error(_CONTEXT)
        return [(float(len(text)),) for text in batch]

    return embed


@pytest.mark.asyncio
async def test_oversized_input_is_shortened_until_it_fits():
    calls = []

    vectors = await embed_within_context(["x" * 1400], _fake_embed(calls))

    assert len(vectors) == 1
    assert calls[0] == [1400]
    assert vectors[0][0] <= _LIMIT


@pytest.mark.asyncio
async def test_other_items_in_the_batch_keep_their_full_text_and_order():
    calls = []
    texts = ["a" * 100, "b" * 1400, "c" * 300]

    vectors = await embed_within_context(texts, _fake_embed(calls))

    assert [vector[0] for vector in vectors][0] == 100
    assert [vector[0] for vector in vectors][2] == 300
    assert vectors[1][0] <= _LIMIT


@pytest.mark.asyncio
async def test_unrelated_bad_requests_propagate_unchanged():
    async def rejected(batch):
        raise _error("invalid model name")

    with pytest.raises(BadRequestError, match="invalid model name"):
        await embed_within_context(["x" * 1400], rejected)


@pytest.mark.asyncio
async def test_shortening_is_bounded():
    async def always_too_long(batch):
        raise _error(_CONTEXT)

    with pytest.raises(BadRequestError):
        await embed_within_context(["x" * 1400], always_too_long)


@pytest.mark.asyncio
async def test_uploaded_document_with_a_dense_chunk_still_embeds(monkeypatch):
    class _Embeddings:
        def __init__(self):
            self.inputs = []

        async def create(self, **kwargs):
            self.inputs.append([len(text) for text in kwargs["input"]])
            if any(len(text) > _LIMIT for text in kwargs["input"]):
                raise _error(_CONTEXT)
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=index, embedding=[float(len(text))] * 1024)
                    for index, text in enumerate(kwargs["input"])
                ]
            )

    embeddings = _Embeddings()
    monkeypatch.setattr(
        "app.documents.embeddings.get_embedding_client",
        lambda: SimpleNamespace(embeddings=embeddings),
    )
    monkeypatch.setattr(settings, "APP_UPLOAD_EMBEDDING_BATCH_SIZE", 32)

    vectors = await embed_document_texts(("short chunk", "d" * 1400, "tail chunk"))

    assert len(vectors) == 3
    assert vectors[0][0] == len("short chunk")
    assert vectors[2][0] == len("tail chunk")
    assert vectors[1][0] <= _LIMIT
