from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.documents.embeddings import embed_document_texts


class _Embeddings:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


@pytest.mark.asyncio
async def test_document_embeddings_are_batched_dimension_checked_and_index_ordered(
    monkeypatch,
):
    response = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[2.0] * 1024),
            SimpleNamespace(index=0, embedding=[1.0] * 1024),
        ]
    )
    embeddings = _Embeddings(response)
    monkeypatch.setattr(settings, "APP_UPLOAD_EMBEDDING_BATCH_SIZE", 2)
    monkeypatch.setattr(
        "app.documents.embeddings.get_embedding_client",
        lambda: SimpleNamespace(embeddings=embeddings),
    )

    vectors = await embed_document_texts(("first", "second"))

    assert [vector[0] for vector in vectors] == [1.0, 2.0]
    assert all(len(vector) == 1024 for vector in vectors)
    assert embeddings.calls[0]["input"] == ["first", "second"]


@pytest.mark.asyncio
async def test_document_embeddings_reject_bad_dimensions_without_partial_result(
    monkeypatch,
):
    embeddings = _Embeddings(
        SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0] * 10)])
    )
    monkeypatch.setattr(
        "app.documents.embeddings.get_embedding_client",
        lambda: SimpleNamespace(embeddings=embeddings),
    )

    with pytest.raises(RuntimeError, match="vector dimension"):
        await embed_document_texts(("first",))
