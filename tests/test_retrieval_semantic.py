import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import httpx
from openai import APIConnectionError, AsyncOpenAI
from pgvector import Vector

from app.core.config import settings
from app.retrieval.models import GovernedRetrievalRequest
from app.retrieval.semantic import (
    embed_query,
    get_embedding_client,
    semantic_search,
)


def _make_row(row_id=1, document_id="doc-1", **overrides):
    row = {
        "id": row_id,
        "document_id": document_id,
        "filename": "contract.pdf",
        "document_name": "Master Agreement",
        "clause_type": "termination",
        "clause_text": "Termination requires 60 days notice.",
        "answer_label": "Yes",
        "source_row": 2,
        "source_column": "Termination-Answer",
        "metadata": {"dataset": "CUAD"},
        "created_at": datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc),
    }
    row.update(overrides)
    return row


class _FakeConnection:
    def __init__(self, rows):
        self._rows = rows
        self.queries = []

    async def fetch(self, query, *params):
        self.queries.append((query, params))
        return self._rows


class _FakePool:
    def __init__(self, rows):
        self._connection = _FakeConnection(rows)

    @asynccontextmanager
    async def connection(self):
        yield self._connection


def _fake_client(vectors):
    data = [SimpleNamespace(embedding=vector) for vector in vectors]
    response = SimpleNamespace(data=data)

    async def create(**kwargs):
        return response

    embeddings = SimpleNamespace(create=create)
    return SimpleNamespace(embeddings=embeddings)


def _request(**overrides) -> GovernedRetrievalRequest:
    values = {
        "query": "q",
        "allowed_departments": ["*"],
        "max_sensitivity": "restricted",
    }
    values.update(overrides)
    return GovernedRetrievalRequest(**values)


def test_get_embedding_client_raises_without_config(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_API_KEY", "")
    monkeypatch.setattr(settings, "EMBEDDING_BASE_URL", "")
    get_embedding_client.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="EMBEDDING_API_KEY"):
            get_embedding_client()
    finally:
        get_embedding_client.cache_clear()


def test_get_embedding_client_returns_client_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_API_KEY", "test-key")
    monkeypatch.setattr(settings, "EMBEDDING_BASE_URL", "https://gateway/v1")
    get_embedding_client.cache_clear()
    try:
        client = get_embedding_client()
        assert isinstance(client, AsyncOpenAI)
    finally:
        get_embedding_client.cache_clear()


@pytest.mark.asyncio
async def test_embed_query_returns_1024_dim_vector(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 1024)
    monkeypatch.setattr(
        "app.retrieval.semantic.get_embedding_client",
        lambda: _fake_client([[0.1] * 1024]),
    )
    vector = await embed_query("termination notice period")
    assert len(vector) == 1024


@pytest.mark.asyncio
async def test_embed_query_rejects_wrong_dimensions(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 1024)
    monkeypatch.setattr(
        "app.retrieval.semantic.get_embedding_client",
        lambda: _fake_client([[0.1] * 768]),
    )
    with pytest.raises(RuntimeError, match="dimensional"):
        await embed_query("termination notice period")


@pytest.mark.asyncio
async def test_embed_query_rejects_wrong_vector_count(monkeypatch):
    monkeypatch.setattr(
        "app.retrieval.semantic.get_embedding_client",
        lambda: _fake_client([[0.1] * 1024, [0.2] * 1024]),
    )
    with pytest.raises(RuntimeError, match="unexpected number"):
        await embed_query("termination notice period")


@pytest.mark.asyncio
async def test_embed_query_retries_transient_gateway_failure(monkeypatch):
    calls = 0

    async def create(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise APIConnectionError(
                request=httpx.Request("POST", "https://gateway.test/v1/embeddings")
            )
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1] * 1024)]
        )

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    monkeypatch.setattr(
        "app.retrieval.semantic.get_embedding_client",
        lambda: client,
    )
    monkeypatch.setattr(settings, "GATEWAY_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(settings, "GATEWAY_RETRY_BASE_DELAY_SECONDS", 0)
    monkeypatch.setattr(settings, "GATEWAY_RETRY_MAX_DELAY_SECONDS", 0)

    vector = await embed_query("termination notice period")

    assert len(vector) == 1024
    assert calls == 2


@pytest.mark.asyncio
async def test_semantic_search_orders_by_distance_and_binds_vector(monkeypatch):
    fake_pool = _FakePool([_make_row(distance=0.25)])
    monkeypatch.setattr("app.retrieval.semantic.database_pool", fake_pool)

    async def fake_embed_query(query):
        return [0.1] * 1024

    monkeypatch.setattr("app.retrieval.semantic.embed_query", fake_embed_query)
    request = _request(query="termination notice period", limit=5)
    records = await semantic_search(request)
    assert len(records) == 1
    assert records[0].distance == 0.25
    query, params = fake_pool._connection.queries[0]
    assert "embedding <=> $1 AS distance" in query
    # Governed filters apply inside the materialized CTE, before exact
    # ranking; ordering the table by distance would let the HNSW index drop
    # filtered matches.
    assert "WITH candidates AS MATERIALIZED" in query
    assert "ORDER BY distance ASC, id ASC" in query
    assert "ORDER BY embedding" not in query
    assert isinstance(params[0], Vector)
    assert params[-1] == 5


@pytest.mark.asyncio
async def test_semantic_search_param_numbering_starts_at_two(monkeypatch):
    fake_pool = _FakePool([])
    monkeypatch.setattr("app.retrieval.semantic.database_pool", fake_pool)

    async def fake_embed_query(query):
        return [0.1] * 1024

    monkeypatch.setattr("app.retrieval.semantic.embed_query", fake_embed_query)
    request = _request(clause_types=["termination"], limit=3)
    await semantic_search(request)
    query, params = fake_pool._connection.queries[0]
    assert "clause_type = ANY($2::text[])" in query
    assert "BETWEEN 0 AND $3" in query
    assert "LIMIT $4" in query
    assert isinstance(params[0], Vector)
    assert params[1] == ["termination"]
    assert params[2] == 3
    assert params[3] == 3


@pytest.mark.asyncio
async def test_semantic_search_sql_is_read_only_select(monkeypatch):
    fake_pool = _FakePool([])
    monkeypatch.setattr("app.retrieval.semantic.database_pool", fake_pool)

    async def fake_embed_query(query):
        return [0.1] * 1024

    monkeypatch.setattr("app.retrieval.semantic.embed_query", fake_embed_query)
    request = _request()
    await semantic_search(request)
    query, _ = fake_pool._connection.queries[0]
    assert "SELECT" in query.upper()
    assert not re.search(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE)\b", query.upper()
    )


@pytest.mark.asyncio
async def test_long_question_is_shortened_to_fit_the_embedding_window(monkeypatch):
    # A 3,000-character question exceeded the model's 512 tokens and failed
    # the whole search; it must instead be embedded from its leading part.
    import httpx
    from openai import BadRequestError

    sent = []

    async def create(**kwargs):
        sent.append(kwargs["input"])
        if len(kwargs["input"]) > 1_000:
            response = httpx.Response(400, request=httpx.Request("POST", "https://gateway.test/v1/embeddings"))
            message = "This model's maximum context length is 512 tokens."
            raise BadRequestError(message, response=response, body={"error": message})
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1] * 1024)])

    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 1024)
    monkeypatch.setattr(
        "app.retrieval.semantic.get_embedding_client",
        lambda: SimpleNamespace(embeddings=SimpleNamespace(create=create)),
    )

    vector = await embed_query("a" * 3_000)

    assert len(vector) == 1024
    assert len(sent[0]) == 3_000 and len(sent[-1]) <= 1_000
