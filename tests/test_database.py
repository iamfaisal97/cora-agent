import pytest

from app.core.database import _initialize_connection


class _Connection:
    def __init__(
        self,
        *,
        default_read_only="on",
        transaction_read_only="on",
        table_exists=True,
        mutation_privileges=None,
    ):
        self.values = iter(
            [
                default_read_only,
                transaction_read_only,
                table_exists,
                mutation_privileges or [],
            ]
        )
        self.codec_calls = []

    async def fetchval(self, query):
        return next(self.values)

    async def set_type_codec(self, *args, **kwargs):
        self.codec_calls.append((args, kwargs))


@pytest.mark.asyncio
async def test_initialize_connection_verifies_boundary_and_registers_codecs(
    monkeypatch,
):
    connection = _Connection()
    vector_calls = []

    async def register(connection_arg):
        vector_calls.append(connection_arg)

    monkeypatch.setattr("app.core.database.register_vector", register)
    await _initialize_connection(connection)

    assert len(connection.codec_calls) == 1
    assert vector_calls == [connection]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "connection",
    [
        _Connection(default_read_only="off"),
        _Connection(transaction_read_only="off"),
        _Connection(table_exists=False),
        _Connection(mutation_privileges=["UPDATE"]),
    ],
)
async def test_initialize_connection_rejects_unsafe_runtime_boundary(connection):
    with pytest.raises(RuntimeError):
        await _initialize_connection(connection)
