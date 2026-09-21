import pytest

from app.policies.database import (
    _initialize_runtime_connection,
    _initialize_writer_connection,
)


class _Connection:
    def __init__(self, values, rows):
        self.values = iter(values)
        self.rows = iter(rows)
        self.codec_calls = []

    async def fetchval(self, query):
        return next(self.values)

    async def fetchrow(self, query):
        return next(self.rows)

    async def set_type_codec(self, *args, **kwargs):
        self.codec_calls.append((args, kwargs))


@pytest.mark.asyncio
async def test_policy_runtime_role_is_read_only_and_cannot_read_source(monkeypatch):
    connection = _Connection(
        [True, "on"],
        [
            {
                "can_mutate": False,
                "can_read_active": True,
                "can_read_documents": False,
                "can_read_chunks": False,
            }
        ],
    )
    registered = []

    async def register(value):
        registered.append(value)

    monkeypatch.setattr("app.policies.database.register_vector", register)
    await _initialize_runtime_connection(connection)
    assert registered == [connection]
    assert len(connection.codec_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        {
            "can_mutate": True,
            "can_read_active": True,
            "can_read_documents": False,
            "can_read_chunks": False,
        },
        {
            "can_mutate": False,
            "can_read_active": True,
            "can_read_documents": True,
            "can_read_chunks": False,
        },
    ],
)
async def test_policy_runtime_rejects_excess_privilege(row):
    with pytest.raises(RuntimeError):
        await _initialize_runtime_connection(_Connection([True, "on"], [row]))


@pytest.mark.asyncio
async def test_policy_writer_can_only_write_policy_schema(monkeypatch):
    connection = _Connection(
        [True, False],
        [
            {
                "rolsuper": False,
                "rolcreatedb": False,
                "rolcreaterole": False,
                "db_create": False,
                "schema_create": False,
                "can_select": True,
                "can_insert": True,
                "table_owner": False,
            }
        ],
    )
    monkeypatch.setattr(
        "app.policies.database.register_vector", lambda connection: _async_none()
    )
    await _initialize_writer_connection(connection)


async def _async_none():
    return None


@pytest.mark.asyncio
async def test_policy_writer_rejects_contract_mutation_privilege():
    connection = _Connection([True, True], [])
    with pytest.raises(RuntimeError, match="contract-table"):
        await _initialize_writer_connection(connection)
