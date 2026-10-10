import pytest

from app.application.database import (
    _APPLICATION_TABLES,
    ApplicationDatabasePool,
    _initialize_application_connection,
)


def _expected_privileges():
    mutable = {
        "users": ("SELECT", "INSERT", "UPDATE"),
        "invites": ("SELECT", "INSERT", "UPDATE"),
        "sessions": ("SELECT", "INSERT", "UPDATE", "DELETE"),
        "uploaded_documents": ("SELECT", "INSERT", "UPDATE", "DELETE"),
        "uploaded_document_chunks": ("SELECT", "INSERT", "UPDATE", "DELETE"),
        "workflow_runs": ("SELECT", "INSERT", "UPDATE"),
        "workflow_events": ("SELECT", "INSERT"),
    }
    return [
        {"table_name": table, "privilege_type": privilege}
        for table, privileges in mutable.items()
        for privilege in privileges
    ]


class _Connection:
    def __init__(self, *, tables=True, role=None, privileges=None):
        self.tables = tables
        self.role = role or {
            "rolsuper": False,
            "rolcreatedb": False,
            "rolcreaterole": False,
            "rolreplication": False,
            "rolbypassrls": False,
            "db_create": False,
            "schema_create": False,
            "owns_table": False,
        }
        self.privileges = privileges or _expected_privileges()
        self.codec_calls = []

    async def fetchval(self, query, *args):
        assert args[0] == list(_APPLICATION_TABLES)
        return self.tables

    async def fetchrow(self, query, *args):
        return self.role

    async def fetch(self, query, *args):
        return self.privileges

    async def set_type_codec(self, *args, **kwargs):
        self.codec_calls.append((args, kwargs))


@pytest.mark.asyncio
async def test_application_pool_accepts_only_exact_runtime_privileges(monkeypatch):
    connection = _Connection()
    registered = []

    async def register(value):
        registered.append(value)

    monkeypatch.setattr("app.application.database.register_vector", register)
    await _initialize_application_connection(connection)

    assert registered == [connection]
    assert len(connection.codec_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["rolsuper", "db_create", "schema_create", "owns_table"])
async def test_application_pool_rejects_administrative_runtime_role(flag):
    connection = _Connection()
    connection.role[flag] = True

    with pytest.raises(RuntimeError, match="administrative privileges"):
        await _initialize_application_connection(connection)


@pytest.mark.asyncio
async def test_application_pool_rejects_missing_or_excess_table_privileges():
    missing = _expected_privileges()[:-1]
    with pytest.raises(RuntimeError, match="privileges do not match"):
        await _initialize_application_connection(
            _Connection(privileges=missing)
        )

    excessive = _expected_privileges() + [
        {"table_name": "workflow_events", "privilege_type": "DELETE"}
    ]
    with pytest.raises(RuntimeError, match="privileges do not match"):
        await _initialize_application_connection(
            _Connection(privileges=excessive)
        )


@pytest.mark.asyncio
async def test_application_pool_rejects_missing_schema():
    with pytest.raises(RuntimeError, match="tables are missing"):
        await _initialize_application_connection(_Connection(tables=False))


@pytest.mark.asyncio
async def test_application_pool_uses_runtime_url_and_never_migration_url(monkeypatch):
    created = {}

    class _Pool:
        async def close(self):
            created["closed"] = True

    async def create_pool(**kwargs):
        created.update(kwargs)
        return _Pool()

    monkeypatch.setattr(
        "app.application.database.settings.APP_DATABASE_URL",
        "postgresql+asyncpg://runtime:runtime-secret@localhost:5432/cora_app",
    )
    monkeypatch.setattr(
        "app.application.database.settings.APP_DATABASE_MIGRATION_URL",
        "postgresql+asyncpg://migrator:migration-secret@localhost:5432/cora_app",
    )
    monkeypatch.setattr("app.application.database.asyncpg.create_pool", create_pool)

    pool = ApplicationDatabasePool()
    await pool.connect()
    await pool.close()

    assert created["dsn"].startswith("postgresql://runtime:")
    assert "migration-secret" not in created["dsn"]
    assert created["server_settings"]["application_name"] == (
        "cora-application-runtime"
    )
    assert created["closed"] is True
