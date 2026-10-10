"""Isolated asyncpg pool for mutable application data."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from pgvector.asyncpg import register_vector

from app.core.config import settings


_APPLICATION_TABLES = (
    "users",
    "invites",
    "sessions",
    "uploaded_documents",
    "uploaded_document_chunks",
    "workflow_runs",
    "workflow_events",
)


def _asyncpg_url(value: str) -> str:
    return value.replace("postgresql+asyncpg://", "postgresql://", 1)


async def _register_codecs(connection: asyncpg.Connection) -> None:
    await connection.set_type_codec(
        "jsonb",
        schema="pg_catalog",
        encoder=json.dumps,
        decoder=json.loads,
        format="text",
    )
    await register_vector(connection)


async def _initialize_application_connection(
    connection: asyncpg.Connection,
) -> None:
    required = await connection.fetchval(
        """
        SELECT bool_and(to_regclass('cora_app.' || name) IS NOT NULL)
        FROM unnest($1::text[]) AS required(name)
        """,
        list(_APPLICATION_TABLES),
    )
    if not required:
        raise RuntimeError("Required application database tables are missing")

    role = await connection.fetchrow(
        """
        SELECT r.rolsuper, r.rolcreatedb, r.rolcreaterole,
               r.rolreplication, r.rolbypassrls,
               has_database_privilege(current_user, current_database(), 'CREATE') AS db_create,
               has_schema_privilege(current_user, 'cora_app', 'CREATE') AS schema_create,
               EXISTS (
                   SELECT 1 FROM pg_class c
                   JOIN pg_namespace n ON n.oid = c.relnamespace
                   WHERE n.nspname = 'cora_app'
                     AND c.relname = ANY($1::text[])
                     AND c.relowner = r.oid
               ) AS owns_table
        FROM pg_roles r
        WHERE r.rolname = current_user
        """,
        list(_APPLICATION_TABLES),
    )
    if role is None:
        raise RuntimeError("Application runtime role could not be inspected")
    forbidden_role_flags = (
        "rolsuper",
        "rolcreatedb",
        "rolcreaterole",
        "rolreplication",
        "rolbypassrls",
        "db_create",
        "schema_create",
        "owns_table",
    )
    if any(bool(role[name]) for name in forbidden_role_flags):
        raise RuntimeError("Application runtime role has administrative privileges")

    privilege_rows = await connection.fetch(
        """
        SELECT table_name, privilege_type
        FROM information_schema.role_table_grants
        WHERE grantee = current_user AND table_schema = 'cora_app'
          AND table_name = ANY($1::text[])
        """,
        list(_APPLICATION_TABLES),
    )
    actual = {
        (row["table_name"], row["privilege_type"].upper())
        for row in privilege_rows
    }
    required_by_table = {
        "users": ("SELECT", "INSERT", "UPDATE"),
        "invites": ("SELECT", "INSERT", "UPDATE"),
        "sessions": ("SELECT", "INSERT", "UPDATE", "DELETE"),
        "uploaded_documents": ("SELECT", "INSERT", "UPDATE", "DELETE"),
        "uploaded_document_chunks": ("SELECT", "INSERT", "UPDATE", "DELETE"),
        "workflow_runs": ("SELECT", "INSERT", "UPDATE"),
        "workflow_events": ("SELECT", "INSERT"),
    }
    expected = {
        (table, privilege)
        for table, privileges in required_by_table.items()
        for privilege in privileges
    }
    if actual != expected:
        raise RuntimeError(
            "Application runtime table privileges do not match the required contract"
        )
    await _register_codecs(connection)


class ApplicationDatabasePool:
    def __init__(self) -> None:
        self._pool: asyncpg.Pool | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._pool is not None:
            return
        async with self._lock:
            if self._pool is not None:
                return
            url = settings.APP_DATABASE_URL.strip()
            if not url:
                raise RuntimeError("Application database URL is not configured")
            self._pool = await asyncpg.create_pool(
                dsn=_asyncpg_url(url),
                min_size=settings.APP_DATABASE_MIN_POOL_SIZE,
                max_size=settings.APP_DATABASE_MAX_POOL_SIZE,
                timeout=settings.APP_DATABASE_CONNECT_TIMEOUT_SECONDS,
                command_timeout=settings.APP_DATABASE_COMMAND_TIMEOUT_SECONDS,
                ssl=(
                    None
                    if settings.APP_DATABASE_SSL_MODE == "disable"
                    else settings.APP_DATABASE_SSL_MODE
                ),
                server_settings={"application_name": "cora-application-runtime"},
                init=_initialize_application_connection,
            )

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[asyncpg.Connection]:
        await self.connect()
        if self._pool is None:
            raise RuntimeError("Application database pool was not initialized")
        async with self._pool.acquire() as connection:
            yield connection

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


application_database_pool = ApplicationDatabasePool()
