"""Read-only async PostgreSQL pool for CORA runtime retrieval."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import AsyncIterator

import asyncpg
from pgvector.asyncpg import register_vector

from app.core.config import settings


def _asyncpg_url(database_url: str) -> str:
    """Convert SQLAlchemy's asyncpg URL form to the form asyncpg accepts."""
    return database_url.replace("postgresql+asyncpg://", "postgresql://", 1)


async def _initialize_connection(connection: asyncpg.Connection) -> None:
    """Verify the read-only boundary and register codecs on each connection."""
    default_read_only = await connection.fetchval(
        "SELECT current_setting('default_transaction_read_only')"
    )
    transaction_read_only = await connection.fetchval(
        "SELECT current_setting('transaction_read_only')"
    )
    if default_read_only != "on" or transaction_read_only != "on":
        raise RuntimeError("PostgreSQL runtime session is not read-only")

    table_exists = await connection.fetchval(
        "SELECT to_regclass('contract_clauses') IS NOT NULL"
    )
    if not table_exists:
        raise RuntimeError("Required contract_clauses table is missing")

    # Every table retrieval reads must be read-only for this role; the
    # full-text passage table is optional (absent until it is loaded).
    mutation_privileges = await connection.fetchval(
        """
        SELECT COALESCE(
            array_agg(searched.name || ':' || privilege ORDER BY searched.name, privilege),
            ARRAY[]::text[]
        )
        FROM unnest(ARRAY['contract_clauses', 'contract_passages']) AS searched(name)
        CROSS JOIN unnest(
            ARRAY['DELETE', 'INSERT', 'REFERENCES', 'TRIGGER', 'TRUNCATE', 'UPDATE']
        ) AS requested(privilege)
        WHERE to_regclass(searched.name) IS NOT NULL
          AND has_table_privilege(current_user, searched.name, privilege)
        """
    )
    if mutation_privileges:
        raise RuntimeError(
            "PostgreSQL runtime role has forbidden mutation privileges: "
            + ", ".join(mutation_privileges)
        )

    await connection.set_type_codec(
        "jsonb",
        schema="pg_catalog",
        encoder=json.dumps,
        decoder=json.loads,
        format="text",
    )
    await register_vector(connection)


class DatabasePool:
    """Lazily-created asyncpg pool with a read-only transaction default."""

    def __init__(self) -> None:
        self._pool: asyncpg.Pool | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._pool is not None:
            return
        async with self._lock:
            if self._pool is not None:
                return
            if not settings.DATABASE_READONLY:
                raise RuntimeError(
                    "Runtime retrieval requires DATABASE_READONLY=true; "
                    "use the standalone ingestion script for database writes."
                )
            self._pool = await asyncpg.create_pool(
                dsn=_asyncpg_url(settings.DATABASE_URL),
                min_size=1,
                max_size=10,
                timeout=settings.DATABASE_CONNECT_TIMEOUT_SECONDS,
                command_timeout=settings.DATABASE_COMMAND_TIMEOUT_SECONDS,
                server_settings={"default_transaction_read_only": "on"},
                init=_initialize_connection,
            )

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[asyncpg.Connection]:
        await self.connect()
        if self._pool is None:  # Defensive guard for type checkers/runtime.
            raise RuntimeError("Database pool was not initialized")
        async with self._pool.acquire() as connection:
            yield connection

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


database_pool = DatabasePool()
