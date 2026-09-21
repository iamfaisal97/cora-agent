"""Isolated asyncpg pools for policy control-plane and runtime reads."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from pgvector.asyncpg import register_vector

from app.core.config import settings


def _asyncpg_url(value: str) -> str:
    return value.replace("postgresql+asyncpg://", "postgresql://", 1)


async def _register_codecs(connection: asyncpg.Connection) -> None:
    await connection.set_type_codec(
        "jsonb", schema="pg_catalog", encoder=json.dumps, decoder=json.loads, format="text"
    )
    await register_vector(connection)


async def _initialize_runtime_connection(connection: asyncpg.Connection) -> None:
    required = await connection.fetchval(
        """
        SELECT bool_and(to_regclass(name) IS NOT NULL)
        FROM unnest(ARRAY[
            'cora_policy.policy_rule_candidates',
            'cora_policy.policy_reviews',
            'cora_policy.policy_activations'
        ]) AS required(name)
        """
    )
    if not required:
        raise RuntimeError("Required policy runtime tables are missing")
    read_only = await connection.fetchval(
        "SELECT current_setting('transaction_read_only')"
    )
    if read_only != "on":
        raise RuntimeError("Policy runtime session is not read-only")
    privileges = await connection.fetchrow(
        """
        SELECT
            (
                SELECT bool_or(
                    has_table_privilege(current_user, table_name, privilege)
                )
                FROM unnest(ARRAY[
                    'cora_policy.policy_rule_candidates',
                    'cora_policy.policy_reviews',
                    'cora_policy.policy_activations'
                ]) AS tables(table_name)
                CROSS JOIN unnest(
                    ARRAY['INSERT','UPDATE','DELETE','TRUNCATE']
                ) AS p(privilege)
            ) AS can_mutate,
            has_table_privilege(
                current_user, 'cora_policy.policy_activations', 'SELECT'
            ) AS can_read_active,
            has_table_privilege(
                current_user, 'cora_policy.policy_documents', 'SELECT'
            ) AS can_read_documents,
            has_table_privilege(
                current_user, 'cora_policy.policy_chunks', 'SELECT'
            ) AS can_read_chunks
        """
    )
    if privileges is None or not privileges["can_read_active"]:
        raise RuntimeError("Policy runtime role lacks active-policy read access")
    if privileges["can_mutate"]:
        raise RuntimeError("Policy runtime role has forbidden mutation privileges")
    if privileges["can_read_documents"] or privileges["can_read_chunks"]:
        raise RuntimeError("Policy runtime role can read protected source policy content")
    await _register_codecs(connection)


async def _initialize_writer_connection(connection: asyncpg.Connection) -> None:
    required = await connection.fetchval(
        "SELECT to_regclass('cora_policy.policy_documents') IS NOT NULL"
    )
    if not required:
        raise RuntimeError("Required policy control-plane tables are missing")
    contract_mutation = await connection.fetchval(
        """
        SELECT bool_or(has_table_privilege(current_user, 'contract_clauses', privilege))
        FROM unnest(ARRAY['INSERT','UPDATE','DELETE','TRUNCATE','TRIGGER']) AS p(privilege)
        """
    )
    if contract_mutation:
        raise RuntimeError("Policy writer has forbidden contract-table privileges")
    privileges = await connection.fetchrow(
        """
        SELECT r.rolsuper, r.rolcreatedb, r.rolcreaterole,
               has_database_privilege(current_user, current_database(), 'CREATE') AS db_create,
               has_schema_privilege(current_user, 'cora_policy', 'CREATE') AS schema_create,
               has_table_privilege(current_user, 'cora_policy.policy_documents', 'SELECT') AS can_select,
               has_table_privilege(current_user, 'cora_policy.policy_documents', 'INSERT') AS can_insert,
               c.relowner = r.oid AS table_owner
        FROM pg_roles r
        CROSS JOIN pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE r.rolname = current_user
          AND n.nspname = 'cora_policy'
          AND c.relname = 'policy_documents'
        """
    )
    if privileges is None or not privileges["can_select"] or not privileges["can_insert"]:
        raise RuntimeError("Policy writer lacks required control-plane privileges")
    forbidden = (
        "rolsuper",
        "rolcreatedb",
        "rolcreaterole",
        "db_create",
        "schema_create",
        "table_owner",
    )
    if any(bool(privileges[key]) for key in forbidden):
        raise RuntimeError("Policy writer has forbidden administrative privileges")
    await _register_codecs(connection)


class PolicyDatabasePool:
    def __init__(self, *, runtime: bool) -> None:
        self.runtime = runtime
        self._pool: asyncpg.Pool | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._pool is not None:
            return
        async with self._lock:
            if self._pool is not None:
                return
            url = (
                settings.POLICY_DATABASE_READ_URL
                if self.runtime
                else settings.POLICY_DATABASE_WRITE_URL
            ).strip()
            if not url:
                raise RuntimeError("Policy database URL is not configured")
            self._pool = await asyncpg.create_pool(
                dsn=_asyncpg_url(url),
                min_size=settings.POLICY_DATABASE_MIN_POOL_SIZE,
                max_size=settings.POLICY_DATABASE_MAX_POOL_SIZE,
                timeout=settings.POLICY_DATABASE_CONNECT_TIMEOUT_SECONDS,
                command_timeout=settings.POLICY_DATABASE_COMMAND_TIMEOUT_SECONDS,
                ssl=(None if settings.POLICY_DATABASE_SSL_MODE == "disable" else settings.POLICY_DATABASE_SSL_MODE),
                server_settings=(
                    {"default_transaction_read_only": "on", "application_name": "cora-policy-runtime"}
                    if self.runtime
                    else {"application_name": "cora-policy-control-plane"}
                ),
                init=(
                    _initialize_runtime_connection
                    if self.runtime
                    else _initialize_writer_connection
                ),
            )

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[asyncpg.Connection]:
        await self.connect()
        if self._pool is None:
            raise RuntimeError("Policy database pool was not initialized")
        async with self._pool.acquire() as connection:
            yield connection

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


policy_runtime_pool = PolicyDatabasePool(runtime=True)
policy_writer_pool = PolicyDatabasePool(runtime=False)
