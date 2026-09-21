"""Opt-in verification of the live policy control-plane PostgreSQL boundary."""

from __future__ import annotations

import os

import pytest

from app.core.config import settings
from app.policies.database import policy_runtime_pool, policy_writer_pool


pytestmark = [
    pytest.mark.policy_integration,
    pytest.mark.skipif(
        os.getenv("RUN_POLICY_POSTGRES_INTEGRATION") != "1",
        reason="set RUN_POLICY_POSTGRES_INTEGRATION=1 to verify cora_policy",
    ),
]


@pytest.mark.asyncio
async def test_live_policy_schema_roles_vector_index_and_append_only_triggers():
    if not settings.POLICY_DATABASE_READ_URL or not settings.POLICY_DATABASE_WRITE_URL:
        pytest.fail("Both policy database URLs must be configured")

    required_tables = {
        "policy_documents",
        "policy_pages",
        "policy_chunks",
        "policy_rule_candidates",
        "policy_reviews",
        "policy_activations",
        "policy_lifecycle_events",
    }
    try:
        async with policy_writer_pool.connection() as connection:
            tables = {
                row["table_name"]
                for row in await connection.fetch(
                    """
                    SELECT table_name FROM information_schema.tables
                    WHERE table_schema='cora_policy'
                    """
                )
            }
            assert required_tables <= tables
            vector_type = await connection.fetchval(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                WHERE a.attrelid='cora_policy.policy_chunks'::regclass
                  AND a.attname='embedding' AND NOT a.attisdropped
                """
            )
            assert vector_type == "vector(1024)"
            hnsw = await connection.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1 FROM pg_indexes
                    WHERE schemaname='cora_policy'
                      AND tablename='policy_chunks'
                      AND indexdef ILIKE '%USING hnsw%'
                )
                """
            )
            assert hnsw is True
            trigger_count = await connection.fetchval(
                """
                SELECT count(*) FROM pg_trigger
                WHERE tgrelid IN (
                    SELECT c.oid FROM pg_class c
                    JOIN pg_namespace n ON n.oid=c.relnamespace
                    WHERE n.nspname='cora_policy' AND c.relname = ANY($1::text[])
                ) AND tgname='reject_mutation' AND NOT tgisinternal
                """,
                list(required_tables),
            )
            assert trigger_count == len(required_tables)

        async with policy_runtime_pool.connection() as connection:
            assert await connection.fetchval(
                "SELECT current_setting('transaction_read_only')"
            ) == "on"
            assert not await connection.fetchval(
                "SELECT has_table_privilege(current_user, 'cora_policy.policy_documents', 'SELECT')"
            )
            assert await connection.fetchval(
                "SELECT has_table_privilege(current_user, 'cora_policy.policy_activations', 'SELECT')"
            )
    finally:
        await policy_writer_pool.close()
        await policy_runtime_pool.close()
