from pathlib import Path


MIGRATION = Path("app/application/migrations/001_create_application_store.sql")
CLAIM_MIGRATION = Path(
    "app/application/migrations/002_single_message_document_claims.sql"
)
USERNAME_MIGRATION = Path(
    "app/application/migrations/003_email_style_usernames.sql"
)


def test_application_migration_is_versioned_and_contains_required_tables():
    sql = MIGRATION.read_text(encoding="utf-8")

    assert "001_create_application_store" in sql
    for table in (
        "users",
        "invites",
        "sessions",
        "uploaded_documents",
        "uploaded_document_chunks",
        "workflow_runs",
        "workflow_events",
    ):
        assert f"CREATE TABLE IF NOT EXISTS cora_app.{table}" in sql


def test_application_migration_defines_vector_fts_and_least_privilege_grants():
    sql = MIGRATION.read_text(encoding="utf-8")

    assert "embedding vector(1024) NOT NULL" in sql
    assert "search_vector tsvector GENERATED ALWAYS" in sql
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    assert "USING gin (search_vector)" in sql
    assert "GRANT SELECT, INSERT ON cora_app.workflow_events" in sql
    assert (
        "REVOKE ALL ON ALL TABLES IN SCHEMA cora_app FROM cora_app_runtime"
        in sql
    )
    assert "REVOKE DELETE ON cora_app.users" in sql
    assert "REVOKE CREATE ON SCHEMA cora_app FROM cora_app_runtime" in sql
    assert "contract_clauses" not in sql


def test_claim_migration_is_versioned_and_enforces_single_use_lifecycle():
    sql = CLAIM_MIGRATION.read_text(encoding="utf-8")

    assert "002_single_message_document_claims" in sql
    assert "claimed_trace_id UUID" in sql
    assert "claimed_at TIMESTAMPTZ" in sql
    assert "status = 'claimed'" in sql
    assert "uploaded_documents_claimed_trace_idx" in sql
    assert "WHERE claimed_trace_id IS NOT NULL" in sql


def test_username_migration_supports_normalized_email_style_usernames():
    sql = USERNAME_MIGRATION.read_text(encoding="utf-8")

    assert "003_email_style_usernames" in sql
    assert "users_username_normalized_format" in sql
    assert "lower(username_normalized)" in sql
    assert "replace(username_normalized, '@', '')" in sql
