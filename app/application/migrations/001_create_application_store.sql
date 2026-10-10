BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS cora_app;

CREATE TABLE IF NOT EXISTS cora_app.schema_migrations (
    version TEXT PRIMARY KEY CHECK (version ~ '^[0-9]{3}_[a-z0-9_]+$'),
    applied_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS cora_app.users (
    user_id UUID PRIMARY KEY,
    username_normalized TEXT NOT NULL UNIQUE
        CONSTRAINT users_username_normalized_format CHECK (
            username_normalized = lower(username_normalized)
            AND username_normalized ~ '^[a-z0-9][a-z0-9._%+@-]{1,252}[a-z0-9]$'
            AND length(username_normalized) BETWEEN 3 AND 254
            AND length(username_normalized)
                - length(replace(username_normalized, '@', '')) <= 1
        ),
    display_name TEXT NOT NULL CHECK (length(display_name) BETWEEN 1 AND 200),
    password_hash TEXT NOT NULL CHECK (length(password_hash) BETWEEN 20 AND 512),
    governance_roles TEXT[] NOT NULL CHECK (cardinality(governance_roles) > 0),
    application_roles TEXT[] NOT NULL DEFAULT ARRAY['chat_user']::TEXT[]
        CHECK (cardinality(application_roles) > 0),
    department TEXT NOT NULL CHECK (length(department) BETWEEN 1 AND 128),
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) BETWEEN 1 AND 256),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    CHECK (updated_at >= created_at)
);

CREATE TABLE IF NOT EXISTS cora_app.invites (
    invite_id UUID PRIMARY KEY,
    token_hash CHAR(64) NOT NULL UNIQUE
        CHECK (token_hash ~ '^[0-9a-f]{64}$'),
    display_name TEXT CHECK (display_name IS NULL OR length(display_name) BETWEEN 1 AND 200),
    governance_roles TEXT[] NOT NULL CHECK (cardinality(governance_roles) > 0),
    application_roles TEXT[] NOT NULL DEFAULT ARRAY['chat_user']::TEXT[]
        CHECK (cardinality(application_roles) > 0),
    department TEXT NOT NULL CHECK (length(department) BETWEEN 1 AND 128),
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) BETWEEN 1 AND 256),
    created_by_hmac CHAR(64) NOT NULL
        CHECK (created_by_hmac ~ '^[0-9a-f]{64}$'),
    created_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    redeemed_at TIMESTAMPTZ,
    redeemed_user_id UUID REFERENCES cora_app.users (user_id),
    CHECK (expires_at > created_at),
    CHECK (
        (redeemed_at IS NULL AND redeemed_user_id IS NULL)
        OR (redeemed_at IS NOT NULL AND redeemed_user_id IS NOT NULL
            AND redeemed_at >= created_at)
    )
);

CREATE INDEX IF NOT EXISTS invites_expiry_idx
    ON cora_app.invites (expires_at) WHERE redeemed_at IS NULL;

CREATE TABLE IF NOT EXISTS cora_app.sessions (
    token_hash CHAR(64) PRIMARY KEY CHECK (token_hash ~ '^[0-9a-f]{64}$'),
    user_id UUID NOT NULL REFERENCES cora_app.users (user_id) ON DELETE CASCADE,
    issued_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL,
    revoked_at TIMESTAMPTZ,
    CHECK (expires_at > issued_at),
    CHECK (last_seen_at >= issued_at),
    CHECK (revoked_at IS NULL OR revoked_at >= issued_at)
);

CREATE INDEX IF NOT EXISTS sessions_user_expiry_idx
    ON cora_app.sessions (user_id, expires_at);

CREATE TABLE IF NOT EXISTS cora_app.uploaded_documents (
    document_id UUID PRIMARY KEY,
    owner_user_id UUID NOT NULL
        REFERENCES cora_app.users (user_id) ON DELETE CASCADE,
    thread_id UUID NOT NULL,
    sanitized_filename TEXT NOT NULL
        CHECK (length(sanitized_filename) BETWEEN 1 AND 255),
    media_type TEXT NOT NULL CHECK (media_type = 'application/pdf'),
    size_bytes BIGINT NOT NULL CHECK (size_bytes BETWEEN 1 AND 52428800),
    content_sha256 CHAR(64) NOT NULL
        CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    status TEXT NOT NULL
        CHECK (status IN ('uploaded', 'indexing', 'ready', 'failed')),
    page_count INTEGER CHECK (page_count IS NULL OR page_count > 0),
    chunk_count INTEGER CHECK (chunk_count IS NULL OR chunk_count >= 0),
    failure_code TEXT CHECK (failure_code IS NULL OR length(failure_code) BETWEEN 1 AND 128),
    created_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    CHECK (expires_at > created_at),
    CHECK (
        (status IN ('uploaded', 'indexing')
            AND failure_code IS NULL)
        OR (status = 'ready'
            AND page_count IS NOT NULL AND chunk_count IS NOT NULL
            AND failure_code IS NULL)
        OR (status = 'failed' AND failure_code IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS uploaded_documents_owner_thread_idx
    ON cora_app.uploaded_documents (owner_user_id, thread_id, created_at);
CREATE INDEX IF NOT EXISTS uploaded_documents_expiry_idx
    ON cora_app.uploaded_documents (expires_at);

CREATE TABLE IF NOT EXISTS cora_app.uploaded_document_chunks (
    chunk_id UUID PRIMARY KEY,
    document_id UUID NOT NULL
        REFERENCES cora_app.uploaded_documents (document_id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    chunk_ordinal INTEGER NOT NULL CHECK (chunk_ordinal >= 0),
    section_heading TEXT
        CHECK (section_heading IS NULL OR length(section_heading) <= 500),
    chunk_text TEXT NOT NULL CHECK (length(chunk_text) BETWEEN 1 AND 20000),
    plaintext_sha256 CHAR(64) NOT NULL
        CHECK (plaintext_sha256 ~ '^[0-9a-f]{64}$'),
    embedding vector(1024) NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(section_heading, '') || ' ' || chunk_text)
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL,
    UNIQUE (document_id, page_number, chunk_ordinal)
);

CREATE INDEX IF NOT EXISTS uploaded_document_chunks_document_idx
    ON cora_app.uploaded_document_chunks (document_id, page_number, chunk_ordinal);
CREATE INDEX IF NOT EXISTS uploaded_document_chunks_embedding_hnsw_idx
    ON cora_app.uploaded_document_chunks
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS uploaded_document_chunks_search_gin_idx
    ON cora_app.uploaded_document_chunks USING gin (search_vector);

CREATE TABLE IF NOT EXISTS cora_app.workflow_runs (
    trace_id UUID PRIMARY KEY,
    owner_user_id UUID NOT NULL REFERENCES cora_app.users (user_id),
    thread_id UUID NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('running', 'completed', 'failed', 'interrupted')),
    outcome TEXT CHECK (
        outcome IS NULL OR outcome IN (
            'completed', 'governance_denied', 'insufficient_evidence',
            'blocked', 'human_review', 'failed', 'interrupted'
        )
    ),
    started_at TIMESTAMPTZ NOT NULL,
    completed_at TIMESTAMPTZ,
    CHECK (
        (status = 'running' AND outcome IS NULL AND completed_at IS NULL)
        OR (status <> 'running' AND outcome IS NOT NULL
            AND completed_at IS NOT NULL AND completed_at >= started_at)
    )
);

CREATE INDEX IF NOT EXISTS workflow_runs_owner_thread_idx
    ON cora_app.workflow_runs (owner_user_id, thread_id, started_at);

CREATE TABLE IF NOT EXISTS cora_app.workflow_events (
    event_id UUID PRIMARY KEY,
    trace_id UUID NOT NULL
        REFERENCES cora_app.workflow_runs (trace_id) ON DELETE CASCADE,
    sequence_number BIGINT NOT NULL CHECK (sequence_number > 0),
    schema_version TEXT NOT NULL CHECK (schema_version = 'cora.run-event.v1'),
    event_type TEXT NOT NULL CHECK (
        event_type IN (
            'run_started', 'node_started', 'node_completed',
            'route_selected', 'run_completed', 'run_failed'
        )
    ),
    node_name TEXT CHECK (
        node_name IS NULL OR node_name ~ '^[a-z][a-z0-9_]{0,63}$'
    ),
    status TEXT NOT NULL
        CHECK (status IN ('started', 'succeeded', 'failed', 'blocked')),
    occurred_at TIMESTAMPTZ NOT NULL,
    safe_details JSONB NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(safe_details) = 'object'),
    UNIQUE (trace_id, sequence_number)
);

CREATE INDEX IF NOT EXISTS workflow_events_trace_time_idx
    ON cora_app.workflow_events (trace_id, occurred_at);

REVOKE ALL ON SCHEMA cora_app FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA cora_app FROM PUBLIC;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cora_app_runtime') THEN
        GRANT USAGE ON SCHEMA cora_app TO cora_app_runtime;
        REVOKE CREATE ON SCHEMA cora_app FROM cora_app_runtime;
        EXECUTE format(
            'REVOKE CREATE ON DATABASE %I FROM cora_app_runtime',
            current_database()
        );

        -- Normalize any pre-existing/default grants before applying the exact
        -- runtime allowlist below. This also keeps migration bookkeeping hidden.
        REVOKE ALL ON ALL TABLES IN SCHEMA cora_app FROM cora_app_runtime;

        GRANT SELECT, INSERT, UPDATE ON cora_app.users TO cora_app_runtime;
        GRANT SELECT, INSERT, UPDATE ON cora_app.invites TO cora_app_runtime;
        GRANT SELECT, INSERT, UPDATE, DELETE ON cora_app.sessions TO cora_app_runtime;
        GRANT SELECT, INSERT, UPDATE, DELETE
            ON cora_app.uploaded_documents TO cora_app_runtime;
        GRANT SELECT, INSERT, UPDATE, DELETE
            ON cora_app.uploaded_document_chunks TO cora_app_runtime;
        GRANT SELECT, INSERT, UPDATE ON cora_app.workflow_runs TO cora_app_runtime;
        GRANT SELECT, INSERT ON cora_app.workflow_events TO cora_app_runtime;

        REVOKE TRUNCATE, REFERENCES, TRIGGER
            ON ALL TABLES IN SCHEMA cora_app FROM cora_app_runtime;
        REVOKE DELETE ON cora_app.users, cora_app.invites,
            cora_app.workflow_runs, cora_app.workflow_events FROM cora_app_runtime;

        ALTER DEFAULT PRIVILEGES FOR ROLE cora_app_migrator IN SCHEMA cora_app
            REVOKE ALL ON TABLES FROM cora_app_runtime;
    END IF;
END;
$$;

INSERT INTO cora_app.schema_migrations (version, applied_at)
VALUES ('001_create_application_store', transaction_timestamp())
ON CONFLICT (version) DO NOTHING;

COMMIT;
