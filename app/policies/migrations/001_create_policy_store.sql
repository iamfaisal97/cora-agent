BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS cora_policy;

CREATE TABLE IF NOT EXISTS cora_policy.policy_documents (
    document_id UUID PRIMARY KEY,
    file_name TEXT NOT NULL CHECK (length(file_name) BETWEEN 1 AND 255),
    media_type TEXT NOT NULL CHECK (media_type = 'application/pdf'),
    size_bytes BIGINT NOT NULL CHECK (size_bytes > 0),
    source_sha256 CHAR(64) NOT NULL UNIQUE CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    encryption_key_id TEXT NOT NULL,
    nonce BYTEA NOT NULL CHECK (octet_length(nonce) = 12),
    ciphertext BYTEA NOT NULL CHECK (octet_length(ciphertext) >= 17),
    uploaded_by_type TEXT NOT NULL
        CHECK (uploaded_by_type IN ('user','reviewer','service','system')),
    uploaded_by_hmac CHAR(64) NOT NULL CHECK (uploaded_by_hmac ~ '^[0-9a-f]{64}$'),
    uploaded_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS cora_policy.policy_pages (
    page_id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES cora_policy.policy_documents(document_id),
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    plaintext_sha256 CHAR(64) NOT NULL CHECK (plaintext_sha256 ~ '^[0-9a-f]{64}$'),
    encryption_key_id TEXT NOT NULL,
    nonce BYTEA NOT NULL CHECK (octet_length(nonce) = 12),
    ciphertext BYTEA NOT NULL CHECK (octet_length(ciphertext) >= 17),
    warnings JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(warnings) = 'array'),
    created_at TIMESTAMPTZ NOT NULL,
    UNIQUE (document_id, page_number)
);

CREATE TABLE IF NOT EXISTS cora_policy.policy_chunks (
    chunk_id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES cora_policy.policy_documents(document_id),
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    ordinal INTEGER NOT NULL CHECK (ordinal > 0),
    section_heading TEXT,
    plaintext_sha256 CHAR(64) NOT NULL CHECK (plaintext_sha256 ~ '^[0-9a-f]{64}$'),
    encryption_key_id TEXT NOT NULL,
    nonce BYTEA NOT NULL CHECK (octet_length(nonce) = 12),
    ciphertext BYTEA NOT NULL CHECK (octet_length(ciphertext) >= 17),
    embedding vector(1024) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    UNIQUE (document_id, page_number, ordinal)
);

CREATE INDEX IF NOT EXISTS policy_chunks_document_idx
    ON cora_policy.policy_chunks(document_id, page_number, ordinal);
CREATE INDEX IF NOT EXISTS policy_chunks_embedding_hnsw_idx
    ON cora_policy.policy_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS cora_policy.policy_rule_candidates (
    candidate_id UUID PRIMARY KEY,
    source_document_ids UUID[] NOT NULL CHECK (cardinality(source_document_ids) > 0),
    created_by_hmac CHAR(64) NOT NULL CHECK (created_by_hmac ~ '^[0-9a-f]{64}$'),
    created_at TIMESTAMPTZ NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    candidate_sha256 CHAR(64) NOT NULL CHECK (candidate_sha256 ~ '^[0-9a-f]{64}$'),
    key_id TEXT NOT NULL,
    candidate_mac CHAR(64) NOT NULL CHECK (candidate_mac ~ '^[0-9a-f]{64}$'),
    candidate_payload JSONB NOT NULL CHECK (jsonb_typeof(candidate_payload) = 'object'),
    CONSTRAINT policy_candidate_identity CHECK (
        candidate_payload->>'schema_version' = 'cora.policy-candidate.v1'
        AND (candidate_payload->>'candidate_id')::uuid = candidate_id
        AND candidate_payload->>'candidate_sha256' = candidate_sha256
        AND candidate_payload->>'key_id' = key_id
        AND candidate_payload->>'candidate_mac' = candidate_mac
    )
);

CREATE TABLE IF NOT EXISTS cora_policy.policy_reviews (
    review_id UUID PRIMARY KEY,
    candidate_id UUID NOT NULL UNIQUE REFERENCES cora_policy.policy_rule_candidates(candidate_id),
    reviewer_hmac CHAR(64) NOT NULL CHECK (reviewer_hmac ~ '^[0-9a-f]{64}$'),
    decision TEXT NOT NULL CHECK (decision IN ('approved','rejected')),
    reason_sha256 CHAR(64) NOT NULL CHECK (reason_sha256 ~ '^[0-9a-f]{64}$'),
    reason_encryption_key_id TEXT NOT NULL,
    reason_nonce BYTEA NOT NULL CHECK (octet_length(reason_nonce) = 12),
    reason_ciphertext BYTEA NOT NULL CHECK (octet_length(reason_ciphertext) >= 17),
    reviewed_at TIMESTAMPTZ NOT NULL,
    approval_payload JSONB NOT NULL CHECK (jsonb_typeof(approval_payload) = 'object')
);

CREATE TABLE IF NOT EXISTS cora_policy.policy_activations (
    activation_id UUID PRIMARY KEY,
    sequence_number BIGINT NOT NULL UNIQUE CHECK (sequence_number > 0),
    candidate_id UUID NOT NULL REFERENCES cora_policy.policy_rule_candidates(candidate_id),
    previous_activation_id UUID REFERENCES cora_policy.policy_activations(activation_id),
    activated_by_hmac CHAR(64) NOT NULL CHECK (activated_by_hmac ~ '^[0-9a-f]{64}$'),
    activated_at TIMESTAMPTZ NOT NULL,
    activation_payload JSONB NOT NULL CHECK (jsonb_typeof(activation_payload) = 'object'),
    CONSTRAINT policy_activation_chain CHECK (
        (sequence_number = 1 AND previous_activation_id IS NULL)
        OR (sequence_number > 1 AND previous_activation_id IS NOT NULL)
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS policy_activations_candidate_idx
    ON cora_policy.policy_activations (candidate_id);

CREATE TABLE IF NOT EXISTS cora_policy.policy_lifecycle_events (
    event_id UUID PRIMARY KEY,
    document_id UUID REFERENCES cora_policy.policy_documents(document_id),
    candidate_id UUID REFERENCES cora_policy.policy_rule_candidates(candidate_id),
    stage TEXT NOT NULL CHECK (stage IN (
        'uploaded','parsed','indexed','compiled','reviewed','activated','failed'
    )),
    idempotency_key TEXT NOT NULL UNIQUE,
    event_payload JSONB NOT NULL CHECK (jsonb_typeof(event_payload) = 'object'),
    occurred_at TIMESTAMPTZ NOT NULL
);

CREATE OR REPLACE FUNCTION cora_policy.reject_policy_history_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'cora_policy history is append-only';
END;
$$;

DO $$
DECLARE table_name TEXT;
BEGIN
    FOREACH table_name IN ARRAY ARRAY[
        'policy_documents','policy_pages','policy_chunks','policy_rule_candidates',
        'policy_reviews','policy_activations','policy_lifecycle_events'
    ] LOOP
        EXECUTE format('DROP TRIGGER IF EXISTS reject_mutation ON cora_policy.%I', table_name);
        EXECUTE format(
            'CREATE TRIGGER reject_mutation BEFORE UPDATE OR DELETE OR TRUNCATE ON cora_policy.%I FOR EACH STATEMENT EXECUTE FUNCTION cora_policy.reject_policy_history_mutation()',
            table_name
        );
    END LOOP;
END;
$$;

REVOKE ALL ON SCHEMA cora_policy FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA cora_policy FROM PUBLIC;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA cora_policy FROM PUBLIC;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='cora_policy_writer') THEN
        GRANT USAGE ON SCHEMA cora_policy TO cora_policy_writer;
        GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA cora_policy TO cora_policy_writer;
        REVOKE UPDATE, DELETE, TRUNCATE ON ALL TABLES IN SCHEMA cora_policy FROM cora_policy_writer;
        REVOKE CREATE ON SCHEMA cora_policy FROM cora_policy_writer;
        REVOKE INSERT, UPDATE, DELETE, TRUNCATE, TRIGGER ON contract_clauses FROM cora_policy_writer;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='cora_policy_runtime') THEN
        GRANT USAGE ON SCHEMA cora_policy TO cora_policy_runtime;
        GRANT SELECT ON cora_policy.policy_rule_candidates,
            cora_policy.policy_reviews, cora_policy.policy_activations
            TO cora_policy_runtime;
        REVOKE INSERT, UPDATE, DELETE, TRUNCATE
            ON ALL TABLES IN SCHEMA cora_policy FROM cora_policy_runtime;
        REVOKE ALL ON cora_policy.policy_documents, cora_policy.policy_pages,
            cora_policy.policy_chunks, cora_policy.policy_lifecycle_events
            FROM cora_policy_runtime;
    END IF;
END;
$$;

COMMIT;
