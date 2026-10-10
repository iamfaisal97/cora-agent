BEGIN;

ALTER TABLE cora_app.uploaded_documents
    ADD COLUMN IF NOT EXISTS claimed_trace_id UUID,
    ADD COLUMN IF NOT EXISTS claimed_at TIMESTAMPTZ;

ALTER TABLE cora_app.uploaded_documents
    DROP CONSTRAINT IF EXISTS uploaded_documents_status_check;
ALTER TABLE cora_app.uploaded_documents
    ADD CONSTRAINT uploaded_documents_status_check
    CHECK (status IN ('uploaded', 'indexing', 'ready', 'claimed', 'failed'));

ALTER TABLE cora_app.uploaded_documents
    DROP CONSTRAINT IF EXISTS uploaded_documents_check1;

DO $$
DECLARE
    constraint_name TEXT;
BEGIN
    FOR constraint_name IN
        SELECT conname
        FROM pg_constraint
        WHERE conrelid = 'cora_app.uploaded_documents'::regclass
          AND contype = 'c'
          AND pg_get_constraintdef(oid) LIKE '%status%uploaded%indexing%'
          AND conname <> 'uploaded_documents_status_check'
    LOOP
        EXECUTE format(
            'ALTER TABLE cora_app.uploaded_documents DROP CONSTRAINT %I',
            constraint_name
        );
    END LOOP;
END;
$$;

ALTER TABLE cora_app.uploaded_documents
    ADD CONSTRAINT uploaded_documents_lifecycle_check CHECK (
        (status IN ('uploaded', 'indexing')
            AND page_count IS NULL AND chunk_count IS NULL
            AND failure_code IS NULL
            AND claimed_trace_id IS NULL AND claimed_at IS NULL)
        OR (status = 'ready'
            AND page_count IS NOT NULL AND chunk_count IS NOT NULL
            AND failure_code IS NULL
            AND claimed_trace_id IS NULL AND claimed_at IS NULL)
        OR (status = 'claimed'
            AND page_count IS NOT NULL AND chunk_count IS NOT NULL
            AND failure_code IS NULL
            AND claimed_trace_id IS NOT NULL AND claimed_at IS NOT NULL)
        OR (status = 'failed'
            AND failure_code IS NOT NULL
            AND claimed_trace_id IS NULL AND claimed_at IS NULL)
    );

CREATE UNIQUE INDEX IF NOT EXISTS uploaded_documents_claimed_trace_idx
    ON cora_app.uploaded_documents (claimed_trace_id)
    WHERE claimed_trace_id IS NOT NULL;

INSERT INTO cora_app.schema_migrations (version, applied_at)
VALUES ('002_single_message_document_claims', transaction_timestamp())
ON CONFLICT (version) DO NOTHING;

COMMIT;
