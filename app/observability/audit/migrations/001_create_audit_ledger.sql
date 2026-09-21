BEGIN;

CREATE SCHEMA IF NOT EXISTS cora_audit;

CREATE TABLE IF NOT EXISTS cora_audit.audit_events (
    event_id UUID PRIMARY KEY,
    trace_id TEXT NOT NULL,
    sequence_number BIGINT NOT NULL CHECK (sequence_number > 0),
    idempotency_key TEXT NOT NULL,
    event_type TEXT NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL,
    persisted_at TIMESTAMPTZ NOT NULL,
    key_id TEXT NOT NULL,
    previous_event_mac CHAR(64),
    event_mac CHAR(64) NOT NULL,
    event_payload JSONB NOT NULL,
    CONSTRAINT audit_events_trace_sequence_unique
        UNIQUE (trace_id, sequence_number),
    CONSTRAINT audit_events_idempotency_unique
        UNIQUE (trace_id, idempotency_key),
    CONSTRAINT audit_events_previous_mac_format
        CHECK (previous_event_mac IS NULL OR previous_event_mac ~ '^[0-9a-f]{64}$'),
    CONSTRAINT audit_events_mac_format
        CHECK (event_mac ~ '^[0-9a-f]{64}$'),
    CONSTRAINT audit_events_first_link
        CHECK (
            (sequence_number = 1 AND previous_event_mac IS NULL)
            OR (sequence_number > 1 AND previous_event_mac IS NOT NULL)
        ),
    CONSTRAINT audit_events_persistence_order
        CHECK (persisted_at >= occurred_at),
    CONSTRAINT audit_events_payload_object
        CHECK (jsonb_typeof(event_payload) = 'object'),
    CONSTRAINT audit_events_payload_identity
        CHECK (
            event_payload->>'schema_version' = 'cora.audit-event.v1'
            AND (event_payload->>'event_id')::uuid = event_id
            AND event_payload->>'trace_id' = trace_id
            AND (event_payload->>'sequence_number')::bigint = sequence_number
            AND event_payload->>'idempotency_key' = idempotency_key
            AND event_payload->>'event_type' = event_type
            AND (event_payload->>'occurred_at')::timestamptz = occurred_at
            AND (event_payload->>'persisted_at')::timestamptz = persisted_at
            AND event_payload->>'key_id' = key_id
            AND event_payload->>'event_mac' = event_mac
            AND (
                (previous_event_mac IS NULL
                    AND event_payload->>'previous_event_mac' IS NULL)
                OR event_payload->>'previous_event_mac' = previous_event_mac
            )
        )
);

CREATE INDEX IF NOT EXISTS audit_events_trace_time_idx
    ON cora_audit.audit_events (trace_id, persisted_at);

CREATE OR REPLACE FUNCTION cora_audit.reject_audit_event_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'cora_audit.audit_events is append-only';
END;
$$;

DROP TRIGGER IF EXISTS audit_events_reject_mutation
    ON cora_audit.audit_events;
CREATE TRIGGER audit_events_reject_mutation
BEFORE UPDATE OR DELETE OR TRUNCATE ON cora_audit.audit_events
FOR EACH STATEMENT
EXECUTE FUNCTION cora_audit.reject_audit_event_mutation();

REVOKE ALL ON SCHEMA cora_audit FROM PUBLIC;
REVOKE ALL ON cora_audit.audit_events FROM PUBLIC;

DO $$
BEGIN
    EXECUTE format(
        'REVOKE CREATE ON DATABASE %I FROM PUBLIC',
        current_database()
    );
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cora_audit_writer') THEN
        GRANT USAGE ON SCHEMA cora_audit TO cora_audit_writer;
        GRANT SELECT, INSERT ON cora_audit.audit_events TO cora_audit_writer;
        REVOKE UPDATE, DELETE, TRUNCATE ON cora_audit.audit_events
            FROM cora_audit_writer;
        REVOKE CREATE ON SCHEMA cora_audit FROM cora_audit_writer;
        EXECUTE format(
            'REVOKE CREATE ON DATABASE %I FROM cora_audit_writer',
            current_database()
        );
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cora_audit_reader') THEN
        GRANT USAGE ON SCHEMA cora_audit TO cora_audit_reader;
        GRANT SELECT ON cora_audit.audit_events TO cora_audit_reader;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cora_audit_exporter') THEN
        GRANT USAGE ON SCHEMA cora_audit TO cora_audit_exporter;
        GRANT SELECT ON cora_audit.audit_events TO cora_audit_exporter;
    END IF;
END;
$$;

COMMIT;
