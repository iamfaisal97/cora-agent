BEGIN;

CREATE TABLE IF NOT EXISTS cora_audit.audit_artifacts (
    artifact_id UUID PRIMARY KEY,
    trace_id TEXT NOT NULL,
    artifact_type TEXT NOT NULL,
    plaintext_sha256 CHAR(64) NOT NULL
        CHECK (plaintext_sha256 ~ '^[0-9a-f]{64}$'),
    encryption_key_id TEXT NOT NULL,
    nonce BYTEA NOT NULL CHECK (octet_length(nonce) = 12),
    ciphertext BYTEA NOT NULL CHECK (octet_length(ciphertext) >= 17),
    created_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS audit_artifacts_trace_idx
    ON cora_audit.audit_artifacts (trace_id, created_at);

CREATE TABLE IF NOT EXISTS cora_audit.audit_chain_anchors (
    anchor_id UUID PRIMARY KEY,
    trace_id TEXT NOT NULL,
    event_count BIGINT NOT NULL CHECK (event_count > 0),
    head_event_mac CHAR(64) NOT NULL
        CHECK (head_event_mac ~ '^[0-9a-f]{64}$'),
    anchored_at TIMESTAMPTZ NOT NULL,
    key_id TEXT NOT NULL,
    anchor_mac CHAR(64) NOT NULL CHECK (anchor_mac ~ '^[0-9a-f]{64}$'),
    anchor_payload JSONB NOT NULL,
    CONSTRAINT audit_chain_anchor_identity
        CHECK (
            anchor_payload->>'schema_version' = 'cora.audit-anchor.v1'
            AND (anchor_payload->>'anchor_id')::uuid = anchor_id
            AND anchor_payload->>'trace_id' = trace_id
            AND (anchor_payload->>'event_count')::bigint = event_count
            AND anchor_payload->>'head_event_mac' = head_event_mac
            AND (anchor_payload->>'anchored_at')::timestamptz = anchored_at
            AND anchor_payload->>'key_id' = key_id
            AND anchor_payload->>'anchor_mac' = anchor_mac
        )
);

DROP INDEX IF EXISTS cora_audit.audit_chain_anchors_trace_head_idx;
CREATE INDEX audit_chain_anchors_trace_head_idx
    ON cora_audit.audit_chain_anchors (trace_id, event_count, head_event_mac);

CREATE TABLE IF NOT EXISTS cora_audit.human_review_queue (
    review_id TEXT PRIMARY KEY CHECK (review_id ~ '^review_[0-9a-f]{16}$'),
    trace_id TEXT NOT NULL,
    request_artifact_id UUID NOT NULL
        REFERENCES cora_audit.audit_artifacts (artifact_id),
    request_digest CHAR(64) NOT NULL
        CHECK (request_digest ~ '^[0-9a-f]{64}$'),
    status TEXT NOT NULL
        CHECK (status IN ('pending', 'assigned', 'approved_for_rerun', 'rejected')),
    assigned_reviewer JSONB,
    decision TEXT CHECK (decision IN ('approved_for_rerun', 'rejected')),
    decision_artifact_id UUID
        REFERENCES cora_audit.audit_artifacts (artifact_id),
    decision_digest CHAR(64) CHECK (decision_digest ~ '^[0-9a-f]{64}$'),
    requested_at TIMESTAMPTZ NOT NULL,
    assigned_at TIMESTAMPTZ,
    decided_at TIMESTAMPTZ,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version > 0),
    CONSTRAINT human_review_queue_state_valid CHECK (
        (status = 'pending'
            AND assigned_reviewer IS NULL AND decision IS NULL
            AND decision_artifact_id IS NULL AND decision_digest IS NULL
            AND assigned_at IS NULL AND decided_at IS NULL)
        OR (status = 'assigned'
            AND assigned_reviewer IS NOT NULL AND assigned_at IS NOT NULL
            AND decision IS NULL AND decision_artifact_id IS NULL
            AND decision_digest IS NULL AND decided_at IS NULL)
        OR (status IN ('approved_for_rerun', 'rejected')
            AND assigned_reviewer IS NOT NULL AND assigned_at IS NOT NULL
            AND decision = status AND decision_artifact_id IS NOT NULL
            AND decision_digest IS NOT NULL AND decided_at IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS human_review_queue_status_idx
    ON cora_audit.human_review_queue (status, requested_at);

CREATE TABLE IF NOT EXISTS cora_audit.workflow_checkpoints (
    checkpoint_id UUID PRIMARY KEY,
    source_trace_id TEXT NOT NULL,
    state_artifact_id UUID NOT NULL
        REFERENCES cora_audit.audit_artifacts (artifact_id),
    state_digest CHAR(64) NOT NULL CHECK (state_digest ~ '^[0-9a-f]{64}$'),
    status TEXT NOT NULL
        CHECK (status IN ('interrupted', 'authorized', 'resuming', 'consumed')),
    review_id TEXT REFERENCES cora_audit.human_review_queue (review_id),
    created_at TIMESTAMPTZ NOT NULL,
    authorized_at TIMESTAMPTZ,
    resumption_trace_id TEXT,
    claimed_at TIMESTAMPTZ,
    lease_expires_at TIMESTAMPTZ,
    consumed_at TIMESTAMPTZ,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version > 0),
    CONSTRAINT workflow_checkpoint_state_valid CHECK (
        (status = 'interrupted'
            AND authorized_at IS NULL AND resumption_trace_id IS NULL
            AND claimed_at IS NULL AND lease_expires_at IS NULL
            AND consumed_at IS NULL)
        OR (status = 'authorized'
            AND review_id IS NOT NULL AND authorized_at IS NOT NULL
            AND resumption_trace_id IS NULL
            AND claimed_at IS NULL AND lease_expires_at IS NULL
            AND consumed_at IS NULL)
        OR (status = 'resuming'
            AND review_id IS NOT NULL AND authorized_at IS NOT NULL
            AND resumption_trace_id IS NOT NULL
            AND claimed_at IS NOT NULL AND lease_expires_at > claimed_at
            AND consumed_at IS NULL)
        OR (status = 'consumed'
            AND review_id IS NOT NULL AND authorized_at IS NOT NULL
            AND resumption_trace_id IS NOT NULL
            AND claimed_at IS NOT NULL AND lease_expires_at > claimed_at
            AND consumed_at IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS workflow_checkpoints_trace_idx
    ON cora_audit.workflow_checkpoints (source_trace_id, created_at);

CREATE UNIQUE INDEX IF NOT EXISTS workflow_checkpoints_review_idx
    ON cora_audit.workflow_checkpoints (review_id)
    WHERE review_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS cora_audit.audit_exports (
    export_id UUID PRIMARY KEY,
    trace_id TEXT NOT NULL,
    bundle_artifact_id UUID NOT NULL
        REFERENCES cora_audit.audit_artifacts (artifact_id),
    bundle_digest CHAR(64) NOT NULL CHECK (bundle_digest ~ '^[0-9a-f]{64}$'),
    exporter_actor_hmac CHAR(64) NOT NULL
        CHECK (exporter_actor_hmac ~ '^[0-9a-f]{64}$'),
    reason_digest CHAR(64) NOT NULL CHECK (reason_digest ~ '^[0-9a-f]{64}$'),
    exported_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS audit_exports_trace_idx
    ON cora_audit.audit_exports (trace_id, exported_at);

CREATE OR REPLACE FUNCTION cora_audit.reject_append_only_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'authoritative audit data is append-only';
END;
$$;

CREATE OR REPLACE FUNCTION cora_audit.guard_human_review_transition()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.review_id IS DISTINCT FROM NEW.review_id
       OR OLD.trace_id IS DISTINCT FROM NEW.trace_id
       OR OLD.request_artifact_id IS DISTINCT FROM NEW.request_artifact_id
       OR OLD.request_digest IS DISTINCT FROM NEW.request_digest
       OR OLD.requested_at IS DISTINCT FROM NEW.requested_at THEN
        RAISE EXCEPTION 'human-review request identity is immutable';
    END IF;
    IF NEW.version <> OLD.version + 1 THEN
        RAISE EXCEPTION 'human-review version must increment exactly once';
    END IF;
    IF OLD.status = 'assigned' AND (
        OLD.assigned_reviewer IS DISTINCT FROM NEW.assigned_reviewer
        OR OLD.assigned_at IS DISTINCT FROM NEW.assigned_at
    ) THEN
        RAISE EXCEPTION 'human-review assignment is immutable';
    END IF;
    IF NOT (
        (OLD.status = 'pending' AND NEW.status = 'assigned')
        OR (OLD.status = 'assigned'
            AND NEW.status IN ('approved_for_rerun', 'rejected'))
    ) THEN
        RAISE EXCEPTION 'invalid human-review status transition';
    END IF;
    RETURN NEW;
END;
$$;

CREATE OR REPLACE FUNCTION cora_audit.guard_checkpoint_transition()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.checkpoint_id IS DISTINCT FROM NEW.checkpoint_id
       OR OLD.source_trace_id IS DISTINCT FROM NEW.source_trace_id
       OR OLD.state_artifact_id IS DISTINCT FROM NEW.state_artifact_id
       OR OLD.state_digest IS DISTINCT FROM NEW.state_digest
       OR OLD.created_at IS DISTINCT FROM NEW.created_at THEN
        RAISE EXCEPTION 'workflow checkpoint identity is immutable';
    END IF;
    IF NEW.version <> OLD.version + 1 THEN
        RAISE EXCEPTION 'workflow checkpoint version must increment exactly once';
    END IF;
    IF OLD.review_id IS NOT NULL
       AND OLD.review_id IS DISTINCT FROM NEW.review_id THEN
        RAISE EXCEPTION 'workflow checkpoint review authorization is immutable';
    END IF;
    IF OLD.authorized_at IS NOT NULL
       AND OLD.authorized_at IS DISTINCT FROM NEW.authorized_at THEN
        RAISE EXCEPTION 'workflow checkpoint authorization time is immutable';
    END IF;
    IF OLD.status = 'resuming' AND NEW.status = 'consumed' AND (
        OLD.resumption_trace_id IS DISTINCT FROM NEW.resumption_trace_id
        OR OLD.claimed_at IS DISTINCT FROM NEW.claimed_at
        OR OLD.lease_expires_at IS DISTINCT FROM NEW.lease_expires_at
    ) THEN
        RAISE EXCEPTION 'consumed checkpoint must preserve its lease identity';
    END IF;
    IF NOT (
        (OLD.status = 'interrupted' AND NEW.status = 'authorized')
        OR (OLD.status = 'authorized' AND NEW.status = 'resuming')
        OR (OLD.status = 'resuming' AND NEW.status IN ('authorized', 'consumed'))
        OR (OLD.status = 'resuming' AND NEW.status = 'resuming'
            AND OLD.lease_expires_at <= NEW.claimed_at)
    ) THEN
        RAISE EXCEPTION 'invalid workflow-checkpoint status transition';
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS audit_artifacts_reject_mutation
    ON cora_audit.audit_artifacts;
CREATE TRIGGER audit_artifacts_reject_mutation
BEFORE UPDATE OR DELETE OR TRUNCATE ON cora_audit.audit_artifacts
FOR EACH STATEMENT
EXECUTE FUNCTION cora_audit.reject_append_only_mutation();

DROP TRIGGER IF EXISTS audit_chain_anchors_reject_mutation
    ON cora_audit.audit_chain_anchors;
CREATE TRIGGER audit_chain_anchors_reject_mutation
BEFORE UPDATE OR DELETE OR TRUNCATE ON cora_audit.audit_chain_anchors
FOR EACH STATEMENT
EXECUTE FUNCTION cora_audit.reject_append_only_mutation();

DROP TRIGGER IF EXISTS audit_exports_reject_mutation
    ON cora_audit.audit_exports;
CREATE TRIGGER audit_exports_reject_mutation
BEFORE UPDATE OR DELETE OR TRUNCATE ON cora_audit.audit_exports
FOR EACH STATEMENT
EXECUTE FUNCTION cora_audit.reject_append_only_mutation();

DROP TRIGGER IF EXISTS human_review_queue_guard_transition
    ON cora_audit.human_review_queue;
CREATE TRIGGER human_review_queue_guard_transition
BEFORE UPDATE ON cora_audit.human_review_queue
FOR EACH ROW
EXECUTE FUNCTION cora_audit.guard_human_review_transition();

DROP TRIGGER IF EXISTS workflow_checkpoints_guard_transition
    ON cora_audit.workflow_checkpoints;
CREATE TRIGGER workflow_checkpoints_guard_transition
BEFORE UPDATE ON cora_audit.workflow_checkpoints
FOR EACH ROW
EXECUTE FUNCTION cora_audit.guard_checkpoint_transition();

REVOKE ALL ON cora_audit.audit_artifacts FROM PUBLIC;
REVOKE ALL ON cora_audit.audit_chain_anchors FROM PUBLIC;
REVOKE ALL ON cora_audit.human_review_queue FROM PUBLIC;
REVOKE ALL ON cora_audit.workflow_checkpoints FROM PUBLIC;
REVOKE ALL ON cora_audit.audit_exports FROM PUBLIC;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cora_audit_writer') THEN
        GRANT SELECT, INSERT ON cora_audit.audit_artifacts TO cora_audit_writer;
        GRANT SELECT, INSERT ON cora_audit.audit_chain_anchors TO cora_audit_writer;
        GRANT SELECT, INSERT, UPDATE ON cora_audit.human_review_queue
            TO cora_audit_writer;
        GRANT SELECT, INSERT, UPDATE ON cora_audit.workflow_checkpoints
            TO cora_audit_writer;
        GRANT SELECT, INSERT ON cora_audit.audit_exports TO cora_audit_writer;
        REVOKE DELETE, TRUNCATE ON cora_audit.human_review_queue
            FROM cora_audit_writer;
        REVOKE DELETE, TRUNCATE ON cora_audit.workflow_checkpoints
            FROM cora_audit_writer;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cora_audit_reader') THEN
        GRANT SELECT ON cora_audit.audit_events TO cora_audit_reader;
        GRANT SELECT ON cora_audit.audit_chain_anchors TO cora_audit_reader;
        GRANT SELECT ON cora_audit.human_review_queue TO cora_audit_reader;
        GRANT SELECT ON cora_audit.workflow_checkpoints TO cora_audit_reader;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cora_audit_exporter') THEN
        GRANT SELECT ON cora_audit.audit_events TO cora_audit_exporter;
        GRANT SELECT ON cora_audit.audit_chain_anchors TO cora_audit_exporter;
        GRANT SELECT ON cora_audit.audit_exports TO cora_audit_exporter;
    END IF;
END;
$$;

COMMIT;
