BEGIN;

ALTER TABLE cora_app.users
    DROP CONSTRAINT IF EXISTS users_username_normalized_check;

ALTER TABLE cora_app.users
    DROP CONSTRAINT IF EXISTS users_username_normalized_format;

ALTER TABLE cora_app.users
    ADD CONSTRAINT users_username_normalized_format CHECK (
        username_normalized = lower(username_normalized)
        AND username_normalized ~ '^[a-z0-9][a-z0-9._%+@-]{1,252}[a-z0-9]$'
        AND length(username_normalized) BETWEEN 3 AND 254
        AND length(username_normalized)
            - length(replace(username_normalized, '@', '')) <= 1
    );

INSERT INTO cora_app.schema_migrations (version, applied_at)
VALUES ('003_email_style_usernames', transaction_timestamp())
ON CONFLICT (version) DO NOTHING;

COMMIT;
