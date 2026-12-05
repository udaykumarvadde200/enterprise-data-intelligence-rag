CREATE SCHEMA IF NOT EXISTS app_internal;

CREATE TABLE IF NOT EXISTS app_internal.users (
    user_id VARCHAR(128) PRIMARY KEY,
    password_hash TEXT NOT NULL,
    role VARCHAR(32) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
