-- Migration 003: Persistent LangGraph checkpoints in app_internal schema.
-- Isolated from NL-to-SQL (rag_readonly has zero privileges on app_internal).

CREATE SCHEMA IF NOT EXISTS app_internal;

CREATE TABLE IF NOT EXISTS app_internal.langgraph_checkpoints (
    thread_id VARCHAR(256) NOT NULL,
    checkpoint_ns VARCHAR(256) NOT NULL DEFAULT '',
    checkpoint_id VARCHAR(256) NOT NULL,
    parent_checkpoint_id VARCHAR(256),
    checkpoint_type VARCHAR(64) NOT NULL,
    checkpoint_data BYTEA NOT NULL,
    metadata_type VARCHAR(64) NOT NULL,
    metadata_data BYTEA NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

CREATE INDEX IF NOT EXISTS idx_lg_checkpoints_lookup
    ON app_internal.langgraph_checkpoints (thread_id, checkpoint_ns, checkpoint_id DESC);

CREATE TABLE IF NOT EXISTS app_internal.langgraph_checkpoint_writes (
    thread_id VARCHAR(256) NOT NULL,
    checkpoint_ns VARCHAR(256) NOT NULL DEFAULT '',
    checkpoint_id VARCHAR(256) NOT NULL,
    task_id VARCHAR(256) NOT NULL,
    idx INTEGER NOT NULL,
    channel VARCHAR(256) NOT NULL,
    value_type VARCHAR(64) NOT NULL,
    value_data BYTEA NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
