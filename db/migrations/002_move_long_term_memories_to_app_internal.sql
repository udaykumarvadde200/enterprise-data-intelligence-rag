-- Migration 002: Move long_term_memories from public into app_internal schema.
-- Safe for both clean databases and existing Phase 2 databases with data.

CREATE SCHEMA IF NOT EXISTS app_internal;

CREATE TABLE IF NOT EXISTS app_internal.long_term_memories (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id VARCHAR(128) NOT NULL,
    memory_key VARCHAR(200) NOT NULL,
    memory_value TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, memory_key)
);

CREATE INDEX IF NOT EXISTS idx_long_term_memories_user
    ON app_internal.long_term_memories (user_id);

DO $$
BEGIN
    IF to_regclass('public.long_term_memories') IS NOT NULL THEN
        INSERT INTO app_internal.long_term_memories (
            user_id,
            memory_key,
            memory_value,
            created_at,
            updated_at
        )
        SELECT
            user_id,
            memory_key,
            memory_value,
            created_at,
            updated_at
        FROM public.long_term_memories
        ON CONFLICT (user_id, memory_key) DO UPDATE SET
            memory_value = EXCLUDED.memory_value,
            created_at = LEAST(
                app_internal.long_term_memories.created_at,
                EXCLUDED.created_at
            ),
            updated_at = EXCLUDED.updated_at
        WHERE EXCLUDED.updated_at >= app_internal.long_term_memories.updated_at;

        DROP TABLE public.long_term_memories;
    END IF;
END
$$;
