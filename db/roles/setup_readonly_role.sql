-- Least-privilege read-only PostgreSQL role setup for NL-to-SQL execution.
-- Run manually by a database administrator/owner AFTER running migrations:
--   psql -U postgres -d enterprise_rag -f db/roles/setup_readonly_role.sql
--
-- IMPORTANT: Replace 'CHANGE_ME_READONLY_PASSWORD' with a strong password
-- matching POSTGRES_READONLY_PASSWORD in your `.env` before running.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_readonly') THEN
        CREATE ROLE rag_readonly
            WITH LOGIN
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOINHERIT
            NOBYPASSRLS
            NOREPLICATION
            PASSWORD 'CHANGE_ME_READONLY_PASSWORD';
    ELSE
        ALTER ROLE rag_readonly
            WITH LOGIN
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOINHERIT
            NOBYPASSRLS
            NOREPLICATION
            PASSWORD 'CHANGE_ME_READONLY_PASSWORD';
    END IF;
END
$$;

-- Enforce read-only transactions at the PostgreSQL role level as defense in depth.
ALTER ROLE rag_readonly SET default_transaction_read_only = on;

-- Restrict public schema creation and ensure app_internal stays completely private.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA app_internal FROM PUBLIC, rag_readonly;
REVOKE ALL ON ALL TABLES IN SCHEMA app_internal FROM PUBLIC, rag_readonly;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA app_internal FROM PUBLIC, rag_readonly;

-- Reset any broad grants on public before applying explicit table allowlist.
REVOKE ALL ON SCHEMA public FROM rag_readonly;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM rag_readonly;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM rag_readonly;

DO $$
BEGIN
    EXECUTE format(
        'REVOKE CREATE, TEMPORARY ON DATABASE %I FROM PUBLIC, rag_readonly',
        current_database()
    );
    EXECUTE format(
        'GRANT CONNECT ON DATABASE %I TO rag_readonly',
        current_database()
    );
END
$$;

-- Grant read-only SELECT strictly on approved business tables.
GRANT USAGE ON SCHEMA public TO rag_readonly;
GRANT SELECT ON TABLE public.customers, public.orders TO rag_readonly;

-- Prevent future tables created in public from automatically becoming readable.
ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON TABLES FROM rag_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON SEQUENCES FROM rag_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA app_internal REVOKE ALL ON TABLES FROM PUBLIC, rag_readonly;
