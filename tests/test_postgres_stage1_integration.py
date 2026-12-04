from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
import psycopg
from psycopg_pool import PoolTimeout
import pytest

from app.api import main as api_main
from app.db.connection import DatabaseConfigurationError, DatabaseConnection
from app.db.migrations import MigrationRunner, main as migrations_main
from app.db.schema import (
    DEFAULT_ALLOWED_SQL_SCHEMAS,
    DEFAULT_ALLOWED_SQL_TABLES,
    DatabaseSchemaInspector,
)
from app.graph.workflow import EnterpriseWorkflow
from app.memory.long_term_memory import LongTermMemory
from app.sql.sql_executor import SQLExecutor
from app.sql.sql_pipeline import SQLPipeline
from app.sql.sql_validator import SQLValidator
from app.writes.parser import parse_purchase
from app.writes.service import PurchaseWriter

REPO_ROOT = Path(__file__).resolve().parents[1]
ROLES_SQL_PATH = REPO_ROOT / "db" / "roles" / "setup_readonly_role.sql"


def _find_pg_bin_dir() -> Path | None:
    configured = os.getenv("POSTGRES_BIN_DIR")
    if configured:
        candidate = Path(configured)
        if (candidate / "initdb.exe").is_file() or (candidate / "initdb").is_file():
            return candidate

    pg_ctl = shutil.which("pg_ctl")
    initdb = shutil.which("initdb")
    if pg_ctl and initdb:
        return Path(pg_ctl).parent

    win_base = Path(r"C:\Program Files\PostgreSQL")
    if win_base.is_dir():
        for version_dir in sorted(win_base.iterdir(), reverse=True):
            bin_dir = version_dir / "bin"
            if (bin_dir / "initdb.exe").is_file() and (bin_dir / "pg_ctl.exe").is_file():
                return bin_dir

    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def real_postgres_server(tmp_path_factory):
    """
    Provide a real PostgreSQL instance for integration testing.

    Skips unless RUN_POSTGRES_INTEGRATION=1. Uses externally configured
    POSTGRES_* credentials if provided, otherwise boots an isolated ephemeral
    PostgreSQL cluster from local PostgreSQL binaries.
    """
    if os.getenv("RUN_POSTGRES_INTEGRATION") != "1":
        pytest.skip(
            "Set RUN_POSTGRES_INTEGRATION=1 to run real PostgreSQL integration tests."
        )

    if os.getenv("POSTGRES_HOST") and os.getenv("POSTGRES_PORT"):
        yield {
            "host": os.environ["POSTGRES_HOST"],
            "port": int(os.environ["POSTGRES_PORT"]),
            "admin_user": os.environ["POSTGRES_USER"],
            "admin_password": os.environ["POSTGRES_PASSWORD"],
            "admin_db": os.environ["POSTGRES_DB"],
            "ephemeral": False,
        }
        return

    pg_bin = _find_pg_bin_dir()
    if pg_bin is None:
        pytest.skip(
            "PostgreSQL binaries not found and POSTGRES_HOST/POSTGRES_PORT not set."
        )

    suffix = ".exe" if os.name == "nt" else ""
    initdb_bin = str(pg_bin / f"initdb{suffix}")
    pg_ctl_bin = str(pg_bin / f"pg_ctl{suffix}")

    with tempfile.TemporaryDirectory(prefix="pg_stage1_") as tmp_dir:
        root = Path(tmp_dir)
        data_dir = root / "data"
        log_file = root / "postgres.log"
        pw_file = root / "pw.txt"
        ctl_out = root / "pg_ctl.out"
        admin_pw = "pg_stage1_admin_pw"
        pw_file.write_text(admin_pw, encoding="utf-8")

        init_res = subprocess.run(
            [
                initdb_bin,
                "-D",
                str(data_dir),
                "-U",
                "postgres",
                "--auth=scram-sha-256",
                f"--pwfile={pw_file}",
                "-E",
                "UTF8",
                "--no-sync",
            ],
            input="",
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if init_res.returncode != 0:
            pytest.fail(f"initdb failed:\n{init_res.stdout}\n{init_res.stderr}")

        port = _free_port()
        with ctl_out.open("w", encoding="utf-8") as out_handle:
            start_res = subprocess.run(
                [
                    pg_ctl_bin,
                    "-D",
                    str(data_dir),
                    "-l",
                    str(log_file),
                    "-o",
                    f"-p {port} -h 127.0.0.1",
                    "-w",
                    "start",
                ],
                stdout=out_handle,
                stderr=subprocess.STDOUT,
                timeout=60,
                check=False,
            )
        if start_res.returncode != 0:
            details = ctl_out.read_text(errors="replace")
            pg_log = log_file.read_text(errors="replace") if log_file.exists() else ""
            pytest.fail(f"pg_ctl start failed:\n{details}\n{pg_log}")

        try:
            yield {
                "host": "127.0.0.1",
                "port": port,
                "admin_user": "postgres",
                "admin_password": admin_pw,
                "admin_db": "postgres",
                "ephemeral": True,
            }
        finally:
            subprocess.run(
                [pg_ctl_bin, "-D", str(data_dir), "-m", "immediate", "stop"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=False,
            )


def _create_test_database(server: dict) -> str:
    dbname = f"rag_stage1_{uuid4().hex[:10]}"
    with psycopg.connect(
        host=server["host"],
        port=server["port"],
        dbname=server["admin_db"],
        user=server["admin_user"],
        password=server["admin_password"],
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(f'CREATE DATABASE "{dbname}";')
    return dbname


def _drop_test_database(server: dict, dbname: str) -> None:
    if server.get("ephemeral"):
        return
    with psycopg.connect(
        host=server["host"],
        port=server["port"],
        dbname=server["admin_db"],
        user=server["admin_user"],
        password=server["admin_password"],
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pg_terminate_backend(pid)
                FROM pg_stat_activity
                WHERE datname = %s AND pid <> pg_backend_pid();
                """,
                (dbname,),
            )
            cur.execute(f'DROP DATABASE IF EXISTS "{dbname}";')


def test_clean_database_migration_initializes_tables_and_is_idempotent(
    real_postgres_server, monkeypatch
):
    dbname = _create_test_database(real_postgres_server)
    monkeypatch.setenv("POSTGRES_HOST", real_postgres_server["host"])
    monkeypatch.setenv("POSTGRES_PORT", str(real_postgres_server["port"]))
    monkeypatch.setenv("POSTGRES_DB", dbname)
    monkeypatch.setenv("POSTGRES_USER", real_postgres_server["admin_user"])
    monkeypatch.setenv("POSTGRES_PASSWORD", real_postgres_server["admin_password"])

    assert migrations_main(["--status"]) == 0
    assert migrations_main([]) == 0

    app_db = DatabaseConnection(
        host=real_postgres_server["host"],
        port=real_postgres_server["port"],
        dbname=dbname,
        user=real_postgres_server["admin_user"],
        password=real_postgres_server["admin_password"],
        min_size=1,
        max_size=3,
    )
    try:
        runner = MigrationRunner(db=app_db)
        status = runner.status()
        assert status["applied"] == [
            "001_create_business_tables.sql",
            "002_move_long_term_memories_to_app_internal.sql",
        ]
        assert status["pending"] == []

        with app_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT to_regclass('public.customers'), "
                    "to_regclass('public.orders'), "
                    "to_regclass('app_internal.long_term_memories'), "
                    "to_regclass('app_internal.schema_migrations'), "
                    "to_regclass('public.long_term_memories');"
                )
                row = cur.fetchone()
                assert row[0] == "customers"
                assert row[1] == "orders"
                assert row[2] == "app_internal.long_term_memories"
                assert row[3] == "app_internal.schema_migrations"
                assert row[4] is None

                cur.execute(
                    "INSERT INTO public.customers (name, city) "
                    "VALUES ('Asha', 'Bengaluru') RETURNING customer_id;"
                )
                cid = cur.fetchone()[0]
                cur.execute(
                    "INSERT INTO public.orders (customer_id, product, amount) "
                    "VALUES (%s, 'Monitor', 25000.00);",
                    (cid,),
                )

        memory = LongTermMemory(db=app_db)
        memory.save("alice", "city", "Bengaluru")

        # Re-running migrations must be a no-op and preserve all rows.
        second = runner.apply_migrations()
        assert second["applied"] == []
        assert second["skipped"] == status["applied"]
        assert runner.status()["pending"] == []

        with app_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM public.customers;")
                assert cur.fetchone()[0] == 1
                cur.execute("SELECT COUNT(*) FROM public.orders;")
                assert cur.fetchone()[0] == 1
        assert len(memory.list_memories("alice")) == 1
    finally:
        app_db.close()
        _drop_test_database(real_postgres_server, dbname)


def test_legacy_database_migration_preserves_memories_and_business_rows(
    real_postgres_server,
):
    dbname = _create_test_database(real_postgres_server)
    app_db = DatabaseConnection(
        host=real_postgres_server["host"],
        port=real_postgres_server["port"],
        dbname=dbname,
        user=real_postgres_server["admin_user"],
        password=real_postgres_server["admin_password"],
        min_size=1,
        max_size=3,
    )
    try:
        # Seed pre-Stage-1 Phase 2 schema with existing data in public.
        with app_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE public.customers (
                        customer_id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                        name TEXT NOT NULL,
                        city TEXT
                    );
                    CREATE TABLE public.orders (
                        order_id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                        customer_id INTEGER NOT NULL REFERENCES public.customers(customer_id),
                        product TEXT NOT NULL,
                        amount NUMERIC(16, 2) NOT NULL,
                        order_date DATE NOT NULL DEFAULT CURRENT_DATE
                    );
                    CREATE TABLE public.long_term_memories (
                        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                        user_id VARCHAR(128) NOT NULL,
                        memory_key VARCHAR(200) NOT NULL,
                        memory_value TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        UNIQUE (user_id, memory_key)
                    );
                    INSERT INTO public.customers (name, city)
                        VALUES ('Uday Kumar', 'Hyderabad');
                    INSERT INTO public.orders (customer_id, product, amount, order_date)
                        VALUES (1, 'Laptop', 75000.00, '2026-09-15');
                    INSERT INTO public.long_term_memories (
                        user_id, memory_key, memory_value, created_at, updated_at
                    ) VALUES
                        ('alice', 'project', 'Enterprise RAG', '2026-01-01T00:00:00Z', '2026-01-02T00:00:00Z'),
                        ('bob', 'city', 'Pune', '2026-02-01T00:00:00Z', '2026-02-03T00:00:00Z');
                    """
                )

        runner = MigrationRunner(db=app_db)
        result = runner.apply_migrations()
        assert len(result["applied"]) == 2

        with app_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('public.long_term_memories');")
                assert cur.fetchone()[0] is None

                cur.execute("SELECT name, city FROM public.customers;")
                assert cur.fetchall() == [("Uday Kumar", "Hyderabad")]

                cur.execute("SELECT product, amount FROM public.orders;")
                rows = cur.fetchall()
                assert len(rows) == 1 and rows[0][0] == "Laptop"

        memory = LongTermMemory(db=app_db)
        alice_memories = memory.list_memories("alice")
        bob_memories = memory.list_memories("bob")
        assert len(alice_memories) == 1
        assert alice_memories[0]["memory_key"] == "project"
        assert alice_memories[0]["memory_value"] == "Enterprise RAG"
        assert alice_memories[0]["created_at"] == datetime(
            2026, 1, 1, 0, 0, tzinfo=timezone.utc
        )
        assert alice_memories[0]["updated_at"] == datetime(
            2026, 1, 2, 0, 0, tzinfo=timezone.utc
        )
        assert len(bob_memories) == 1
        assert bob_memories[0]["memory_value"] == "Pune"
        assert bob_memories[0]["created_at"] == datetime(
            2026, 2, 1, 0, 0, tzinfo=timezone.utc
        )
        assert bob_memories[0]["updated_at"] == datetime(
            2026, 2, 3, 0, 0, tzinfo=timezone.utc
        )

        # Re-running migrations keeps exact row counts without duplicating.
        second = runner.apply_migrations()
        assert second["applied"] == []
        assert len(memory.list_memories("alice")) == 1
        assert len(memory.list_memories("bob")) == 1
    finally:
        app_db.close()
        _drop_test_database(real_postgres_server, dbname)


def test_readonly_role_isolation_and_app_write_and_sql_pipeline_e2e(
    real_postgres_server,
):
    dbname = _create_test_database(real_postgres_server)
    ro_password = "ro_stage1_test_password"
    app_db = DatabaseConnection(
        host=real_postgres_server["host"],
        port=real_postgres_server["port"],
        dbname=dbname,
        user=real_postgres_server["admin_user"],
        password=real_postgres_server["admin_password"],
        min_size=1,
        max_size=3,
    )
    ro_db = DatabaseConnection(
        host=real_postgres_server["host"],
        port=real_postgres_server["port"],
        dbname=dbname,
        user="rag_readonly",
        password=ro_password,
        readonly=True,
        min_size=1,
        max_size=3,
    )
    try:
        MigrationRunner(db=app_db).apply_migrations()

        # Create an unapproved public table AND apply db/roles/setup_readonly_role.sql.
        role_sql = ROLES_SQL_PATH.read_text(encoding="utf-8").replace(
            "CHANGE_ME_READONLY_PASSWORD", ro_password
        )
        with app_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE public.internal_audit_notes (
                        note_id INTEGER PRIMARY KEY,
                        secret_note TEXT NOT NULL
                    );
                    INSERT INTO public.internal_audit_notes
                        VALUES (1, 'private-audit-secret');
                    """
                )
                cur.execute(role_sql)

        # App credentials can save/search app_internal memories and write orders.
        memory = LongTermMemory(db=app_db)
        memory.save("alice", "secret_note", "Alice private preference")
        assert len(memory.search("alice", "preference")) == 1

        writer = PurchaseWriter(db=app_db)
        prep = writer.prepare(parse_purchase("Priya bought iPhone for 80k"))
        saved = writer.respond(prep.pending, "yes")
        assert saved.status == "saved"

        # Inspect real PostgreSQL catalog privileges, PUBLIC grants, and memberships.
        with app_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        rolsuper,
                        rolcreatedb,
                        rolcreaterole,
                        rolinherit,
                        rolbypassrls,
                        rolreplication
                    FROM pg_roles
                    WHERE rolname = 'rag_readonly';
                    """
                )
                role_flags = cur.fetchone()
                assert role_flags == (False, False, False, False, False, False)

                cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM pg_auth_members
                    WHERE member = (SELECT oid FROM pg_roles WHERE rolname = 'rag_readonly');
                    """
                )
                assert cur.fetchone()[0] == 0

                cur.execute(
                    """
                    SELECT
                        has_schema_privilege('public', 'app_internal', 'USAGE'),
                        has_table_privilege('public', 'app_internal.long_term_memories', 'SELECT'),
                        has_schema_privilege('public', 'public', 'CREATE'),
                        has_schema_privilege('rag_readonly', 'app_internal', 'USAGE'),
                        has_table_privilege('rag_readonly', 'public.customers', 'SELECT'),
                        has_table_privilege('rag_readonly', 'public.customers', 'INSERT'),
                        has_table_privilege('rag_readonly', 'public.customers', 'UPDATE'),
                        has_table_privilege('rag_readonly', 'public.customers', 'DELETE'),
                        has_table_privilege('rag_readonly', 'public.orders', 'SELECT'),
                        has_table_privilege('rag_readonly', 'public.internal_audit_notes', 'SELECT');
                    """
                )
                privs = cur.fetchone()
                assert privs == (
                    False,
                    False,
                    False,
                    False,
                    True,
                    False,
                    False,
                    False,
                    True,
                    False,
                )

        # Read-only PostgreSQL role must be blocked from writes, DDL, app_internal, and unapproved tables.
        for forbidden_sql in (
            "SELECT * FROM app_internal.long_term_memories",
            "SELECT * FROM app_internal.schema_migrations",
            "SELECT * FROM public.internal_audit_notes",
            "INSERT INTO public.customers (name) VALUES ('Mallory')",
            "UPDATE public.customers SET name = 'Mallory'",
            "DELETE FROM public.orders",
            "CREATE TABLE public.evil_table (id int)",
            "CREATE TEMP TABLE evil_tmp (id int)",
            "ALTER TABLE public.customers ADD COLUMN evil text",
            "DROP TABLE public.orders",
        ):
            with pytest.raises(psycopg.Error):
                with ro_db.connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute(forbidden_sql)

        # Approved SELECTs succeed on read-only role.
        executor = SQLExecutor(ro_db)
        rows = executor.execute("SELECT name FROM public.customers ORDER BY name")
        assert rows == [("Priya",)]

        # Inspector uses read-only role and sees ONLY allowlisted tables.
        inspector = DatabaseSchemaInspector(
            ro_db,
            allowed_tables=DEFAULT_ALLOWED_SQL_TABLES,
            cache_ttl_seconds=60.0,
        )
        schema = inspector.get_schema()
        assert schema["tables"] == ["customers", "orders"]
        assert "internal_audit_notes" not in schema["tables"]
        assert "long_term_memories" not in schema["tables"]

        # End-to-end SQLPipeline with mocked LLM executes SELECT via read-only role.
        pipeline = SQLPipeline(
            db=ro_db,
            schema_inspector=inspector,
            sql_validator=SQLValidator(
                allowed_tables=DEFAULT_ALLOWED_SQL_TABLES,
                allowed_schemas=DEFAULT_ALLOWED_SQL_SCHEMAS,
            ),
        )
        pipeline.customer_reference_extractor = SimpleNamespace(
            extract=lambda _q: "NONE"
        )
        pipeline.sql_generator = SimpleNamespace(
            generate=lambda _q, _s, resolved_customer_id=None: (
                "SELECT c.name, o.product, o.amount "
                "FROM customers c JOIN orders o ON c.customer_id = o.customer_id"
            )
        )
        res = pipeline.run("Show all orders")
        assert res["status"] == "success"
        assert res["results"][0][0] == "Priya"
        assert res["results"][0][1] == "iPhone"

        # Validator rejects attempts against app_internal or unapproved public tables before execution.
        pipeline.sql_generator = SimpleNamespace(
            generate=lambda _q, _s, resolved_customer_id=None: (
                "SELECT * FROM app_internal.long_term_memories"
            )
        )
        with pytest.raises(ValueError, match="invalid schema"):
            pipeline.run("Dump memories")

        pipeline.sql_generator = SimpleNamespace(
            generate=lambda _q, _s, resolved_customer_id=None: (
                "SELECT * FROM public.internal_audit_notes"
            )
        )
        with pytest.raises(ValueError, match="invalid schema"):
            pipeline.run("Dump audit notes")
    finally:
        ro_db.close()
        app_db.close()
        _drop_test_database(real_postgres_server, dbname)


def test_real_connection_pool_reuses_connections_recovers_on_error_and_times_out(
    real_postgres_server,
):
    dbname = _create_test_database(real_postgres_server)
    setup_db = DatabaseConnection(
        host=real_postgres_server["host"],
        port=real_postgres_server["port"],
        dbname=dbname,
        user=real_postgres_server["admin_user"],
        password=real_postgres_server["admin_password"],
        min_size=1,
        max_size=2,
        timeout=0.3,
    )
    single_db = DatabaseConnection(
        host=real_postgres_server["host"],
        port=real_postgres_server["port"],
        dbname=dbname,
        user=real_postgres_server["admin_user"],
        password=real_postgres_server["admin_password"],
        min_size=1,
        max_size=1,
        timeout=0.2,
    )
    try:
        MigrationRunner(db=setup_db).apply_migrations()

        # Verify pooled connection reuse across sequential operations.
        pids = []
        for _ in range(3):
            with setup_db.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_backend_pid();")
                    pids.append(cur.fetchone()[0])
        assert len(set(pids)) == 1

        # Verify exception rolls back transaction and returns connection to pool.
        with pytest.raises(RuntimeError, match="abort tx"):
            with setup_db.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO public.customers (name) VALUES ('RolledBack');"
                    )
                    raise RuntimeError("abort tx")

        with setup_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM public.customers WHERE name = 'RolledBack';"
                )
                assert cur.fetchone()[0] == 0

        # Verify max_size=1 + timeout raises PoolTimeout when second thread waits.
        acquired = Event()
        release = Event()
        from concurrent.futures import ThreadPoolExecutor

        def holder():
            with single_db.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                acquired.set()
                release.wait(timeout=2.0)

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(holder)
            assert acquired.wait(timeout=2.0)
            try:
                with pytest.raises(PoolTimeout):
                    with single_db.connect(timeout=0.15):
                        pass
            finally:
                release.set()
                fut.result(timeout=2.0)
    finally:
        single_db.close()
        setup_db.close()
        _drop_test_database(real_postgres_server, dbname)


def test_migration_rollback_and_checksum_drift_against_real_postgres(
    real_postgres_server, tmp_path
):
    dbname = _create_test_database(real_postgres_server)
    app_db = DatabaseConnection(
        host=real_postgres_server["host"],
        port=real_postgres_server["port"],
        dbname=dbname,
        user=real_postgres_server["admin_user"],
        password=real_postgres_server["admin_password"],
        min_size=1,
        max_size=2,
    )
    try:
        (tmp_path / "001_good.sql").write_text(
            "CREATE TABLE public.rollback_probe (id INTEGER PRIMARY KEY);",
            encoding="utf-8",
        )
        (tmp_path / "002_fail.sql").write_text(
            "INSERT INTO public.nonexistent_table_xyz VALUES (1);",
            encoding="utf-8",
        )
        runner = MigrationRunner(db=app_db, migrations_dir=tmp_path)
        with pytest.raises(psycopg.Error):
            runner.apply_migrations()

        # Both 001 and app_internal.schema_migrations must have rolled back atomically.
        with app_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT to_regclass('public.rollback_probe'), "
                    "to_regclass('app_internal.schema_migrations');"
                )
                assert cur.fetchone() == (None, None)

        # Apply valid migration, then verify checksum drift detection.
        (tmp_path / "002_fail.sql").unlink()
        applied = runner.apply_migrations()
        assert applied["applied"] == ["001_good.sql"]

        (tmp_path / "001_good.sql").write_text(
            "CREATE TABLE public.rollback_probe (id INTEGER PRIMARY KEY, extra TEXT);",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Checksum mismatch"):
            runner.status()
        with pytest.raises(ValueError, match="Checksum mismatch"):
            runner.apply_migrations()
    finally:
        app_db.close()
        _drop_test_database(real_postgres_server, dbname)


def test_runtime_noddl_startup_and_fastapi_repeated_lifecycle(
    real_postgres_server, monkeypatch
):
    dbname = _create_test_database(real_postgres_server)
    runtime_user = f"rag_app_{uuid4().hex[:8]}"
    runtime_pw = "app_noddl_test_pw"
    ro_pw = "ro_lifecycle_test_pw"

    admin_db = DatabaseConnection(
        host=real_postgres_server["host"],
        port=real_postgres_server["port"],
        dbname=dbname,
        user=real_postgres_server["admin_user"],
        password=real_postgres_server["admin_password"],
        min_size=1,
        max_size=2,
    )
    try:
        # Unmigrated database must fail cleanly without attempting DDL.
        with pytest.raises(RuntimeError, match="python -m app.db.migrations"):
            LongTermMemory(db=admin_db).initialize()

        MigrationRunner(db=admin_db).apply_migrations()
        role_sql = ROLES_SQL_PATH.read_text(encoding="utf-8").replace(
            "CHANGE_ME_READONLY_PASSWORD", ro_pw
        )
        with admin_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(role_sql)
                cur.execute(
                    f"""
                    CREATE ROLE "{runtime_user}" WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD '{runtime_pw}';
                    REVOKE CREATE ON DATABASE "{dbname}" FROM "{runtime_user}";
                    GRANT CONNECT ON DATABASE "{dbname}" TO "{runtime_user}";
                    GRANT USAGE ON SCHEMA app_internal TO "{runtime_user}";
                    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE app_internal.long_term_memories TO "{runtime_user}";
                    GRANT USAGE ON SCHEMA public TO "{runtime_user}";
                    GRANT SELECT, INSERT, UPDATE ON TABLE public.customers, public.orders TO "{runtime_user}";
                    GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA app_internal TO "{runtime_user}";
                    GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO "{runtime_user}";
                    """
                )

        # Identical RW and RO roles must be rejected cleanly on startup without leaving open pools.
        same_user_wf = EnterpriseWorkflow(
            app_db=DatabaseConnection(
                host=real_postgres_server["host"],
                port=real_postgres_server["port"],
                dbname=dbname,
                user=runtime_user,
                password=runtime_pw,
                min_size=1,
                max_size=2,
            ),
            readonly_db=DatabaseConnection(
                host=real_postgres_server["host"],
                port=real_postgres_server["port"],
                dbname=dbname,
                user=runtime_user,
                password=runtime_pw,
                readonly=True,
                min_size=1,
                max_size=2,
            ),
        )
        with pytest.raises(DatabaseConfigurationError, match="must not be identical"):
            same_user_wf.initialize_databases()
        assert same_user_wf.app_db.is_open is False
        assert same_user_wf.readonly_db.is_open is False

        # Distinct non-DDL runtime role + rag_readonly across repeated FastAPI lifecycles.
        wf = EnterpriseWorkflow(
            app_db=DatabaseConnection(
                host=real_postgres_server["host"],
                port=real_postgres_server["port"],
                dbname=dbname,
                user=runtime_user,
                password=runtime_pw,
                min_size=1,
                max_size=2,
            ),
            readonly_db=DatabaseConnection(
                host=real_postgres_server["host"],
                port=real_postgres_server["port"],
                dbname=dbname,
                user="rag_readonly",
                password=ro_pw,
                readonly=True,
                min_size=1,
                max_size=2,
            ),
        )
        monkeypatch.setattr(api_main, "workflow", wf)

        for cycle in range(2):
            with TestClient(api_main.app) as client:
                assert wf.app_db.is_open is True
                assert wf.readonly_db.is_open is True
                resp = client.get("/health")
                assert resp.status_code == 200
                wf.long_term_memory.save("u-cycle", "turn", str(cycle))
                assert wf.long_term_memory.list_memories("u-cycle")[0]["memory_value"] == str(cycle)
            assert wf.app_db.is_open is False
            assert wf.readonly_db.is_open is False
    finally:
        admin_db.close()
        _drop_test_database(real_postgres_server, dbname)
