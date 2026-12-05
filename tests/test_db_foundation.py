from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.api import main as api_main
from app.db.connection import (
    DatabaseConfigurationError,
    DatabaseConnection,
)
from app.db.migrations import (
    DEFAULT_MIGRATIONS_DIR,
    MigrationRunner,
    discover_migrations,
)
from app.db.schema import (
    DEFAULT_ALLOWED_SQL_SCHEMAS,
    DEFAULT_ALLOWED_SQL_TABLES,
    DatabaseSchemaInspector,
)
from app.graph.workflow import EnterpriseWorkflow
from app.memory.long_term_memory import LongTermMemory
from app.sql.schema_formatter import SchemaFormatter
from app.sql.sql_pipeline import SQLPipeline
from app.sql.sql_validator import SQLValidator


# ---------------------------------------------------------------------------
# Environment validation and DatabaseConnection pooling
# ---------------------------------------------------------------------------


def _clear_pg_env(monkeypatch):
    for key in (
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_READONLY_USER",
        "POSTGRES_READONLY_PASSWORD",
        "POSTGRES_POOL_MIN_SIZE",
        "POSTGRES_POOL_MAX_SIZE",
        "POSTGRES_POOL_TIMEOUT",
        "POSTGRES_CONNECT_TIMEOUT",
        "SCHEMA_CACHE_TTL_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)


def _set_valid_pg_env(monkeypatch):
    monkeypatch.setenv("POSTGRES_HOST", "127.0.0.1")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "enterprise_rag")
    monkeypatch.setenv("POSTGRES_USER", "rag_app")
    monkeypatch.setenv("POSTGRES_PASSWORD", "app-secret-pass")
    monkeypatch.setenv("POSTGRES_READONLY_USER", "rag_readonly")
    monkeypatch.setenv("POSTGRES_READONLY_PASSWORD", "ro-secret-pass")


def test_lazy_init_does_not_fail_without_env(monkeypatch):
    _clear_pg_env(monkeypatch)
    db = DatabaseConnection()
    ro_db = DatabaseConnection.for_readonly()
    assert db.is_open is False
    assert ro_db.readonly is True


def test_missing_env_vars_produce_clear_errors(monkeypatch):
    _clear_pg_env(monkeypatch)
    db = DatabaseConnection()

    with pytest.raises(DatabaseConfigurationError) as exc_info:
        db.validate_config()

    message = str(exc_info.value)
    for key in (
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
    ):
        assert key in message


def test_readonly_requires_separate_readonly_credentials(monkeypatch):
    _clear_pg_env(monkeypatch)
    monkeypatch.setenv("POSTGRES_HOST", "127.0.0.1")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "enterprise_rag")
    monkeypatch.setenv("POSTGRES_USER", "rag_app")
    monkeypatch.setenv("POSTGRES_PASSWORD", "app-secret-pass")

    ro_db = DatabaseConnection.for_readonly()
    with pytest.raises(DatabaseConfigurationError) as exc_info:
        ro_db.validate_config()

    message = str(exc_info.value)
    assert "POSTGRES_READONLY_USER" in message
    assert "POSTGRES_READONLY_PASSWORD" in message

    # Identical RW and RO usernames must be rejected on both env and pair checks.
    monkeypatch.setenv("POSTGRES_READONLY_USER", "rag_app")
    monkeypatch.setenv("POSTGRES_READONLY_PASSWORD", "ro-secret-pass")
    with pytest.raises(DatabaseConfigurationError, match="must not match"):
        DatabaseConnection.for_readonly().validate_config()

    app_explicit = DatabaseConnection(
        host="127.0.0.1",
        port=5432,
        dbname="enterprise_rag",
        user="shared_user",
        password="pw1",
    )
    ro_explicit = DatabaseConnection(
        host="127.0.0.1",
        port=5432,
        dbname="enterprise_rag",
        user="shared_user",
        password="pw2",
        readonly=True,
    )
    with pytest.raises(DatabaseConfigurationError, match="must not be identical"):
        DatabaseConnection.assert_distinct_roles(app_explicit, ro_explicit)


def test_app_and_readonly_resolve_distinct_env_credentials(monkeypatch):
    _set_valid_pg_env(monkeypatch)
    app_settings = DatabaseConnection().validate_config()
    ro_settings = DatabaseConnection.for_readonly().validate_config()

    assert app_settings.user == "rag_app"
    assert app_settings.password == "app-secret-pass"
    assert ro_settings.user == "rag_readonly"
    assert ro_settings.password == "ro-secret-pass"
    assert ro_settings.readonly is True


def test_pool_timeout_surfaces_sanitized_auth_failure(monkeypatch):
    from psycopg_pool import PoolTimeout

    _set_valid_pg_env(monkeypatch)
    broken_pool = MagicMock()
    broken_pool.closed = False
    broken_pool.open.side_effect = PoolTimeout("pool initialization incomplete")

    with (
        patch("app.db.connection.ConnectionPool", return_value=broken_pool),
        patch(
            "app.db.connection.psycopg.connect",
            side_effect=RuntimeError(
                'FATAL: password authentication failed for user "rag_readonly" '
                "(secret ro-secret-pass)"
            ),
        ),
    ):
        ro_db = DatabaseConnection.for_readonly()
        with pytest.raises(RuntimeError) as exc_info:
            ro_db.initialize_pool(wait=True)

    msg = str(exc_info.value)
    assert "read-only pool initialization failed" in msg
    assert "rag_readonly" in msg
    assert "password authentication failed" in msg
    assert "ro-secret-pass" not in msg
    broken_pool.close.assert_called_once()


@pytest.mark.parametrize(
    "overrides",
    [
        {"port": "not-a-number"},
        {"port": 0},
        {"port": 70000},
        {"min_size": -1},
        {"max_size": 0},
        {"min_size": 5, "max_size": 2},
        {"timeout": 0},
        {"timeout": -1.0},
        {"timeout": float("nan")},
        {"connect_timeout": 0},
    ],
)
def test_invalid_pool_or_port_settings_raise_configuration_error(
    monkeypatch, overrides
):
    _set_valid_pg_env(monkeypatch)
    db = DatabaseConnection(**overrides)

    with pytest.raises(DatabaseConfigurationError):
        db.validate_config()


def test_pool_lifecycle_open_close_and_failed_open_cleanup(monkeypatch):
    _set_valid_pg_env(monkeypatch)
    fake_pool = MagicMock()
    fake_pool.closed = False
    fake_pool.timeout = 5.0
    fake_pool.get_stats.return_value = {"pool_size": 2, "pool_available": 2}

    with patch("app.db.connection.ConnectionPool", return_value=fake_pool) as cls:
        db = DatabaseConnection(min_size=2, max_size=6, timeout=3.5)
        pool = db.initialize_pool(wait=True)

        assert pool is fake_pool
        assert db.is_open is True
        assert db.get_pool_stats() == {"pool_size": 2, "pool_available": 2}
        cls.assert_called_once()
        kwargs = cls.call_args.kwargs
        assert kwargs["min_size"] == 2
        assert kwargs["max_size"] == 6
        assert kwargs["timeout"] == 3.5
        assert kwargs["open"] is False
        assert kwargs["configure"] is None
        assert kwargs["reset"] is DatabaseConnection._reset_readwrite_connection
        fake_pool.open.assert_called_once_with(wait=True, timeout=3.5)

        db.close()
        fake_pool.close.assert_called_once()
        assert db.is_open is False
        assert db.get_pool_stats() is None

    # Failed pool.open() must close the pool cleanly before re-raising.
    broken_pool = MagicMock()
    broken_pool.closed = False
    broken_pool.open.side_effect = RuntimeError("Cannot reach PostgreSQL")
    with patch("app.db.connection.ConnectionPool", return_value=broken_pool):
        db2 = DatabaseConnection()
        with pytest.raises(RuntimeError, match="Cannot reach PostgreSQL"):
            db2.initialize_pool(wait=True)
        broken_pool.close.assert_called_once()
        assert db2.is_open is False


def test_readonly_pool_configures_and_resets_read_only_flag(monkeypatch):
    _set_valid_pg_env(monkeypatch)
    fake_pool = MagicMock()
    fake_pool.closed = False

    with patch("app.db.connection.ConnectionPool", return_value=fake_pool) as cls:
        ro_db = DatabaseConnection.for_readonly()
        ro_db.initialize_pool(wait=True)

        kwargs = cls.call_args.kwargs
        assert kwargs["configure"] is DatabaseConnection._configure_readonly_connection
        assert kwargs["reset"] is DatabaseConnection._reset_readonly_connection
        ro_db.close()

    conn = SimpleNamespace(read_only=False)
    DatabaseConnection._configure_readonly_connection(conn)
    assert conn.read_only is True

    conn.read_only = False
    DatabaseConnection._reset_readonly_connection(conn)
    assert conn.read_only is True

    DatabaseConnection._reset_readwrite_connection(conn)
    assert conn.read_only is False


def test_nested_pool_acquisition_on_same_thread_raises(monkeypatch):
    _set_valid_pg_env(monkeypatch)
    fake_conn = MagicMock()

    @contextmanager
    def fake_pool_connection(timeout=None):
        yield fake_conn

    fake_pool = MagicMock()
    fake_pool.closed = False
    fake_pool.timeout = 5.0
    fake_pool.connection.side_effect = fake_pool_connection

    with patch("app.db.connection.ConnectionPool", return_value=fake_pool):
        db = DatabaseConnection()
        with db.connect() as conn1:
            assert conn1 is fake_conn
            with pytest.raises(RuntimeError, match="Nested database pool"):
                with db.connect():
                    pass

        # Depth resets properly after leaving outer context.
        with db.connect() as conn2:
            assert conn2 is fake_conn

        db.close()


# ---------------------------------------------------------------------------
# Migrations discovery and checksum enforcement
# ---------------------------------------------------------------------------


def test_discover_migrations_returns_ordered_sql_files():
    migrations = discover_migrations(DEFAULT_MIGRATIONS_DIR)
    filenames = [item.filename for item in migrations]

    assert filenames == [
        "001_create_business_tables.sql",
        "002_move_long_term_memories_to_app_internal.sql",
        "003_add_langgraph_checkpoints.sql",
        "004_add_users_table.sql",
    ]
    assert all(len(item.checksum) == 64 for item in migrations)


def test_discover_migrations_rejects_invalid_and_duplicate_files(tmp_path):
    (tmp_path / "bad_name.sql").write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid migration filename"):
        discover_migrations(tmp_path)

    (tmp_path / "bad_name.sql").unlink()
    (tmp_path / "001_first.sql").write_text("SELECT 1;", encoding="utf-8")
    (tmp_path / "001_duplicate.sql").write_text("SELECT 2;", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate migration version"):
        discover_migrations(tmp_path)


def test_migration_runner_detects_checksum_drift(tmp_path):
    (tmp_path / "001_init.sql").write_text("SELECT 1;", encoding="utf-8")

    db = MagicMock()
    conn = db.connect.return_value.__enter__.return_value
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = [
        ("001", "001_init.sql", "0" * 64),
    ]

    runner = MigrationRunner(db=db, migrations_dir=tmp_path)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        runner.apply_migrations()


# ---------------------------------------------------------------------------
# Schema inspector: allowlist, single-connection, TTL cache, concurrency
# ---------------------------------------------------------------------------


def _make_schema_mock_db():
    db = MagicMock()
    conn = db.connect.return_value.__enter__.return_value
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchall.side_effect = [
        [("customers",), ("long_term_memories",), ("orders",), ("secret_table",)],
        [
            ("customers", "customer_id", "integer", "NO", None, 1),
            ("customers", "name", "text", "NO", None, 2),
            ("long_term_memories", "id", "bigint", "NO", None, 1),
            ("long_term_memories", "memory_value", "text", "NO", None, 2),
            ("orders", "order_id", "integer", "NO", None, 1),
            ("orders", "customer_id", "integer", "NO", None, 2),
            ("secret_table", "token", "text", "NO", None, 1),
        ],
        [
            ("customers", "customer_id"),
            ("long_term_memories", "id"),
            ("orders", "order_id"),
        ],
        [
            ("orders", "customer_id", "customers", "customer_id"),
            ("orders", "secret_id", "secret_table", "id"),
        ],
    ]
    return db


@pytest.mark.parametrize(
    "bad_schema",
    ["", "app_internal", "APP_INTERNAL", "pg_catalog", "information_schema", "pg_toast", "pg_temp_1"],
)
def test_schema_inspector_rejects_disallowed_schema_names(bad_schema):
    with pytest.raises(ValueError, match="Disallowed or invalid schema"):
        DatabaseSchemaInspector(MagicMock(), schema_name=bad_schema)


def test_schema_inspector_uses_one_connection_and_filters_allowlist():
    db = _make_schema_mock_db()
    inspector = DatabaseSchemaInspector(db, cache_ttl_seconds=60.0)

    schema = inspector.get_schema()

    assert db.connect.call_count == 1
    assert schema["tables"] == ["customers", "orders"]
    assert schema["allowed_tables"] == ["customers", "orders"]
    assert {col[0] for col in schema["columns"]} == {"customers", "orders"}
    assert schema["primary_keys"] == [
        ("customers", "customer_id"),
        ("orders", "order_id"),
    ]
    # Foreign key referencing unapproved secret_table must be excluded.
    assert schema["foreign_keys"] == [
        ("orders", "customer_id", "customers", "customer_id"),
    ]


def test_schema_cache_hits_expires_invalidates_and_copies_safely():
    now = [100.0]
    db = MagicMock()
    conn = db.connect.return_value.__enter__.return_value
    cursor = conn.cursor.return_value.__enter__.return_value

    def next_fetchall():
        call_num = cursor.execute.call_count % 4
        if call_num == 1:
            return [("customers",), ("orders",)]
        if call_num == 2:
            return [("customers", "customer_id", "integer", "NO", None, 1)]
        if call_num == 3:
            return [("customers", "customer_id")]
        return []

    cursor.fetchall.side_effect = next_fetchall

    inspector = DatabaseSchemaInspector(
        db, cache_ttl_seconds=10.0, clock=lambda: now[0]
    )
    formatter = SchemaFormatter()

    first, fmt1 = inspector.get_schema_with_formatted(formatter)
    assert db.connect.call_count == 1
    assert "TABLE customers" in fmt1

    # Mutating caller copy must not corrupt cached schema.
    first["tables"].append("hacked_table")

    now[0] = 105.0
    second, fmt2 = inspector.get_schema_with_formatted(formatter)
    assert db.connect.call_count == 1
    assert second["tables"] == ["customers", "orders"]
    assert fmt2 == fmt1

    # Expiry triggers one fresh inspection.
    now[0] = 110.0
    _ = inspector.get_schema()
    assert db.connect.call_count == 2

    # Explicit invalidation triggers fresh inspection immediately.
    inspector.invalidate_cache()
    _ = inspector.get_schema()
    assert db.connect.call_count == 3


def test_schema_cache_is_thread_safe_under_concurrent_cold_reads():
    now = [1.0]
    db = MagicMock()
    conn = db.connect.return_value.__enter__.return_value
    cursor = conn.cursor.return_value.__enter__.return_value

    def next_fetchall():
        call_num = cursor.execute.call_count % 4
        if call_num == 1:
            return [("customers",), ("orders",)]
        if call_num == 2:
            return [("customers", "name", "text", "NO", None, 1)]
        return []

    cursor.fetchall.side_effect = next_fetchall

    inspector = DatabaseSchemaInspector(
        db, cache_ttl_seconds=60.0, clock=lambda: now[0]
    )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: inspector.get_schema(), range(16)))

    assert db.connect.call_count == 1
    assert all(res["tables"] == ["customers", "orders"] for res in results)


# ---------------------------------------------------------------------------
# SQL access isolation & memory schema isolation
# ---------------------------------------------------------------------------


def test_sql_validator_blocks_app_internal_and_unapproved_tables_even_if_in_schema():
    poisoned_schema = {
        "schema": "public",
        "schemas": ["public", "app_internal"],
        "tables": ["customers", "orders", "long_term_memories", "extra_secret"],
        "columns": [
            ("customers", "customer_id", "integer", "NO", None, 1),
            ("customers", "name", "text", "NO", None, 2),
            ("orders", "order_id", "integer", "NO", None, 1),
            ("orders", "customer_id", "integer", "NO", None, 2),
            ("long_term_memories", "user_id", "varchar", "NO", None, 1),
            ("long_term_memories", "memory_value", "text", "NO", None, 2),
            ("extra_secret", "api_key", "text", "NO", None, 1),
        ],
    }

    validator = SQLValidator(
        allowed_tables=DEFAULT_ALLOWED_SQL_TABLES,
        allowed_schemas=DEFAULT_ALLOWED_SQL_SCHEMAS,
    )

    assert validator.validate_schema(
        "SELECT name FROM customers", poisoned_schema
    ) is True
    assert validator.validate_schema(
        "SELECT * FROM app_internal.long_term_memories", poisoned_schema
    ) is False
    assert validator.validate_schema(
        "SELECT * FROM public.long_term_memories", poisoned_schema
    ) is False
    assert validator.validate_schema(
        "SELECT * FROM long_term_memories", poisoned_schema
    ) is False
    assert validator.validate_schema(
        "SELECT * FROM extra_secret", poisoned_schema
    ) is False
    assert validator.validate_schema(
        "SELECT c.name FROM customers c WHERE EXISTS "
        "(SELECT 1 FROM app_internal.long_term_memories m WHERE m.user_id = c.name)",
        poisoned_schema,
    ) is False


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT version()",
        "SELECT current_user",
        "SELECT session_user",
        "SELECT current_database()",
        "SELECT current_schema()",
        "SELECT generate_series(1, 100000000)",
        "SELECT * FROM generate_series(1, 10)",
        "SELECT xmltable('/a' PASSING '<a>1</a>' COLUMNS x text)",
    ],
)
def test_sql_validator_blocks_metadata_and_amplification_functions(sql):
    assert SQLValidator().validate_read_only(sql) is False


def test_long_term_memory_targets_app_internal_schema():
    db = MagicMock()
    conn = db.connect.return_value.__enter__.return_value
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = (True, True, False)
    cursor.fetchall.return_value = []
    cursor.rowcount = 1

    memory = LongTermMemory(db=db)
    memory.initialize()
    memory.save("u1", "k1", "v1")
    memory.search("u1", "v1")
    memory.list_memories("u1")
    memory.delete("u1", "k1")

    executed_sql = [call.args[0] for call in cursor.execute.call_args_list]
    assert "CREATE SCHEMA" not in executed_sql[0].upper()
    assert "CREATE TABLE" not in executed_sql[0].upper()
    assert "app_internal.long_term_memories" in executed_sql[0]
    assert all("app_internal.long_term_memories" in sql for sql in executed_sql)


def test_long_term_memory_initialize_reports_missing_migrations():
    db = MagicMock()
    conn = db.connect.return_value.__enter__.return_value
    cursor = conn.cursor.return_value.__enter__.return_value
    memory = LongTermMemory(db=db)

    cursor.fetchone.return_value = (False, False, False)
    with pytest.raises(RuntimeError, match="python -m app.db.migrations"):
        memory.initialize()

    cursor.fetchone.return_value = (False, False, True)
    with pytest.raises(RuntimeError, match="public.long_term_memories"):
        memory.initialize()


def test_sql_pipeline_and_workflow_separate_rw_and_readonly_pools():
    pipeline = SQLPipeline()
    assert pipeline.db.readonly is True
    assert pipeline.schema_inspector.db is pipeline.db
    assert pipeline.sql_executor.db is pipeline.db
    assert pipeline.ambiguity_checker.db is pipeline.db
    assert pipeline.sql_validator.allowed_tables == DEFAULT_ALLOWED_SQL_TABLES

    app_db = MagicMock()
    ro_db = MagicMock()
    wf = EnterpriseWorkflow(app_db=app_db, readonly_db=ro_db)

    assert wf.long_term_memory.db is app_db
    assert wf.purchase_writer.db is app_db
    sql_pipe = wf._get_sql_pipeline("t1", "u1")
    assert sql_pipe.db is ro_db
    assert sql_pipe.schema_inspector is wf.schema_inspector

    wf.initialize_databases()
    app_db.initialize_pool.assert_called_once_with(wait=True)
    ro_db.initialize_pool.assert_called_once_with(wait=True)

    wf.close()
    app_db.close.assert_called_once()
    ro_db.close.assert_called_once()

    # Partial failure during initialize_databases() must close already-opened app_db.
    app_db2 = MagicMock()
    ro_db2 = MagicMock()
    ro_db2.initialize_pool.side_effect = RuntimeError("readonly failed")
    wf2 = EnterpriseWorkflow(app_db=app_db2, readonly_db=ro_db2)
    with pytest.raises(RuntimeError, match="readonly failed"):
        wf2.initialize_databases()
    app_db2.close.assert_called_once()
    ro_db2.close.assert_called_once()


def test_pool_weakref_finalizer_and_repeated_reopen(monkeypatch):
    import gc

    _set_valid_pg_env(monkeypatch)
    created_pools = []

    def make_pool(*args, **kwargs):
        p = MagicMock()
        p.closed = False
        created_pools.append(p)
        return p

    with patch("app.db.connection.ConnectionPool", side_effect=make_pool):
        # 1. Explicit close detaches finalizer cleanly.
        db = DatabaseConnection()
        db.initialize_pool(wait=True)
        assert db._pool_finalizer is not None and db._pool_finalizer.alive
        db.close()
        assert db._pool_finalizer is None
        created_pools[0].close.assert_called_once()

        # 2. Reopening creates a fresh pool and finalizer cleanly.
        db.initialize_pool(wait=True)
        assert len(created_pools) == 2
        assert db._pool_finalizer is not None and db._pool_finalizer.alive
        db.close()

        # 3. Dropped DatabaseConnection triggers weakref.finalize cleanup on GC.
        leaked_db = DatabaseConnection()
        leaked_db.initialize_pool(wait=True)
        leaked_pool = created_pools[2]
        del leaked_db
        gc.collect()
        leaked_pool.close.assert_called_once()


def test_api_lifespan_initializes_and_closes_database_pools(monkeypatch):
    import asyncio

    fake_wf = MagicMock()
    monkeypatch.setattr(api_main, "workflow", fake_wf)

    async def run():
        async with api_main.lifespan(api_main.app):
            fake_wf.long_term_memory.initialize.assert_called_once()
            fake_wf.initialize_databases.assert_called_once()

    asyncio.run(run())
    fake_wf.close.assert_called_once()

    # Failed startup must still invoke workflow.close().
    fake_wf2 = MagicMock()
    fake_wf2.initialize_databases.side_effect = RuntimeError("init failed")
    monkeypatch.setattr(api_main, "workflow", fake_wf2)

    async def run_fail():
        with pytest.raises(RuntimeError, match="init failed"):
            async with api_main.lifespan(api_main.app):
                pass

    asyncio.run(run_fail())
    fake_wf2.close.assert_called_once()
