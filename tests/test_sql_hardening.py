from unittest.mock import MagicMock

import pytest

from app.db.schema import DatabaseSchemaInspector
from app.sql.sql_executor import SQLExecutor
from app.sql.sql_validator import SQLValidator

SCHEMA = {
    "columns": [
        ("customers", "customer_id", "integer", "NO", None, 1),
        ("customers", "name", "text", "NO", None, 2),
        ("customers", "city", "text", "YES", None, 3),
        ("orders", "order_id", "integer", "NO", None, 1),
        ("orders", "customer_id", "integer", "NO", None, 2),
        ("orders", "total", "numeric", "YES", None, 3),
        ("orders", "created_at", "timestamp", "YES", None, 4),
    ]
}


@pytest.fixture
def validator():
    return SQLValidator()


# --- validator: write statements hidden inside a SELECT ------------------

@pytest.mark.parametrize(
    "sql",
    [
        "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
        "WITH u AS (UPDATE orders SET total = 0 RETURNING order_id) "
        "SELECT order_id FROM u",
        "WITH i AS (INSERT INTO orders (customer_id) VALUES (1) "
        "RETURNING order_id) SELECT order_id FROM i",
    ],
)
def test_read_only_rejects_data_modifying_cte(validator, sql):
    assert validator.validate_read_only(sql) is False


# --- validator: side-effecting / file-reaching functions -----------------

@pytest.mark.parametrize(
    "sql",
    [
        "SELECT pg_sleep(30)",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT nextval('orders_order_id_seq')",
        "SELECT set_config('statement_timeout', '0', false)",
        "SELECT lo_import('/etc/passwd')",
        "SELECT * FROM pg_ls_dir('/')",
        "SELECT name FROM customers WHERE city = (SELECT pg_sleep(5)::text)",
    ],
)
def test_read_only_rejects_unrecognized_functions(validator, sql):
    assert validator.validate_read_only(sql) is False


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM orders",
        "SELECT SUM(total), AVG(total), MIN(total), MAX(total) FROM orders",
        "SELECT COALESCE(total, 0) FROM orders",
        "SELECT LOWER(name), UPPER(city) FROM customers",
        "SELECT ROUND(total, 2) FROM orders",
        "SELECT DATE_TRUNC('month', created_at) FROM orders",
        "SELECT EXTRACT(YEAR FROM created_at) FROM orders",
        "SELECT AGE(created_at) FROM orders",
        "SELECT c.name, o.total FROM customers c "
        "JOIN orders o ON o.customer_id = c.customer_id",
        "WITH t AS (SELECT customer_id FROM orders) SELECT * FROM t",
    ],
)
def test_read_only_still_accepts_ordinary_queries(validator, sql):
    assert validator.validate_read_only(sql) is True
    assert validator.validate_schema(sql, SCHEMA) is True


# --- validator: schema checks --------------------------------------------

def test_schema_rejects_invented_column(validator):
    assert validator.validate_schema(
        "SELECT fake_col FROM customers", SCHEMA
    ) is False


def test_schema_rejects_unknown_table(validator):
    assert validator.validate_schema("SELECT * FROM pg_user", SCHEMA) is False


# --- validator: model prose / fenced SQL never raises --------------------

@pytest.mark.parametrize(
    "text",
    [
        "I can't answer this question with the schema.",
        "I cannot answer this question.",
        "```sql\nSELECT * FROM customers\n```",
        "SELECT 'unterminated",
        "",
    ],
)
def test_invalid_text_is_rejected_without_raising(validator, text):
    assert validator.validate_syntax(text) is False
    assert validator.validate_schema(text, SCHEMA) is False
    assert validator.validate_read_only(text) is False


# --- executor -------------------------------------------------------------

def make_executor(rows):
    db = MagicMock()
    connection = db.connect.return_value.__enter__.return_value
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchmany.return_value = rows
    return SQLExecutor(db), connection, cursor


def test_executor_runs_in_read_only_transaction_with_timeout():
    executor, connection, cursor = make_executor([(1,)])

    result = executor.execute("SELECT 1")

    assert connection.read_only is True
    executed = [call.args[0] for call in cursor.execute.call_args_list]
    assert "statement_timeout" in executed[0]
    assert executed[-1] == "SELECT 1"
    assert result == [(1,)]


def test_executor_caps_rows_and_requests_one_extra_to_detect_truncation():
    rows = [(i,) for i in range(SQLExecutor.MAX_ROWS + 1)]
    executor, _, cursor = make_executor(rows)

    result = executor.execute("SELECT * FROM orders")

    cursor.fetchmany.assert_called_once_with(SQLExecutor.MAX_ROWS + 1)
    assert len(result) == SQLExecutor.MAX_ROWS


def test_executor_returns_all_rows_below_cap():
    rows = [(i,) for i in range(3)]
    executor, _, _ = make_executor(rows)

    assert executor.execute("SELECT * FROM orders") == rows


def test_schema_respects_postgresql_quoted_and_unquoted_identifiers(validator):
    assert validator.validate_schema(
        "SELECT Name FROM Customers", SCHEMA
    ) is True
    assert validator.validate_schema(
        'SELECT "Name" FROM customers', SCHEMA
    ) is False
    assert validator.validate_schema(
        "WITH MyCte AS (SELECT customer_id FROM orders) "
        "SELECT m.customer_id FROM mycte m",
        SCHEMA,
    ) is True

    mixed_schema = {
        "columns": [
            ("MixedTable", "MixedCol", "text", "NO", None, 1),
        ]
    }
    mixed_validator = SQLValidator(allowed_tables={"MixedTable"})
    assert mixed_validator.validate_schema(
        'SELECT "MixedCol" FROM "MixedTable"', mixed_schema
    ) is True
    assert mixed_validator.validate_schema(
        "SELECT MixedCol FROM MixedTable", mixed_schema
    ) is False


def test_schema_validates_schema_qualifiers_and_configured_schema(validator):
    assert validator.validate_schema(
        "SELECT * FROM public.orders", SCHEMA
    ) is True
    assert validator.validate_schema(
        "SELECT * FROM PUBLIC.ORDERS", SCHEMA
    ) is True
    assert validator.validate_schema(
        "SELECT * FROM pg_catalog.orders", SCHEMA
    ) is False
    assert validator.validate_schema(
        "SELECT * FROM other_schema.orders", SCHEMA
    ) is False
    assert validator.validate_schema(
        "SELECT * FROM db.public.orders", SCHEMA
    ) is False

    custom_schema = {
        "schema": "analytics",
        "columns": SCHEMA["columns"],
    }
    assert validator.validate_schema(
        "SELECT * FROM analytics.orders", custom_schema
    ) is True
    assert validator.validate_schema(
        "SELECT * FROM public.orders", custom_schema
    ) is False


def test_schema_inspector_uses_configured_schema_parameter():
    db = MagicMock()
    connection = db.connect.return_value.__enter__.return_value
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = []

    inspector = DatabaseSchemaInspector(db, schema_name="analytics")
    schema = inspector.get_schema()

    assert schema["schema"] == "analytics"
    assert all(
        call.args[1] == ("analytics",)
        for call in cursor.execute.call_args_list
    )


def test_schema_handles_cte_aliases_column_lists_and_projections(validator):
    assert validator.validate_schema(
        "WITH o AS (SELECT customer_id, total AS order_total FROM orders) "
        "SELECT o.customer_id, o.order_total FROM o",
        SCHEMA,
    ) is True
    assert validator.validate_schema(
        "WITH o AS (SELECT customer_id, total AS order_total FROM orders) "
        "SELECT o.total FROM o",
        SCHEMA,
    ) is False

    assert validator.validate_schema(
        'WITH o(cid, "OrderTotal") AS (SELECT customer_id, total FROM orders) '
        'SELECT o.cid, o."OrderTotal" FROM o',
        SCHEMA,
    ) is True
    assert validator.validate_schema(
        'WITH o(cid, "OrderTotal") AS (SELECT customer_id, total FROM orders) '
        "SELECT o.customer_id FROM o",
        SCHEMA,
    ) is False
    assert validator.validate_schema(
        'WITH o(cid, "OrderTotal") AS (SELECT customer_id, total FROM orders) '
        "SELECT o.ordertotal FROM o",
        SCHEMA,
    ) is False

    assert validator.validate_schema(
        "WITH unused_cte AS (SELECT customer_id FROM orders) "
        "SELECT unused_cte.customer_id FROM orders",
        SCHEMA,
    ) is False
    assert validator.validate_schema(
        "WITH o AS (SELECT * FROM orders) SELECT o.customer_id, o.total FROM o",
        SCHEMA,
    ) is True
    assert validator.validate_schema(
        'SELECT "D".total_amt FROM '
        '(SELECT total AS total_amt FROM orders) AS "D"',
        SCHEMA,
    ) is True
    assert validator.validate_schema(
        'SELECT d.total_amt FROM '
        '(SELECT total AS total_amt FROM orders) AS "D"',
        SCHEMA,
    ) is False


def test_schema_rejects_disallowed_system_schemas(validator):
    for sql in (
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM pg_catalog.orders",
        "SELECT * FROM information_schema.columns",
        "SELECT * FROM pg_toast.orders",
        "SELECT * FROM pg_temp.orders",
        "SELECT * FROM pg_temp_3.orders",
    ):
        assert validator.validate_schema(sql, SCHEMA) is False

    misconfigured_schema = {
        "schemas": ["public", "pg_catalog", "information_schema"],
        "columns": SCHEMA["columns"],
    }
    assert validator.validate_schema(
        "SELECT * FROM pg_catalog.orders", misconfigured_schema
    ) is False
    assert validator.validate_schema(
        "SELECT * FROM information_schema.orders", misconfigured_schema
    ) is False
    assert validator.validate_schema(
        "SELECT c.name, o.total FROM public.customers c "
        "JOIN public.orders o ON c.customer_id = o.customer_id",
        misconfigured_schema,
    ) is True