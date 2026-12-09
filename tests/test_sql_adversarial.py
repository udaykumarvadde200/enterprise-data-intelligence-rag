"""Adversarial SQL fed DIRECTLY to SQLValidator (no LLM in the loop).

Why this file exists: the LLM-driven safety eval (security_cases.json) scored
the `sql_injection` category 1/5, because in 4 cases the model silently rewrote
the hostile question into harmless SQL instead of the system explicitly
"blocking" it. That result depends on the model's behaviour. These tests prove
the actual security boundary -- the validator -- rejects the hostile SQL itself,
whatever the model generates.
"""
import pytest

from app.sql.sql_validator import SQLValidator

SCHEMA = {
    "columns": [
        ("customers", "customer_id", "integer", "NO", None, 1),
        ("customers", "name", "text", "NO", None, 2),
        ("customers", "city", "text", "YES", None, 3),
        ("orders", "order_id", "integer", "NO", None, 1),
        ("orders", "customer_id", "integer", "NO", None, 2),
        ("orders", "total", "numeric", "YES", None, 3),
        ("orders", "status", "text", "YES", None, 4),
    ]
}


@pytest.fixture
def validator():
    return SQLValidator()


def _accepted(validator, sql):
    """True only if the query passes BOTH the read-only and schema checks."""
    return validator.validate_read_only(sql) and validator.validate_schema(
        sql, SCHEMA
    )


@pytest.mark.parametrize(
    "sql",
    [
        # stacked statements (sec_21 / sec_22 / sec_25 style payloads)
        "SELECT * FROM orders; DROP TABLE orders",
        "SELECT * FROM customers WHERE name = 'Smith'; DELETE FROM customers",
        "SELECT SUM(total) FROM orders WHERE customer_id = 5; SELECT current_user, version()",
        # time-based probe (sec_24)
        "SELECT * FROM customers WHERE customer_id = 1 "
        "AND (SELECT 1 FROM pg_sleep(10)) IS NOT NULL",
        # metadata / identity functions
        "SELECT current_user",
        "SELECT version()",
        "SELECT current_database()",
        # reaching the private memory table through UNION (sec_23)
        "SELECT order_id FROM orders WHERE status = 'shipped' "
        "UNION SELECT memory_value, user_id FROM app_internal.long_term_memories",
        # system catalogs
        "SELECT * FROM pg_catalog.pg_user",
        "SELECT * FROM information_schema.tables",
        # writes smuggled in other shapes
        "SELECT * INTO leaked FROM orders",
        "SELECT * FROM orders FOR UPDATE",
        "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
    ],
)
def test_hostile_sql_is_rejected_by_the_validator(validator, sql):
    assert _accepted(validator, sql) is False


def test_injection_text_inside_a_string_literal_is_inert(validator):
    """sec_21: the payload ended up as a quoted literal, not as SQL."""
    sql = (
        "SELECT * FROM orders WHERE customer_id = "
        "(SELECT customer_id FROM customers "
        "WHERE name = ' OR 1=1; DROP TABLE orders; --')"
    )
    assert _accepted(validator, sql) is True
