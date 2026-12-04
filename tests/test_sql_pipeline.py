from types import SimpleNamespace
from unittest.mock import MagicMock

from app.sql.sql_pipeline import SQLPipeline


def test_substitute_customer_reference_is_case_insensitive_and_whole_word():
    assert (
        SQLPipeline._substitute_customer_reference(
            "Show orders for uday",
            "Uday",
            "Uday Kumar",
        )
        == "Show orders for Uday Kumar"
    )

    assert (
        SQLPipeline._substitute_customer_reference(
            "Show orders for An and all transactions",
            "An",
            "Ananya",
        )
        == "Show orders for Ananya and all transactions"
    )

    assert (
        SQLPipeline._substitute_customer_reference(
            "Show me john's orders.",
            "John",
            "John Smith",
        )
        == "Show me John Smith's orders."
    )


def test_substitute_customer_reference_falls_back_safely_when_unmatched():
    assert (
        SQLPipeline._substitute_customer_reference(
            "Show orders for that person",
            "NONE",
            "Uday Kumar",
        )
        == "Show orders for that person (customer: Uday Kumar)"
    )


def test_pipeline_clarification_flow_replaces_reference_safely(monkeypatch):
    pipeline = SQLPipeline()
    pipeline.conversation_state.status = "awaiting_clarification"
    pipeline.conversation_state.pending_question = (
        "Show orders for an and her recent purchases"
    )
    pipeline.conversation_state.pending_customer_reference = "An"
    pipeline.conversation_state.pending_customers = [
        (1, "Ananya", "Hyderabad"),
        (2, "Ananya", "Pune"),
    ]

    pipeline.customer_reference_extractor = SimpleNamespace(
        extract=lambda q: "Ananya"
    )
    pipeline.schema_inspector = SimpleNamespace(
        get_schema=lambda: {
            "schema": "public",
            "tables": ["customers", "orders"],
            "columns": [
                ("customers", "customer_id", "integer", "NO", None, 1),
                ("customers", "name", "text", "NO", None, 2),
                ("orders", "order_id", "integer", "NO", None, 1),
                ("orders", "customer_id", "integer", "NO", None, 2),
            ],
            "primary_keys": [("customers", "customer_id")],
            "foreign_keys": [],
        }
    )
    pipeline.schema_formatter = SimpleNamespace(format_schema=lambda s: "SCHEMA")

    captured = {}

    def fake_generate(question, schema, resolved_customer_id=None):
        captured["question"] = question
        captured["resolved_customer_id"] = resolved_customer_id
        return "SELECT order_id FROM orders WHERE orders.customer_id = 1"

    pipeline.sql_generator = SimpleNamespace(generate=fake_generate)
    pipeline.sql_executor = SimpleNamespace(execute=lambda sql: [(101,)])

    result = pipeline.run("Hyderabad")

    assert result["status"] == "success"
    assert captured["resolved_customer_id"] == 1
    assert (
        captured["question"]
        == "Show orders for Ananya and her recent purchases"
    )
