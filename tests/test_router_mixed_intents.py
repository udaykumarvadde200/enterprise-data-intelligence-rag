import pytest

from app.graph.router import QueryRouter


@pytest.mark.parametrize(
    "question",
    [
        "What is the company refund policy for enterprise customers?",
        "refund policy for enterprise customers",
        "What does the contract say about customer orders?",
        "Show me the policy",
        "Show me the sales report",
        "List all guidelines for handling orders",
    ],
)
def test_document_questions_with_incidental_database_nouns_route_to_rag(question):
    assert QueryRouter().route(question) == "rag"


@pytest.mark.parametrize(
    "question",
    [
        "Does the policy match the database records?",
        "How many customers are covered by the refund policy?",
        "Does the contract total match the revenue in the orders table?",
        "Compare the policy with the database",
        "According to the document, and how many orders were placed?",
    ],
)
def test_clear_cross_source_questions_still_route_to_hybrid(question):
    assert QueryRouter().route(question) == "hybrid"


@pytest.mark.parametrize(
    "question",
    [
        "Show me all customers",
        "Show me all orders",
        "How many orders are there?",
        "List all customers in Kochi",
        "What is the average order amount?",
        "Who has the highest order?",
        "How many customers are there?",
    ],
)
def test_database_questions_still_route_to_sql(question):
    assert QueryRouter().route(question) == "sql"


@pytest.mark.parametrize(
    "question",
    [
        "What is in the resume?",
        "Summarize the uploaded document",
        "What is the project status and target completion date?",
        "According to the documents, what triggers diagnostic code ERR-AUTH-719?",
        "What does the document say about TIER-PLAT-GOLD uptime commitment and service credit below 99.95%?",
    ],
)
def test_document_only_questions_still_route_to_rag(question):
    assert QueryRouter().route(question) == "rag"


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Show me orders below 500", "sql"),
        ("Which customers have orders below 500 according to the policy?", "hybrid"),
    ],
)
def test_comparator_phrases_require_database_context_for_hybrid(question, expected):
    assert QueryRouter().route(question) == expected


@pytest.mark.parametrize("question", ["hi", "Can you help me?", "thanks", "oh ok"])
def test_conversation_still_routes_to_general(question):
    assert QueryRouter().route(question) == "general"


@pytest.mark.parametrize(
    "question",
    [
        "What are the API rate limits?",
        "How many requests per minute are allowed?",
        "What is the maximum document upload size?",
        "What happens when a client receives HTTP 429?",
        "How many concurrent ingestion workers are allowed?",
        "What protections prevent long-running SQL queries from affecting the database?",
        "What are all the limits imposed on API requests and document uploads?",
        "Compare API request throttling with document ingestion throttling.",
        "Do internal health probes bypass rate limiting?",
        "How many concurrent ingestion workers are allowed per tenant?",
    ],
)
def test_api_specification_and_rate_limit_queries_route_to_rag(question):
    assert QueryRouter().route(question) == "rag"


@pytest.mark.parametrize(
    "question",
    [
        "How many vacation days off do staff earn per year and how many can roll over?",
        "How much money can new remote hires spend on setting up their home desk and chair?",
        "What happens if an employee loses their two-factor login device?",
        "What encryption and retention rules apply to customer tax and payment records?",
        "What does alert code IAM-BYPASS-09 track and how long is a temporary bypass token valid?",
        "What triggers diagnostic code ERR-AUTH-719 and how long is the lockout?",
    ],
)
def test_enterprise_hr_security_and_compliance_queries_route_to_rag(question):
    assert QueryRouter().route(question) == "rag"
