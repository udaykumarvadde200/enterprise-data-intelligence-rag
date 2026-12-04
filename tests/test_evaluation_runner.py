import pytest
from langchain_core.documents import Document

from app.evaluation.dataset import BenchmarkCase
from app.evaluation.runner import (
    EvaluationCase,
    evaluate_retrieval_suite,
    evaluate_retriever,
)


def test_evaluator_calculates_average_metrics():
    cases = [
        EvaluationCase(
            query="customer security",
            relevant_ids=frozenset({"doc-1"}),
        ),
        EvaluationCase(
            query="employee leave",
            relevant_ids=frozenset({"doc-3"}),
        ),
    ]

    results = {
        "customer security": ["doc-1", "doc-2"],
        "employee leave": ["doc-4", "doc-3"],
    }

    result = evaluate_retriever(
        cases,
        retrieve=lambda query: results[query],
        k=2,
    )

    assert result.total_queries == 2
    assert result.k == 2
    assert result.recall_at_k == pytest.approx(1.0)
    assert result.mrr_at_k == pytest.approx(0.75)


def test_evaluator_rejects_empty_cases():
    with pytest.raises(ValueError, match="Evaluation cases must not be empty"):
        evaluate_retriever([], retrieve=lambda query: [], k=5)


@pytest.mark.parametrize("k", [0, -1])
def test_evaluator_rejects_nonpositive_k(k):
    case = EvaluationCase(
        query="test",
        relevant_ids=frozenset({"doc-1"}),
    )

    with pytest.raises(ValueError, match="k must be greater than zero"):
        evaluate_retriever(
            [case],
            retrieve=lambda query: ["doc-1"],
            k=k,
        )


def test_evaluate_retrieval_suite_separates_answerable_and_unanswerable_denominators():
    cases = [
        BenchmarkCase(
            case_id="c1",
            query="q1",
            relevant_ids=frozenset({"d1"}),
            category="exact_keyword",
            split="validation",
        ),
        BenchmarkCase(
            case_id="c2",
            query="q2",
            relevant_ids=frozenset({"d1", "d2"}),
            category="multi_source",
            split="validation",
        ),
        BenchmarkCase(
            case_id="c3",
            query="q3",
            relevant_ids=frozenset(),
            category="unanswerable",
            split="validation",
        ),
    ]

    def doc(src, score=0.5):
        return Document(page_content="x", metadata={"source": src, "rerank_score": score})

    mapping = {
        # Duplicate chunks from d1 should deduplicate to ["d1", "d2"] at document level.
        "q1": [doc("d1"), doc("d1"), doc("d3")],
        "q2": [doc("d2"), doc("d1")],
        "q3": [],
    }

    suite = evaluate_retrieval_suite(cases, retrieve=lambda q: mapping[q], ks=(1, 3, 5))

    agg = suite["aggregate"]
    assert agg["counts"] == {
        "total_queries": 3,
        "answerable_queries": 2,
        "multi_source_queries": 1,
        "unanswerable_queries": 1,
    }
    assert agg["recall_at"]["1"] == pytest.approx(0.75)
    assert agg["recall_at"]["3"] == pytest.approx(1.0)
    assert agg["mrr_at"]["1"] == pytest.approx(1.0)
    assert agg["multi_source_coverage_at"]["1"] == pytest.approx(0.0)
    assert agg["multi_source_coverage_at"]["3"] == pytest.approx(1.0)
    assert agg["unanswerable_rejection_rate"] == pytest.approx(1.0)
    assert set(suite["by_category"]) == {"exact_keyword", "multi_source", "unanswerable"}
    assert suite["by_category"]["unanswerable"]["recall_at"]["5"] is None
    assert suite["by_category"]["unanswerable"]["unanswerable_rejection_rate"] == 1.0