import pytest

from app.evaluation.metrics import (
    deduplicate_ids_preserve_order,
    hit_at_k,
    mrr_at_k,
    multi_source_coverage_at_k,
    precision_at_k,
    recall_at_k,
    returned_precision_at_k,
    unanswerable_rejection_rate,
)


def test_recall_at_k_counts_relevant_documents():
    retrieved = ["doc-1", "doc-2", "doc-3"]
    relevant = {"doc-2", "doc-3", "doc-4"}

    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(1 / 3)


def test_recall_at_k_returns_one_when_all_relevant_found():
    assert recall_at_k(
        ["doc-1", "doc-2"],
        {"doc-1", "doc-2"},
        k=2,
    ) == pytest.approx(1.0)


def test_recall_at_k_returns_zero_for_no_relevant_results():
    assert recall_at_k(["doc-1"], {"doc-2"}, k=1) == 0.0


def test_recall_at_k_returns_zero_for_empty_relevance_set():
    assert recall_at_k(["doc-1"], set(), k=1) == 0.0


def test_mrr_at_k_uses_first_relevant_rank():
    retrieved = ["doc-1", "doc-2", "doc-3"]
    relevant = {"doc-2", "doc-3"}

    assert mrr_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)


def test_mrr_at_k_returns_zero_when_no_relevant_result_found():
    assert mrr_at_k(["doc-1", "doc-2"], {"doc-3"}, k=2) == 0.0


def test_mrr_at_k_returns_one_when_first_result_is_relevant():
    assert mrr_at_k(["doc-2", "doc-1"], {"doc-2"}, k=2) == 1.0


@pytest.mark.parametrize("k", [0, -1])
def test_metrics_reject_nonpositive_k(k):
    with pytest.raises(ValueError, match="k must be greater than zero"):
        recall_at_k(["doc-1"], {"doc-1"}, k)

    with pytest.raises(ValueError, match="k must be greater than zero"):
        mrr_at_k(["doc-1"], {"doc-1"}, k)


def test_precision_hit_and_deduplication_metrics():
    raw = ["doc-1", "doc-1", "doc-2", "doc-3"]
    deduped = deduplicate_ids_preserve_order(raw)
    assert deduped == ["doc-1", "doc-2", "doc-3"]

    relevant = {"doc-1", "doc-3"}
    assert precision_at_k(deduped, relevant, k=3) == pytest.approx(2 / 3)
    assert precision_at_k(["doc-1"], relevant, k=5) == pytest.approx(1 / 5)
    assert returned_precision_at_k(["doc-1"], relevant, k=5) == pytest.approx(1.0)
    assert returned_precision_at_k([], relevant, k=5) == 0.0

    assert hit_at_k(["doc-2", "doc-1"], relevant, k=1) == 0.0
    assert hit_at_k(["doc-2", "doc-1"], relevant, k=2) == 1.0


def test_multi_source_coverage_and_unanswerable_rejection_rate():
    assert multi_source_coverage_at_k(["doc-1"], {"doc-1"}, k=1) is None
    assert multi_source_coverage_at_k(["doc-1", "doc-2"], {"doc-1", "doc-2"}, k=2) == 1.0
    assert multi_source_coverage_at_k(["doc-1", "doc-3"], {"doc-1", "doc-2"}, k=2) == 0.0

    assert unanswerable_rejection_rate([]) is None
    assert unanswerable_rejection_rate([0, 2, 0, 1]) == pytest.approx(0.5)