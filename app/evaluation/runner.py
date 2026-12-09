from collections.abc import Callable
from dataclasses import dataclass
import math
import time
from typing import Any

from langchain_core.documents import Document

from app.core.langsmith import DEFAULT_EVAL_PROJECT, langsmith_run_context, traceable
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


METRIC_DENOMINATORS = {
    "precision_at_k": "Fixed cutoff k per query, averaged over N_answerable (|relevant_ids| > 0).",
    "returned_precision_at_k": "min(k, len(unique_retrieved_docs)) per non-empty query (0.0 if empty), averaged over N_answerable.",
    "recall_at_k": "|relevant_ids| per query, averaged over N_answerable.",
    "mrr_at_k": "N_answerable (reciprocal rank of first relevant doc in top-k unique docs; 0.0 if none).",
    "hit_at_k": "N_answerable (1.0 if >= 1 relevant doc in top-k unique docs; 0.0 otherwise).",
    "multi_source_coverage_at_k": "N_multi_source (queries with |relevant_ids| >= 2 where ALL relevant docs appear in top-k).",
    "unanswerable_rejection_rate": "N_unanswerable (queries with |relevant_ids| == 0 returning 0 chunks after filtering).",
}


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(
        len(sorted_values) - 1,
        max(0, math.ceil(pct * len(sorted_values)) - 1),
    )
    return sorted_values[index]


def _aggregate_records(
    records: list[dict[str, Any]],
    ks: tuple[int, ...],
) -> dict[str, Any]:
    answerable = [r for r in records if r["relevant_ids"]]
    multi_source = [r for r in answerable if len(r["relevant_ids"]) >= 2]
    unanswerable = [r for r in records if not r["relevant_ids"]]

    precision_at: dict[str, float | None] = {}
    returned_precision_at: dict[str, float | None] = {}
    recall_at: dict[str, float | None] = {}
    mrr_at: dict[str, float | None] = {}
    hit_at: dict[str, float | None] = {}
    multi_cov_at: dict[str, float | None] = {}

    for k in ks:
        key = str(k)
        if answerable:
            n = len(answerable)
            precision_at[key] = sum(r["metrics"][key]["precision"] for r in answerable) / n
            returned_precision_at[key] = (
                sum(r["metrics"][key]["returned_precision"] for r in answerable) / n
            )
            recall_at[key] = sum(r["metrics"][key]["recall"] for r in answerable) / n
            mrr_at[key] = sum(r["metrics"][key]["mrr"] for r in answerable) / n
            hit_at[key] = sum(r["metrics"][key]["hit"] for r in answerable) / n
        else:
            precision_at[key] = None
            returned_precision_at[key] = None
            recall_at[key] = None
            mrr_at[key] = None
            hit_at[key] = None

        if multi_source:
            multi_cov_at[key] = sum(
                r["metrics"][key]["multi_source_coverage"]
                for r in multi_source
            ) / len(multi_source)
        else:
            multi_cov_at[key] = None

    latencies = sorted(r["latency_ms"] for r in records)
    total_latency = sum(latencies)

    return {
        "counts": {
            "total_queries": len(records),
            "answerable_queries": len(answerable),
            "multi_source_queries": len(multi_source),
            "unanswerable_queries": len(unanswerable),
        },
        "precision_at": precision_at,
        "returned_precision_at": returned_precision_at,
        "recall_at": recall_at,
        "mrr_at": mrr_at,
        "hit_at": hit_at,
        "multi_source_coverage_at": multi_cov_at,
        "unanswerable_rejection_rate": unanswerable_rejection_rate(
            [r["returned_chunk_count"] for r in unanswerable]
        ),
        "mean_returned_chunks": (
            sum(r["returned_chunk_count"] for r in records) / len(records)
            if records
            else 0.0
        ),
        "latency_ms": {
            "mean": total_latency / len(records) if records else 0.0,
            "p95": _percentile(latencies, 0.95),
            "total": total_latency,
        },
    }


@traceable(name="app.evaluation.retrieval_suite", run_type="chain")
def evaluate_retrieval_suite(
    cases: list[Any],
    retrieve: Callable[[str], list[Document]],
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """
    Evaluate a document/chunk retriever across K cutoffs, categories, and latency.

    Unique document IDs are derived from chunk metadata['source'] in
    first-appearance rank order so multi-chunk hits from the same document
    do not inflate top-K document recall or precision.
    """
    if not cases:
        raise ValueError("Evaluation cases must not be empty.")
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("All k values must be greater than zero.")

    records: list[dict[str, Any]] = []

    with langsmith_run_context(
        project_name=DEFAULT_EVAL_PROJECT,
        tags=["eval", "app-evaluation"],
        metadata={"ks": list(ks), "case_count": len(cases)},
    ):
        for case in cases:
            relevant = set(case.relevant_ids)
            start = time.perf_counter()
            docs = retrieve(case.query)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            raw_sources = [str((doc.metadata or {}).get("source", "")) for doc in docs]
            unique_doc_ids = deduplicate_ids_preserve_order(raw_sources)
            scores = [
                (doc.metadata or {}).get("rerank_score")
                for doc in docs
                if (doc.metadata or {}).get("rerank_score") is not None
            ]

            per_k: dict[str, dict[str, float | None]] = {}
            for k in ks:
                per_k[str(k)] = {
                    "precision": precision_at_k(unique_doc_ids, relevant, k),
                    "returned_precision": returned_precision_at_k(
                        unique_doc_ids, relevant, k
                    ),
                    "recall": recall_at_k(unique_doc_ids, relevant, k),
                    "mrr": mrr_at_k(unique_doc_ids, relevant, k),
                    "hit": hit_at_k(unique_doc_ids, relevant, k),
                    "multi_source_coverage": multi_source_coverage_at_k(
                        unique_doc_ids, relevant, k
                    ),
                }

            records.append(
                {
                    "case_id": getattr(case, "case_id", case.query),
                    "query": case.query,
                    "category": getattr(case, "category", "unknown"),
                    "relevant_ids": sorted(relevant),
                    "retrieved_doc_ids": unique_doc_ids,
                    "returned_chunk_count": len(docs),
                    "rerank_scores": scores,
                    "latency_ms": elapsed_ms,
                    "metrics": per_k,
                }
            )

    categories: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        categories.setdefault(record["category"], []).append(record)

    return {
        "denominators": dict(METRIC_DENOMINATORS),
        "aggregate": _aggregate_records(records, ks),
        "by_category": {
            category: _aggregate_records(cat_records, ks)
            for category, cat_records in sorted(categories.items())
        },
        "per_query": records,
    }


@dataclass(frozen=True)
class EvaluationCase:
    """A query and the IDs of documents known to be relevant."""

    query: str
    relevant_ids: frozenset[str]


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregate retrieval metrics for an evaluation dataset."""

    total_queries: int
    recall_at_k: float
    mrr_at_k: float
    k: int


def evaluate_retriever(
    cases: list[EvaluationCase],
    retrieve: Callable[[str], list[str]],
    k: int = 5,
) -> EvaluationResult:
    """Evaluate a retrieval function against known relevant document IDs."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not cases:
        raise ValueError("Evaluation cases must not be empty.")

    recall_scores: list[float] = []
    reciprocal_rank_scores: list[float] = []

    for case in cases:
        retrieved_ids = retrieve(case.query)

        recall_scores.append(
            recall_at_k(
                retrieved_ids,
                set(case.relevant_ids),
                k,
            )
        )
        reciprocal_rank_scores.append(
            mrr_at_k(
                retrieved_ids,
                set(case.relevant_ids),
                k,
            )
        )

    return EvaluationResult(
        total_queries=len(cases),
        recall_at_k=sum(recall_scores) / len(recall_scores),
        mrr_at_k=sum(reciprocal_rank_scores) / len(reciprocal_rank_scores),
        k=k,
    )