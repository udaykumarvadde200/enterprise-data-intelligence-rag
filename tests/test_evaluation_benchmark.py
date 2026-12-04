import json
import subprocess
import sys

from langchain_core.documents import Document

from app.evaluation.retrieval_benchmark import (
    DeterministicHashEmbeddings,
    run_holdout_comparison,
    run_retrieval_benchmark,
    write_benchmark_reports,
    write_holdout_reports,
)


def test_controlled_benchmark_runs_and_reports_metrics():
    result = subprocess.run(
        [sys.executable, "-m", "app.evaluation.benchmark"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Controlled Retrieval Benchmark" in result.stdout
    assert "Recall@5" in result.stdout
    assert "MRR@5" in result.stdout
    assert "0.900" in result.stdout
    assert "1.000" in result.stdout
    assert "Per-query results" in result.stdout


def test_deterministic_retrieval_benchmark_suite_and_reports(tmp_path):
    class FakeScoreReranker:
        model_name = "fake-reranker"

        def rerank(self, query, documents, top_k=5):
            query_terms = set(query.casefold().split())
            scored = []
            for doc in documents:
                overlap = len(query_terms & set(doc.page_content.casefold().split()))
                score = float(overlap) - (3.0 if overlap == 0 else 0.0)
                scored.append(
                    (
                        Document(
                            page_content=doc.page_content,
                            metadata={**doc.metadata, "rerank_score": score},
                        ),
                        score,
                    )
                )
            scored.sort(key=lambda item: item[1], reverse=True)
            return [item[0] for item in scored[:top_k]]

    report = run_retrieval_benchmark(
        mode="deterministic",
        embeddings=DeterministicHashEmbeddings(),
        reranker=FakeScoreReranker(),
    )

    assert report["execution_mode"] == "deterministic"
    assert report["dataset"]["version"] == "2.0.0"
    assert report["dataset"]["document_count"] == 22
    assert report["dataset"]["validation_query_count"] == 18
    assert report["dataset"]["test_query_count"] == 22

    expected_stages = {
        "dense_only",
        "bm25_only",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
        "hybrid_rrf_rerank_filter",
        "full_pipeline_multiquery",
    }
    assert set(report["validation"]["stages"]) == expected_stages
    assert set(report["test"]["stages"]) == expected_stages
    assert set(report["validation"]["ablations"]["dedup_order_ablation"]) == {
        "rerank_before_dedup",
        "dedup_before_rerank",
    }
    assert len(report["validation"]["ablations"]["min_score_threshold_sweep"]) == 8
    assert len(report["validation"]["ablations"]["parameter_grid"]) == 54
    assert len(report["validation"]["ablations"]["scaled_feeder_parameter_grid"]) == 54
    assert report["validation"]["multi_query_stats"]["total_calls"] == 18
    assert report["test"]["multi_query_stats"]["total_calls"] == 22

    # Ensure production RetrievalConfig defaults are never silently mutated.
    assert report["retrieval_config"]["candidate_k"] == 10
    assert report["retrieval_config"]["rerank_k"] == 5
    assert report["retrieval_config"]["min_score"] == -8.0
    assert report["retrieval_config"]["dedup_before_rerank"] is False

    json_path, md_path = write_benchmark_reports(report, output_dir=tmp_path)
    assert json_path.is_file()
    assert md_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["dataset"]["corpus_hash"] == report["dataset"]["corpus_hash"]
    assert "Retrieval Quality Benchmark Report (deterministic)" in md_path.read_text(
        encoding="utf-8"
    )


def test_holdout_comparison_reports_diffs_and_rejects_overlap(tmp_path):
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(
        json.dumps(
            {
                "dataset_version": "2.0.0",
                "documents": [
                    {
                        "doc_id": "d1",
                        "title": "Security",
                        "domain": "security",
                        "content": "FIDO2 hardware token lockout triggers ERR-AUTH-719 after failed logins.",
                    },
                    {
                        "doc_id": "d2",
                        "title": "Payroll",
                        "domain": "finance",
                        "content": "Annual leave accrues 22 days per calendar year with rollover caps.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    val_path = tmp_path / "val.json"
    val_path.write_text(
        json.dumps(
            {
                "dataset_version": "2.0.0",
                "split": "validation",
                "cases": [
                    {
                        "id": "v1",
                        "query": "What triggers ERR-AUTH-719?",
                        "relevant_ids": ["d1"],
                        "category": "exact_keyword",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    test_path = tmp_path / "test.json"
    test_path.write_text(
        json.dumps(
            {
                "dataset_version": "2.0.0",
                "split": "test",
                "cases": [
                    {
                        "id": "t1",
                        "query": "How much annual leave accrues?",
                        "relevant_ids": ["d2"],
                        "category": "semantic",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    hold_path = tmp_path / "hold.json"
    hold_path.write_text(
        json.dumps(
            {
                "dataset_version": "2.0.0",
                "split": "holdout",
                "cases": [
                    {
                        "id": "h1",
                        "query": "Explain token lockout code and hardware FIDO2 rule.",
                        "relevant_ids": ["d1"],
                        "category": "exact_keyword",
                    },
                    {
                        "id": "h2",
                        "query": "What is the cafeteria pizza price?",
                        "relevant_ids": [],
                        "category": "unanswerable",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    class ThresholdReranker:
        model_name = "threshold-fake"

        def rerank(self, query, documents, top_k=5):
            out = []
            for idx, doc in enumerate(documents[:top_k]):
                if "cafeteria" in query.casefold():
                    score = -9.5
                else:
                    score = -7.0 if doc.metadata.get("source") == "d1" else -9.0
                meta = {**doc.metadata, "rerank_score": score - idx * 0.01}
                out.append(Document(page_content=doc.page_content, metadata=meta))
            out.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)
            return out

    report = run_holdout_comparison(
        corpus_path=corpus_path,
        holdout_path=hold_path,
        validation_path=val_path,
        test_path=test_path,
        mode="deterministic",
        embeddings=DeterministicHashEmbeddings(),
        reranker=ThresholdReranker(),
    )

    assert report["configurations"]["baseline"]["min_score"] == -10.0
    assert report["configurations"]["candidate"]["min_score"] == -8.0
    assert report["independence_verification"]["validation_case_id_overlap"] == 0
    assert report["results"]["baseline"]["aggregate"]["unanswerable_rejection_rate"] == 0.0
    assert report["results"]["candidate"]["aggregate"]["unanswerable_rejection_rate"] == 1.0
    statuses = {row["case_id"]: row["status"] for row in report["per_query_comparison"]}
    assert statuses["h1"] == "improved"
    assert statuses["h2"] == "improved"

    json_p, md_p = write_holdout_reports(report, output_dir=tmp_path / "reports")
    assert json_p.is_file() and md_p.is_file()

    # Overlap with validation must raise ValueError.
    overlap_hold = tmp_path / "overlap_hold.json"
    overlap_hold.write_text(
        json.dumps(
            {
                "dataset_version": "2.0.0",
                "split": "holdout",
                "cases": [
                    {
                        "id": "h_dup",
                        "query": "What triggers ERR-AUTH-719?",
                        "relevant_ids": ["d1"],
                        "category": "exact_keyword",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    import pytest

    with pytest.raises(ValueError, match="disjoint"):
        run_holdout_comparison(
            corpus_path=corpus_path,
            holdout_path=overlap_hold,
            validation_path=val_path,
            test_path=test_path,
            mode="deterministic",
            embeddings=DeterministicHashEmbeddings(),
            reranker=ThresholdReranker(),
        )
