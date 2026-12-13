import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from evaluation.end_to_end.runner import (
    build_e2e_error_analysis,
    compute_citation_metrics,
    render_e2e_markdown,
    score_e2e_outputs,
)
from evaluation.experiments.tracker import (
    apply_random_seed,
    collect_package_versions,
    current_git_state,
    disable_langsmith_tracing,
    fetch_ollama_model_digests,
    hash_dataset_files,
    render_comparison_markdown,
    resolve_hf_cached_revision,
    resolve_model_provenance,
    sha256_file,
    write_experiment_bundle,
)
from evaluation.stats import (
    compare_paired_by_id,
    paired_bootstrap_ci,
    wilson_interval,
)


def test_wilson_interval_bounds():
    low, high = wilson_interval(10, 30)
    assert 0.18 < low < 0.21
    assert 0.50 < high < 0.53
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_paired_bootstrap_ci_improved_and_inconclusive():
    base = [0.0, 0.0, 0.0, 0.2, 0.1, 0.0, 0.2, 0.0]
    imp = [0.8, 0.9, 0.7, 0.9, 0.8, 0.9, 0.8, 0.7]
    res = paired_bootstrap_ci(base, imp, n_resamples=500, seed=7)
    assert res["significant"] is True
    assert res["interpretation"] == "improved"
    assert res["abs_diff"] > 0.5

    same = paired_bootstrap_ci(base, base, n_resamples=200, seed=7)
    assert same["significant"] is False
    assert same["interpretation"] == "inconclusive"


def test_compare_paired_by_id_aligns_on_common_questions():
    base_rows = [
        {"question_id": "q1", "score": 0.0},
        {"question_id": "q2", "score": 0.5},
        {"question_id": "only_base", "score": 1.0},
    ]
    imp_rows = [
        {"question_id": "q1", "score": 1.0},
        {"question_id": "q2", "score": 1.0},
        {"question_id": "only_imp", "score": 0.0},
    ]
    out = compare_paired_by_id(base_rows, imp_rows, ["score"], n_resamples=200)
    assert out["score"]["sample_size"] == 2
    assert out["score"]["abs_diff"] == 0.75


def test_write_experiment_bundle_and_comparison_markdown(tmp_path: Path):
    exp_dir = write_experiment_bundle(
        "exp_test_001",
        config={"model": "llama3.2:3b", "candidate_k": 10},
        metrics={"answer_correctness": 0.75},
        per_question_rows=[{"question_id": "q1", "answer_correctness": 0.75}],
        error_analysis=[{"question_id": "q2", "failure_category": "false_abstention"}],
        dataset_hashes={"qa_test": "abc123"},
        experiments_dir=tmp_path,
        random_seed=42,
    )
    for name in (
        "config.yaml",
        "manifest.json",
        "metrics.json",
        "per_question_results.jsonl",
        "error_analysis.json",
    ):
        assert (exp_dir / name).is_file()

    manifest = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["experiment_id"] == "exp_test_001"
    assert manifest["sample_size"] == 1
    assert manifest["dataset_hashes"] == {"qa_test": "abc123"}

    md = render_comparison_markdown(
        "E2E Comparison",
        {
            "answer_correctness": paired_bootstrap_ci(
                [0.2, 0.3, 0.1, 0.2], [0.8, 0.7, 0.9, 0.8], n_resamples=200
            )
        },
        baseline_id="base",
        improved_id="imp",
    )
    assert "| `answer_correctness` |" in md
    assert "`improved`" in md


def test_compute_citation_metrics_reports_invalid_and_uncited():
    res = compute_citation_metrics(
        answer="Fact one [S1] [S99]. Uncited fact two.",
        sources=[{"id": "S1", "source": "doc_a"}],
        citation_ids=["S1"],
        relevant_doc_ids={"doc_a"},
        abstained=False,
    )
    assert res["citation_precision"] == 1.0
    assert res["citation_recall"] == 1.0
    assert res["invalid_citation_ids"] == ["S99"]
    assert res["uncited_claim_count"] == 1


def test_score_e2e_outputs_ignores_stale_checkpoint(tmp_path: Path):
    cp_path = tmp_path / "cp.json"
    cp_path.write_text(
        json.dumps(
            {
                "__meta__": {"outputs_sha256": "stale_hash"},
                "q1": {"question_id": "q1", "abstained": False, "answer_correctness": 0.99},
            }
        ),
        encoding="utf-8",
    )

    class DummyJudge:
        def get_model_name(self):
            return "dummy"

    payload = {
        "split": "test",
        "rows": [
            {
                "question_id": "q1",
                "question": "Q?",
                "expected_output": "A",
                "ground_truth_context": "ctx",
                "retrieval_context": [],
                "actual_output": "The available sources do not provide enough verified information to answer that question.",
                "citation_ids": [],
                "abstained": True,
                "retrieval_ms": 10.0,
                "generation_ms": 20.0,
                "total_ms": 30.0,
            }
        ],
    }

    report = score_e2e_outputs(payload, checkpoint_path=cp_path, judge=DummyJudge())
    assert report["per_query"][0]["abstained"] is True
    assert report["per_query"][0]["answer_correctness"] == 0.0
    errs = build_e2e_error_analysis(report)
    assert len(errs) == 1
    assert errs[0]["question_id"] == "q1"
    # Verify error_analysis and category counts are serialized on the report itself.
    assert len(report["error_analysis"]) == 1
    assert report["error_category_counts"] == {"retrieval_miss_or_abstention": 1}
    md = render_e2e_markdown(report)
    assert "## Error Category Breakdown" in md
    assert "`retrieval_miss_or_abstention`" in md


def test_hash_dataset_files_and_sha256_file(tmp_path: Path):
    ds = tmp_path / "sample.parquet"
    ds.write_bytes(b"enterprise-rag-dataset")
    missing = tmp_path / "missing.parquet"

    hashes = hash_dataset_files({"sample": ds, "missing": missing})
    assert hashes["sample"]["sha256"] == sha256_file(ds)
    assert hashes["sample"]["error"] is None
    assert hashes["missing"]["sha256"] is None
    assert "file_not_found" in (hashes["missing"]["error"] or "")


def test_current_git_state_records_complete_modified_list():
    fake_status = " M app/rag/answer_generator.py\n?? evaluation/stats.py\n"
    with patch("evaluation.experiments.tracker.current_git_commit", return_value="915ff5b"), patch(
        "evaluation.experiments.tracker.subprocess.check_output", return_value=fake_status
    ):
        state = current_git_state()
    assert state["git_commit"] == "915ff5b"
    assert state["git_dirty"] is True
    assert state["git_modified_files"] == [
        " M app/rag/answer_generator.py",
        "?? evaluation/stats.py",
    ]
    assert state["git_status_error"] is None


def test_fetch_ollama_model_digests_non_fatal_when_unreachable():
    with patch(
        "evaluation.experiments.tracker.url_request.urlopen",
        side_effect=OSError("connection refused"),
    ):
        res = fetch_ollama_model_digests(["llama3.2:3b", "qwen2.5:7b"])
    assert res["llama3.2:3b"]["digest"] is None
    assert "OSError" in (res["llama3.2:3b"]["error"] or "")
    assert res["qwen2.5:7b"]["digest"] is None


def test_resolve_model_provenance_records_all_components():
    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "models": [
                        {"name": "llama3.2:3b", "digest": "sha256:gen123"},
                        {"name": "qwen2.5:7b", "digest": "sha256:judge456"},
                        {"name": "nomic-embed-text:latest", "digest": "sha256:emb789"},
                    ]
                }
            ).encode("utf-8")

    with patch("evaluation.experiments.tracker.url_request.urlopen", return_value=FakeResp()):
        prov = resolve_model_provenance(
            generator_model="llama3.2:3b",
            verifier_model="llama3.2:3b",
            judge_model="qwen2.5:7b",
            embedding_model="nomic-embed-text",
            reranker_model="cross-encoder/ms-marco-MiniLM-L6-v2",
            reranker_revision="abc1234",
        )
    assert prov["generator"]["digest"] == "sha256:gen123"
    assert prov["verifier"]["digest"] == "sha256:gen123"
    assert prov["judge"]["digest"] == "sha256:judge456"
    assert prov["embedding"]["digest"] == "sha256:emb789"
    assert prov["reranker"]["provider"] == "huggingface"
    assert prov["reranker"]["revision"] == "abc1234"
    assert prov["reranker"]["error"] is None


def test_write_experiment_bundle_refuses_overwrite_by_default(tmp_path: Path):
    write_experiment_bundle(
        "exp_immutable",
        config={"k": 10},
        metrics={"m": 0.5},
        per_question_rows=[{"question_id": "q1"}],
        error_analysis=[],
        experiments_dir=tmp_path,
        git_state={
            "git_commit": "915ff5b",
            "git_dirty": True,
            "git_modified_files": [" M a.py"],
            "git_status_error": None,
        },
        model_provenance={"judge": {"provider": "ollama", "model": "qwen2.5:7b", "digest": None, "error": "offline"}},
        package_versions=collect_package_versions(("deepeval",)),
    )
    manifest = json.loads((tmp_path / "exp_immutable" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["git_dirty"] is True
    assert manifest["git_modified_files"] == [" M a.py"]
    assert "judge" in manifest["model_provenance"]
    assert "deepeval" in manifest["package_versions"]

    with pytest.raises(FileExistsError):
        write_experiment_bundle(
            "exp_immutable",
            config={"k": 10},
            metrics={"m": 0.5},
            per_question_rows=[{"question_id": "q1"}],
            error_analysis=[],
            experiments_dir=tmp_path,
        )


def test_disable_langsmith_tracing_sets_env_false(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING", "true")
    disable_langsmith_tracing()
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"
    assert os.environ["LANGCHAIN_TRACING"] == "false"


def test_apply_random_seed_seeds_available_rngs():
    none_status = apply_random_seed(None)
    assert none_status["applied"] is False
    assert none_status["note"] == "no_seed_provided"

    import random

    s1 = apply_random_seed(12345)
    v1 = random.random()
    s2 = apply_random_seed(12345)
    v2 = random.random()
    assert s1["applied"] is True
    assert s1["targets"]["python_random"]["seeded"] is True
    assert s2["applied"] is True
    assert v1 == v2


def test_resolve_hf_cached_revision_reads_refs_main(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    ref_file = (
        tmp_path
        / "hub"
        / "models--cross-encoder--ms-marco-MiniLM-L6-v2"
        / "refs"
        / "main"
    )
    ref_file.parent.mkdir(parents=True)
    ref_file.write_text("233902d25c440f23af6f7d6e94d2946bac0bee0a\n", encoding="utf-8")

    rev = resolve_hf_cached_revision("cross-encoder/ms-marco-MiniLM-L6-v2")
    assert rev == "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def test_score_e2e_outputs_handles_missing_verification_trace(tmp_path: Path):
    class DummyJudge:
        def get_model_name(self):
            return "dummy"

    payload = {
        "split": "train",
        "rows": [
            {
                "question_id": "q_legacy",
                "question": "Legacy question?",
                "expected_output": "Expected",
                "ground_truth_context": "ctx",
                "retrieval_context": [],
                "actual_output": "The available sources do not provide enough verified information to answer that question.",
                "citation_ids": [],
                "abstained": True,
                "retrieval_ms": 5.0,
                "generation_ms": 10.0,
                "total_ms": 15.0,
                # Intentionally omit verification_trace to confirm backward compatibility.
            }
        ],
    }

    report = score_e2e_outputs(payload, judge=DummyJudge())
    assert report["sample_size"] == 1
    assert report["per_query"][0]["abstained"] is True
    assert report["per_query"][0].get("verification_trace") is None
