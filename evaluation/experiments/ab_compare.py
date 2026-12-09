import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from app.core.langsmith import DEFAULT_EVAL_PROJECT, configure_langsmith, traceable
from app.rag.config import RetrievalConfig
from evaluation.retriever.runner import (
    DEFAULT_IBM_REPORTS_DIR,
    run_ibm_retriever_baseline,
)


@traceable(name="evaluation.experiments.candidate_k_ab", run_type="chain")
def run_candidate_k_ab_experiment(
    split: str = "train",
    output_dir: str | Path = DEFAULT_IBM_REPORTS_DIR,
) -> dict:
    """Compare Baseline (k=10) vs Candidate (k=20) on IBM watsonxDocsQA."""
    configure_langsmith(default_project=DEFAULT_EVAL_PROJECT, load_env=True)
    baseline_cfg = RetrievalConfig(
        persist_directory="evaluation/chroma_db_benchmark",
        collection_name="ibm_watsonx_docsqa_v1",
        dense_k=10,
        sparse_k=10,
        candidate_k=10,
    )
    candidate_cfg = RetrievalConfig(
        persist_directory="evaluation/chroma_db_benchmark",
        collection_name="ibm_watsonx_docsqa_v1",
        dense_k=20,
        sparse_k=20,
        candidate_k=20,
    )

    base = run_ibm_retriever_baseline(split=split, config=baseline_cfg, mode="live")
    cand = run_ibm_retriever_baseline(split=split, config=candidate_cfg, mode="live")

    b_prod = base["stages"]["hybrid_rrf_rerank_filter"]
    c_prod = cand["stages"]["hybrid_rrf_rerank_filter"]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "sample_size": base["dataset"]["sample_size"],
        "hypothesis": (
            "Increasing pre-rerank pool (dense_k=20, sparse_k=20, candidate_k=20) "
            "prevents RRF truncation of relevant docs before CrossEncoder reranking."
        ),
        "baseline": b_prod,
        "candidate": c_prod,
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"exp_candidate_k_{split}.json"
    md_path = out / f"exp_candidate_k_{split}.md"

    bm5 = b_prod["metrics_at"]["5"]
    cm5 = c_prod["metrics_at"]["5"]
    bm1 = b_prod["metrics_at"]["1"]
    cm1 = c_prod["metrics_at"]["1"]
    md = "\n".join(
        [
            f"# Experiment 1: Pre-Rerank Candidate Pool (`k=10` vs `k=20`, split={split}, n={report['sample_size']})",
            "",
            f"- **Hypothesis:** {report['hypothesis']}",
            "",
            "| Config | P@1 | R@5 | Hit@5 | MRR@5 | NDCG@5 | Mean ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
            (
                f"| Baseline (`k=10`) | {bm1['precision']:.3f} | {bm5['recall']:.3f} "
                f"| {bm5['hit_rate']:.3f} | {bm5['mrr']:.3f} | {bm5['ndcg']:.3f} "
                f"| {b_prod['latency_ms']['mean']:.2f} |"
            ),
            (
                f"| Improved (`k=20`) | {cm1['precision']:.3f} | {cm5['recall']:.3f} "
                f"| {cm5['hit_rate']:.3f} | {cm5['mrr']:.3f} | {cm5['ndcg']:.3f} "
                f"| {c_prod['latency_ms']['mean']:.2f} |"
            ),
            "",
        ]
    )
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved: {md_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 candidate_k A/B experiment.")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--output-dir", default=str(DEFAULT_IBM_REPORTS_DIR))
    args = parser.parse_args()
    run_candidate_k_ab_experiment(split=args.split, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
