import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
from typing import Any

from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.test_case import LLMTestCase
from langchain_core.documents import Document

from app.rag.bm25_retriever import BM25DocumentRetriever
from app.rag.config import RetrievalConfig
from app.rag.context_filter import ContextFilter
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.multi_query_generator import MultiQueryGenerator
from app.rag.reranker import CrossEncoderReranker
from app.rag.retrieval_pipeline import RetrievalPipeline
from app.rag.rrf import ReciprocalRankFusion
from evaluation.datasets.ibm_loader import DEFAULT_IBM_DATASET_DIR, load_ibm_split
from evaluation.judges.ollama_judge import LocalOllamaJudge
from evaluation.retriever.indexer import (
    DEFAULT_BENCHMARK_CHROMA_DIR,
    DEFAULT_BENCHMARK_COLLECTION,
    build_or_load_benchmark_index,
)


DEFAULT_REPORTS_DIR = Path("evaluation/reports")
DEFAULT_STAGES: tuple[str, ...] = (
    "dense_only",
    "bm25_only",
    "hybrid_rrf",
    "hybrid_rrf_rerank_filter",
)


def collect_retriever_contexts(
    split: str = "train",
    stages: tuple[str, ...] = DEFAULT_STAGES,
    limit: int | None = None,
    dataset_dir: str | Path = DEFAULT_IBM_DATASET_DIR,
    persist_directory: str | Path = DEFAULT_BENCHMARK_CHROMA_DIR,
    collection_name: str = DEFAULT_BENCHMARK_COLLECTION,
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Step 1: Run retrieval stages and cache retrieved chunk texts to disk.

    Caching allows freeing the CrossEncoder before loading a local Ollama judge,
    avoiding VRAM contention on 6 GB GPUs.
    """
    dataset = load_ibm_split(split=split, dataset_dir=dataset_dir, text_column="document")
    cases = list(dataset.cases[:limit] if limit else dataset.cases)
    config = RetrievalConfig(
        persist_directory=str(persist_directory),
        collection_name=collection_name,
    )

    indexed = build_or_load_benchmark_index(
        dataset_dir=dataset_dir,
        persist_directory=persist_directory,
        collection_name=collection_name,
        config=config,
        text_column="document",
    )
    vector_store = indexed["vector_store"]
    chunks = indexed["chunks"]
    bm25_retriever = BM25DocumentRetriever(chunks)
    hybrid_retriever = HybridRetriever(
        documents=chunks,
        vector_store=vector_store,
        dense_k=config.dense_k,
        sparse_k=config.sparse_k,
        fusion_k=config.fusion_k,
        sparse_retriever=bm25_retriever,
    )
    reranker = CrossEncoderReranker(
        model_name=config.reranker_model,
        batch_size=config.rerank_batch_size,
        max_length=config.rerank_max_length,
    )
    pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        context_filter=ContextFilter(
            max_chunks=config.max_chunks,
            max_characters=config.max_characters,
            min_score=config.min_score,
        ),
        candidate_k=config.candidate_k,
        rerank_k=config.rerank_k,
        query_generator=MultiQueryGenerator(max_alternatives=0),
        query_fusion=ReciprocalRankFusion(k=config.fusion_k),
        dedup_before_rerank=config.dedup_before_rerank,
    )

    stage_fns = {
        "dense_only": lambda q: vector_store.search(q, k=5),
        "bm25_only": lambda q: bm25_retriever.search(q, k=5),
        "hybrid_rrf": lambda q: hybrid_retriever.search(q, top_k=5),
        "hybrid_rrf_rerank_filter": pipeline.search,
    }
    for stage in stages:
        if stage not in stage_fns:
            raise ValueError(f"Unknown stage: {stage!r}")

    collected: dict[str, list[dict[str, Any]]] = {}
    for stage in stages:
        fn = stage_fns[stage]
        rows: list[dict[str, Any]] = []
        for case in cases:
            docs: list[Document] = fn(case.question)
            rows.append(
                {
                    "question_id": case.question_id,
                    "question": case.question,
                    "expected_output": case.correct_answer,
                    "ground_truth_context": case.ground_truth_context,
                    "relevant_doc_ids": sorted(case.relevant_doc_ids),
                    "retrieved_doc_ids": [
                        str((d.metadata or {}).get("doc_id") or (d.metadata or {}).get("source") or "")
                        for d in docs
                    ],
                    "retrieval_context": [d.page_content for d in docs],
                }
            )
        collected[stage] = rows

    # Free CrossEncoder / PyTorch VRAM before Ollama judge runs.
    del reranker, pipeline
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "sample_size": len(cases),
        "stages": collected,
    }
    if cache_path is not None:
        out = Path(cache_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload


def score_contextual_metrics(
    contexts_payload: dict[str, Any],
    judge_model: str = "qwen2.5:7b",
    threshold: float = 0.5,
    checkpoint_path: str | Path | None = None,
    judge: Any | None = None,
) -> dict[str, Any]:
    """
    Step 2: Score DeepEval ContextualPrecision & ContextualRecall sequentially.

    Supports resumable per-query checkpointing so interrupted runs continue cleanly.
    """
    resolved_judge = judge or LocalOllamaJudge(model=judge_model, temperature=0.0)

    checkpoint: dict[str, dict[str, dict[str, Any]]] = {}
    cp_file = Path(checkpoint_path) if checkpoint_path else None
    if cp_file and cp_file.is_file():
        checkpoint = json.loads(cp_file.read_text(encoding="utf-8"))

    stage_summaries: dict[str, Any] = {}
    for stage_name, rows in contexts_payload["stages"].items():
        stage_cp = checkpoint.setdefault(stage_name, {})
        scored_rows: list[dict[str, Any]] = []

        for idx, row in enumerate(rows, start=1):
            qid = row["question_id"]
            if qid in stage_cp:
                scored_rows.append(stage_cp[qid])
                continue

            retrieval_ctx = row["retrieval_context"]
            started = time.perf_counter()
            if not retrieval_ctx:
                record = {
                    "question_id": qid,
                    "contextual_precision": 0.0,
                    "contextual_recall": 0.0,
                    "precision_reason": "No chunks retrieved.",
                    "recall_reason": "No chunks retrieved.",
                    "error": None,
                    "judge_ms": 0.0,
                }
            else:
                test_case = LLMTestCase(
                    input=row["question"],
                    expected_output=row["expected_output"],
                    retrieval_context=retrieval_ctx,
                    context=[row["ground_truth_context"]],
                )
                cp_metric = ContextualPrecisionMetric(
                    threshold=threshold,
                    model=resolved_judge,
                    include_reason=True,
                    async_mode=False,
                )
                cr_metric = ContextualRecallMetric(
                    threshold=threshold,
                    model=resolved_judge,
                    include_reason=True,
                    async_mode=False,
                )
                cp_score = None
                cr_score = None
                cp_reason = None
                cr_reason = None
                errors: list[str] = []
                try:
                    cp_metric.measure(test_case, _show_indicator=False)
                    cp_score = float(cp_metric.score)
                    cp_reason = cp_metric.reason
                except Exception as exc:
                    errors.append(f"precision: {exc}")

                try:
                    cr_metric.measure(test_case, _show_indicator=False)
                    cr_score = float(cr_metric.score)
                    cr_reason = cr_metric.reason
                except Exception as exc:
                    errors.append(f"recall: {exc}")

                record = {
                    "question_id": qid,
                    "contextual_precision": cp_score,
                    "contextual_recall": cr_score,
                    "precision_reason": cp_reason,
                    "recall_reason": cr_reason,
                    "error": "; ".join(errors) if errors else None,
                    "judge_ms": (time.perf_counter() - started) * 1000.0,
                }

            stage_cp[qid] = record
            scored_rows.append(record)
            print(
                f"[contextual_eval] {stage_name} {idx}/{len(rows)} "
                f"{qid}: P={record['contextual_precision']} R={record['contextual_recall']}",
                flush=True,
            )
            if cp_file:
                cp_file.parent.mkdir(parents=True, exist_ok=True)
                cp_file.write_text(
                    json.dumps(checkpoint, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

        valid_p = [r["contextual_precision"] for r in scored_rows if r["contextual_precision"] is not None]
        valid_r = [r["contextual_recall"] for r in scored_rows if r["contextual_recall"] is not None]
        err_count = sum(1 for r in scored_rows if r["error"] is not None)
        stage_summaries[stage_name] = {
            "sample_size": len(scored_rows),
            "valid_precision_count": len(valid_p),
            "valid_recall_count": len(valid_r),
            "error_count": err_count,
            "mean_contextual_precision": sum(valid_p) / len(valid_p) if valid_p else None,
            "mean_contextual_recall": sum(valid_r) / len(valid_r) if valid_r else None,
            "per_query": scored_rows,
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": contexts_payload["split"],
        "sample_size": contexts_payload["sample_size"],
        "judge_model": resolved_judge.get_model_name(),
        "threshold": threshold,
        "stages": stage_summaries,
    }


def render_contextual_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# IBM watsonxDocsQA Retriever Contextual Metrics (split={report['split']})",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Sample size:** `n={report['sample_size']}`",
        f"- **Judge model:** `{report['judge_model']}` (`threshold={report['threshold']}`)",
        "",
        "| Stage | Contextual Precision | Contextual Recall | Valid (P / R) | Judge Errors |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage_name, stage in report["stages"].items():
        cp = stage["mean_contextual_precision"]
        cr = stage["mean_contextual_recall"]
        cp_s = f"{cp:.3f}" if cp is not None else "n/a"
        cr_s = f"{cr:.3f}" if cr is not None else "n/a"
        lines.append(
            f"| `{stage_name}` | {cp_s} | {cr_s} "
            f"| {stage['valid_precision_count']} / {stage['valid_recall_count']} "
            f"| {stage['error_count']} |"
        )

    threshold = report["threshold"]
    failed_rows = []
    for stage_name, stage in report["stages"].items():
        for row in stage.get("per_query", []):
            p = row.get("contextual_precision")
            r = row.get("contextual_recall")
            err = row.get("error")
            if err or (p is not None and p < threshold) or (r is not None and r < threshold):
                failed_rows.append((stage_name, row))

    lines.extend(
        [
            "",
            f"## Failed / Below-Threshold Cases (`score < {threshold}` or error: {len(failed_rows)})",
            "",
            "| Stage | Question ID | P | R | DeepEval Reason / Error |",
            "|---|---|---:|---:|---|",
        ]
    )
    if not failed_rows:
        lines.append("| (none) | — | — | — | All cases passed threshold |")
    else:
        for stage_name, row in failed_rows:
            p = row.get("contextual_precision")
            r = row.get("contextual_recall")
            p_s = f"{p:.2f}" if p is not None else "err"
            r_s = f"{r:.2f}" if r is not None else "err"
            reason_parts = []
            if p is not None and p < threshold and row.get("precision_reason"):
                reason_parts.append(f"P: {row['precision_reason']}")
            if r is not None and r < threshold and row.get("recall_reason"):
                reason_parts.append(f"R: {row['recall_reason']}")
            if row.get("error"):
                reason_parts.append(f"ERR: {row['error']}")
            reason_text = " | ".join(reason_parts).replace("\n", " ").replace("|", "\\|")
            lines.append(f"| `{stage_name}` | `{row['question_id']}` | {p_s} | {r_s} | {reason_text} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate DeepEval ContextualPrecision & ContextualRecall at retriever stage."
    )
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=list(DEFAULT_STAGES),
        choices=("dense_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_rerank_filter"),
    )
    parser.add_argument("--judge-model", default="qwen2.5:7b")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max cases to evaluate (defaults to 15 for train and 15 for test; 0 = full split).",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_REPORTS_DIR))
    args = parser.parse_args()

    effective_limit: int | None
    if args.limit is None:
        effective_limit = 15
    elif args.limit <= 0:
        effective_limit = None
    else:
        effective_limit = args.limit

    out_dir = Path(args.output_dir)
    cache_path = out_dir / f"ibm_retriever_contexts_{args.split}.json"
    cp_path = out_dir / f"ibm_retriever_contextual_{args.split}_checkpoint.json"

    contexts = collect_retriever_contexts(
        split=args.split,
        stages=tuple(args.stages),
        limit=effective_limit,
        cache_path=cache_path,
    )
    report = score_contextual_metrics(
        contexts,
        judge_model=args.judge_model,
        checkpoint_path=cp_path,
    )
    json_path = out_dir / f"ibm_retriever_contextual_{args.split}.json"
    md_path = out_dir / f"ibm_retriever_contextual_{args.split}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_contextual_markdown(report), encoding="utf-8")
    print(render_contextual_markdown(report))
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
