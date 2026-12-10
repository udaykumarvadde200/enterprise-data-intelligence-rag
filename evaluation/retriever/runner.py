import argparse
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.langsmith import DEFAULT_EVAL_PROJECT, configure_langsmith, traceable
from app.evaluation.retrieval_benchmark import (
    DeterministicHashEmbeddings,
    _ollama_runtime_metadata,
    _package_versions,
)
from app.rag.bm25_retriever import BM25DocumentRetriever
from app.rag.config import RetrievalConfig
from app.rag.context_filter import ContextFilter
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.multi_query_generator import MultiQueryGenerator
from app.rag.reranker import CrossEncoderReranker
from app.rag.retrieval_pipeline import DocumentReranker, RetrievalPipeline
from app.rag.rrf import ReciprocalRankFusion
from evaluation.datasets.ibm_loader import (
    DEFAULT_IBM_DATASET_DIR,
    IBMQuestionAnswer,
    load_ibm_split,
)
from evaluation.retriever.indexer import (
    DEFAULT_BENCHMARK_CHROMA_DIR,
    DEFAULT_BENCHMARK_COLLECTION,
    build_or_load_benchmark_index,
)
from evaluation.retriever.metrics import (
    deduplicate_ids_preserve_order,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    returned_precision_at_k,
)


DEFAULT_IBM_REPORTS_DIR = Path("evaluation/reports")
DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10)


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(
        len(sorted_values) - 1,
        max(0, math.ceil(pct * len(sorted_values)) - 1),
    )
    return sorted_values[index]


def _extract_doc_ids(documents: list[Document]) -> list[str]:
    """Map retrieved chunks back to unique canonical doc_ids in rank order."""
    raw_ids = [
        str((doc.metadata or {}).get("doc_id") or (doc.metadata or {}).get("source") or "")
        for doc in documents
    ]
    return deduplicate_ids_preserve_order(raw_ids)


@traceable(name="evaluation.retriever.stage", run_type="chain")
def evaluate_ibm_stage(
    cases: tuple[IBMQuestionAnswer, ...] | list[IBMQuestionAnswer],
    retrieve: Callable[[str], list[Document]],
    ks: tuple[int, ...] = DEFAULT_KS,
) -> dict[str, Any]:
    """Evaluate one retrieval stage with chunk-to-doc_id mapping."""
    if not cases:
        raise ValueError("Evaluation cases must not be empty.")
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("All k values must be positive.")

    records: list[dict[str, Any]] = []
    for case in cases:
        relevant = set(case.relevant_doc_ids)
        started = time.perf_counter()
        chunks = retrieve(case.question)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        retrieved_doc_ids = _extract_doc_ids(chunks)
        rerank_scores = [
            (doc.metadata or {}).get("rerank_score")
            for doc in chunks
            if (doc.metadata or {}).get("rerank_score") is not None
        ]

        per_k: dict[str, dict[str, float]] = {}
        for k in ks:
            per_k[str(k)] = {
                "precision": precision_at_k(retrieved_doc_ids, relevant, k),
                "returned_precision": returned_precision_at_k(
                    retrieved_doc_ids, relevant, k
                ),
                "recall": recall_at_k(retrieved_doc_ids, relevant, k),
                "hit": hit_at_k(retrieved_doc_ids, relevant, k),
                "mrr": mrr_at_k(retrieved_doc_ids, relevant, k),
                "ndcg": ndcg_at_k(retrieved_doc_ids, relevant, k),
            }

        records.append(
            {
                "question_id": case.question_id,
                "question": case.question,
                "relevant_doc_ids": sorted(relevant),
                "retrieved_doc_ids": retrieved_doc_ids,
                "returned_chunk_count": len(chunks),
                "zero_result": len(chunks) == 0,
                "rerank_scores": rerank_scores,
                "latency_ms": elapsed_ms,
                "metrics": per_k,
            }
        )

    n = len(records)
    metrics_agg: dict[str, dict[str, float]] = {}
    for k in ks:
        k_str = str(k)
        metrics_agg[k_str] = {
            "precision": sum(r["metrics"][k_str]["precision"] for r in records) / n,
            "returned_precision": (
                sum(r["metrics"][k_str]["returned_precision"] for r in records) / n
            ),
            "recall": sum(r["metrics"][k_str]["recall"] for r in records) / n,
            "hit_rate": sum(r["metrics"][k_str]["hit"] for r in records) / n,
            "mrr": sum(r["metrics"][k_str]["mrr"] for r in records) / n,
            "ndcg": sum(r["metrics"][k_str]["ndcg"] for r in records) / n,
        }

    latencies = sorted(r["latency_ms"] for r in records)
    total_latency = sum(latencies)
    zero_count = sum(1 for r in records if r["zero_result"])

    return {
        "sample_size": n,
        "metrics_at": metrics_agg,
        "zero_result_count": zero_count,
        "zero_result_rate": zero_count / n,
        "mean_returned_chunks": sum(r["returned_chunk_count"] for r in records) / n,
        "latency_ms": {
            "mean": total_latency / n,
            "p95": _percentile(latencies, 0.95),
            "total": total_latency,
        },
        "per_query": records,
    }


def run_ibm_retriever_baseline(
    split: str = "train",
    dataset_dir: str | Path = DEFAULT_IBM_DATASET_DIR,
    persist_directory: str | Path = DEFAULT_BENCHMARK_CHROMA_DIR,
    collection_name: str = DEFAULT_BENCHMARK_COLLECTION,
    config: RetrievalConfig | None = None,
    mode: str = "live",
    embeddings: Embeddings | None = None,
    reranker: DocumentReranker | None = None,
    ks: tuple[int, ...] = DEFAULT_KS,
    batch_size: int = 64,
    rebuild_index: bool = False,
) -> dict[str, Any]:
    """
    Run reproducible stage-by-stage retriever baseline on IBM watsonxDocsQA.

    Evaluates dense_only, bm25_only, hybrid_rrf, hybrid_rrf_rerank, and
    hybrid_rrf_rerank_filter using document-level relevance mapped from chunks.
    """
    @traceable(name="evaluation.retriever.baseline", run_type="chain")
    def _run_traced(retrieval_config: RetrievalConfig | None) -> dict[str, Any]:
        if mode not in {"live", "deterministic"}:
            raise ValueError("mode must be 'live' or 'deterministic'.")

        resolved_cfg = retrieval_config or RetrievalConfig(
            persist_directory=str(persist_directory),
            collection_name=collection_name,
        )
        dataset = load_ibm_split(
            split=split,
            dataset_dir=dataset_dir,
            text_column="document",
        )

        if embeddings is not None:
            resolved_embeddings = embeddings
            dense_label = type(embeddings).__name__
        elif mode == "deterministic":
            resolved_embeddings = DeterministicHashEmbeddings()
            dense_label = "deterministic-hash-128d"
        else:
            resolved_embeddings = None
            dense_label = f"ollama:{resolved_cfg.embedding_model}"

        resolved_reranker = reranker or CrossEncoderReranker(
            model_name=resolved_cfg.reranker_model,
            batch_size=resolved_cfg.rerank_batch_size,
            max_length=resolved_cfg.rerank_max_length,
            local_files_only=(mode == "deterministic"),
        )

        max_k = max(ks)
        ollama_runtime = (
            _ollama_runtime_metadata(resolved_cfg.embedding_model, "llama3.2:3b")
            if mode == "live"
            else None
        )

        if mode == "deterministic" and Path(persist_directory) == DEFAULT_BENCHMARK_CHROMA_DIR:
            with TemporaryDirectory(prefix="ibm_det_chroma_", ignore_cleanup_errors=True) as tmp_dir:
                return _execute_stages(
                    dataset=dataset,
                    dataset_dir=dataset_dir,
                    persist_directory=tmp_dir,
                    collection_name=f"{collection_name}_det",
                    config=resolved_cfg,
                    mode=mode,
                    dense_label=dense_label,
                    resolved_embeddings=resolved_embeddings,
                    resolved_reranker=resolved_reranker,
                    ollama_runtime=ollama_runtime,
                    ks=ks,
                    max_k=max_k,
                    batch_size=batch_size,
                    rebuild_index=True,
                )

        return _execute_stages(
            dataset=dataset,
            dataset_dir=dataset_dir,
            persist_directory=persist_directory,
            collection_name=collection_name,
            config=resolved_cfg,
            mode=mode,
            dense_label=dense_label,
            resolved_embeddings=resolved_embeddings,
            resolved_reranker=resolved_reranker,
            ollama_runtime=ollama_runtime,
            ks=ks,
            max_k=max_k,
            batch_size=batch_size,
            rebuild_index=rebuild_index,
        )

    return _run_traced(config)


def _execute_stages(
    *,
    dataset,
    dataset_dir: str | Path,
    persist_directory: str | Path,
    collection_name: str,
    config: RetrievalConfig,
    mode: str,
    dense_label: str,
    resolved_embeddings: Embeddings | None,
    resolved_reranker: DocumentReranker,
    ollama_runtime: dict[str, Any] | None,
    ks: tuple[int, ...],
    max_k: int,
    batch_size: int,
    rebuild_index: bool,
) -> dict[str, Any]:
    index_started = time.perf_counter()
    indexed = build_or_load_benchmark_index(
        dataset_dir=dataset_dir,
        persist_directory=persist_directory,
        collection_name=collection_name,
        config=config,
        text_column="document",
        embeddings=resolved_embeddings,
        batch_size=batch_size,
        rebuild=rebuild_index,
    )
    index_elapsed_s = time.perf_counter() - index_started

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

    class PassThroughFilter(ContextFilter):
        def filter(self, documents: list[Document]) -> list[Document]:
            return list(documents)

    no_filter = PassThroughFilter(
        max_chunks=config.rerank_k,
        max_characters=1_000_000,
        min_score=None,
    )
    prod_filter = ContextFilter(
        max_chunks=config.max_chunks,
        max_characters=config.max_characters,
        min_score=config.min_score,
    )

    pipeline_rerank_only = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=resolved_reranker,
        context_filter=no_filter,
        candidate_k=config.candidate_k,
        rerank_k=config.rerank_k,
        query_generator=MultiQueryGenerator(max_alternatives=0),
        query_fusion=ReciprocalRankFusion(k=config.fusion_k),
        dedup_before_rerank=config.dedup_before_rerank,
    )
    pipeline_rerank_filter = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=resolved_reranker,
        context_filter=prod_filter,
        candidate_k=config.candidate_k,
        rerank_k=config.rerank_k,
        query_generator=MultiQueryGenerator(max_alternatives=0),
        query_fusion=ReciprocalRankFusion(k=config.fusion_k),
        dedup_before_rerank=config.dedup_before_rerank,
    )

    stages = {
        "dense_only": lambda q: vector_store.search(q, k=max_k),
        "bm25_only": lambda q: bm25_retriever.search(q, k=max_k),
        "hybrid_rrf": lambda q: hybrid_retriever.search(q, top_k=config.candidate_k),
        "hybrid_rrf_rerank": pipeline_rerank_only.search,
        "hybrid_rrf_rerank_filter": pipeline_rerank_filter.search,
    }

    stage_results = {
        name: evaluate_ibm_stage(dataset.cases, fn, ks=ks)
        for name, fn in stages.items()
    }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": mode,
        "dataset": {
            "name": dataset.dataset_name,
            "split": dataset.split,
            "text_column": dataset.text_column,
            "corpus_documents": len(dataset.corpus),
            "corpus_chunks": len(chunks),
            "sample_size": len(dataset.cases),
            "corpus_sha256": dataset.corpus_hash,
            "split_sha256": dataset.split_hash,
        },
        "configuration": {
            "retrieval_config": asdict(config),
            "dense_backend": dense_label,
            "reranker_backend": getattr(
                resolved_reranker, "model_name", type(resolved_reranker).__name__
            ),
            "ks": list(ks),
            "relevance_granularity": "document_level (chunks mapped to doc_id)",
        },
        "index_manifest": indexed["manifest"],
        "index_elapsed_seconds": round(index_elapsed_s, 3),
        "runtime": {
            "ollama": ollama_runtime,
            "packages": _package_versions(),
        },
        "stages": stage_results,
    }


def render_ibm_retriever_markdown(report: dict[str, Any]) -> str:
    ds = report["dataset"]
    cfg = report["configuration"]["retrieval_config"]
    lines = [
        f"# IBM watsonxDocsQA Retriever Baseline ({report['execution_mode']}, split={ds['split']})",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset:** `{ds['name']}` (`split={ds['split']}`, `n={ds['sample_size']}` queries, `{ds['corpus_documents']}` docs -> `{ds['corpus_chunks']}` chunks)",
        f"- **Relevance granularity:** `{report['configuration']['relevance_granularity']}`",
        f"- **Hashes:** corpus `{ds['corpus_sha256'][:12]}...`, split `{ds['split_sha256'][:12]}...`",
        f"- **Backends:** dense=`{report['configuration']['dense_backend']}`, sparse=`BM25Okapi`, reranker=`{report['configuration']['reranker_backend']}`",
        f"- **Config:** `chunk_size={cfg['chunk_size']}`, `chunk_overlap={cfg['chunk_overlap']}`, `dense_k={cfg['dense_k']}`, `sparse_k={cfg['sparse_k']}`, `fusion_k={cfg['fusion_k']}`, `candidate_k={cfg['candidate_k']}`, `rerank_k={cfg['rerank_k']}`, `max_chunks={cfg['max_chunks']}`, `min_score={cfg['min_score']}`",
        f"- **Chroma collection:** `{cfg['collection_name']}` in `{cfg['persist_directory']}` (`count={report['index_manifest']['collection_count']}`)",
        "",
        f"> **Note on K=10 & sample size:** `rerank_k={cfg['rerank_k']}` and `max_chunks={cfg['max_chunks']}` cap reranked stages at {cfg['max_chunks']} chunks, so `@10` equals `@5` for reranked stages. Because `n={ds['sample_size']}`, treat small metric deltas cautiously.",
        "",
        "## Stage Comparison (Document-Level Metrics)",
        "",
        "| Stage | P@1 | P@5 | R@1 | R@3 | R@5 | R@10 | Hit@5 | MRR@5 | NDCG@5 | Zero-Res | Chunks | Mean ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for stage_name, stage in report["stages"].items():
        m1 = stage["metrics_at"]["1"]
        m3 = stage["metrics_at"]["3"]
        m5 = stage["metrics_at"]["5"]
        m10 = stage["metrics_at"]["10"]
        lines.append(
            f"| `{stage_name}` "
            f"| {m1['precision']:.3f} "
            f"| {m5['precision']:.3f} "
            f"| {m1['recall']:.3f} "
            f"| {m3['recall']:.3f} "
            f"| {m5['recall']:.3f} "
            f"| {m10['recall']:.3f} "
            f"| {m5['hit_rate']:.3f} "
            f"| {m5['mrr']:.3f} "
            f"| {m5['ndcg']:.3f} "
            f"| {stage['zero_result_rate']:.3f} ({stage['zero_result_count']}) "
            f"| {stage['mean_returned_chunks']:.2f} "
            f"| {stage['latency_ms']['mean']:.2f} "
            f"| {stage['latency_ms']['p95']:.2f} |"
        )

    lines += [
        "",
        "## Full K Breakdown (1, 3, 5, 10)",
        "",
        "| Stage | K | Precision@K | ReturnedP@K | Recall@K | HitRate@K | MRR@K | NDCG@K |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stage_name, stage in report["stages"].items():
        for k_str, metrics in stage["metrics_at"].items():
            lines.append(
                f"| `{stage_name}` | {k_str} "
                f"| {metrics['precision']:.3f} "
                f"| {metrics['returned_precision']:.3f} "
                f"| {metrics['recall']:.3f} "
                f"| {metrics['hit_rate']:.3f} "
                f"| {metrics['mrr']:.3f} "
                f"| {metrics['ndcg']:.3f} |"
            )

    prod_stage = report["stages"]["hybrid_rrf_rerank_filter"]
    failures = [
        r for r in prod_stage["per_query"] if r["metrics"]["5"]["recall"] < 1.0
    ]
    lines += [
        "",
        f"## Failure Cases in `hybrid_rrf_rerank_filter` (Recall@5 < 1.0: {len(failures)}/{ds['sample_size']})",
        "",
        "| Question ID | Target Doc ID | Retrieved Doc IDs | Chunks | Top Rerank Scores |",
        "|---|---|---|---:|---|",
    ]
    if not failures:
        lines.append("| (none) | — | — | — | — |")
    else:
        for row in failures:
            scores = ", ".join(f"{s:.2f}" for s in row["rerank_scores"][:3]) or "none"
            ret_docs = ", ".join(row["retrieved_doc_ids"][:5]) or "(empty)"
            lines.append(
                f"| `{row['question_id']}` | `{', '.join(row['relevant_doc_ids'])}` "
                f"| `{ret_docs}` | {row['returned_chunk_count']} | {scores} |"
            )

    lines.append("")
    return "\n".join(lines)


def write_ibm_retriever_reports(
    report: dict[str, Any],
    output_dir: str | Path = DEFAULT_IBM_REPORTS_DIR,
) -> tuple[Path, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = report["dataset"]["split"]
    mode = report["execution_mode"]
    stem = f"ibm_retriever_baseline_{split}_{mode}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(
        render_ibm_retriever_markdown(report),
        encoding="utf-8",
    )
    return json_path, md_path


def main() -> None:
    configure_langsmith(default_project=DEFAULT_EVAL_PROJECT, load_env=True)
    parser = argparse.ArgumentParser(
        description="Run isolated IBM watsonxDocsQA retriever baseline."
    )
    parser.add_argument(
        "--split",
        choices=("train", "test"),
        default="train",
        help="Evaluation split (default: train; keep test held out during tuning).",
    )
    parser.add_argument(
        "--mode",
        choices=("live", "deterministic"),
        default="live",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--output-dir", default=str(DEFAULT_IBM_REPORTS_DIR))
    args = parser.parse_args()

    report = run_ibm_retriever_baseline(
        split=args.split,
        mode=args.mode,
        batch_size=args.batch_size,
        rebuild_index=args.rebuild_index,
    )
    json_path, md_path = write_ibm_retriever_reports(
        report, output_dir=args.output_dir
    )
    print(render_ibm_retriever_markdown(report))
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
