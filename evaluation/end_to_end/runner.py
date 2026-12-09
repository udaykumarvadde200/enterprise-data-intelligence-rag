import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

from app.core.langsmith import DEFAULT_EVAL_PROJECT, configure_langsmith, traceable
from app.rag.answer_generator import GroundedAnswerGenerator
from app.rag.bm25_retriever import BM25DocumentRetriever
from app.rag.config import RetrievalConfig
from app.rag.context_filter import ContextFilter
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.multi_query_generator import MultiQueryGenerator
from app.rag.reranker import CrossEncoderReranker
from app.rag.retrieval_pipeline import RetrievalPipeline
from app.rag.rrf import ReciprocalRankFusion
from evaluation.datasets.ibm_loader import DEFAULT_IBM_DATASET_DIR, load_ibm_split
from evaluation.generator.runner import is_abstention_answer
from evaluation.judges.ollama_judge import LocalOllamaJudge
from evaluation.retriever.indexer import (
    DEFAULT_BENCHMARK_CHROMA_DIR,
    DEFAULT_BENCHMARK_COLLECTION,
    build_or_load_benchmark_index,
)


DEFAULT_REPORTS_DIR = Path("evaluation/reports")


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(
        len(sorted_values) - 1,
        max(0, math.ceil(pct * len(sorted_values)) - 1),
    )
    return sorted_values[index]


def compute_citation_metrics(
    answer: str,
    sources: list[dict[str, Any]],
    citation_ids: list[str],
    relevant_doc_ids: set[str] | frozenset[str],
    abstained: bool,
) -> dict[str, Any]:
    """
    Compute deterministic Citation Precision, Citation Recall, and Claim Citation Coverage.

    - citation_precision: fraction of cited [S#] IDs pointing to a relevant doc_id.
    - citation_recall: fraction of relevant_doc_ids covered by cited [S#] IDs.
    - claim_citation_coverage: fraction of claims carrying at least one valid [S#].
    """
    if abstained or not citation_ids:
        return {
            "cited_doc_ids": [],
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "claim_citation_coverage": 0.0,
        }

    source_to_doc = {
        str(src.get("id", "")): str(src.get("source", ""))
        for src in sources
    }
    cited_docs = [source_to_doc.get(cid, "") for cid in citation_ids if cid in source_to_doc]
    valid_cited_docs = [d for d in cited_docs if d]

    if not valid_cited_docs:
        cit_prec = 0.0
    else:
        relevant_hits = sum(1 for d in valid_cited_docs if d in relevant_doc_ids)
        cit_prec = relevant_hits / len(valid_cited_docs)

    unique_cited = set(valid_cited_docs)
    if not relevant_doc_ids:
        cit_rec = 0.0
    else:
        cit_rec = len(unique_cited & set(relevant_doc_ids)) / len(relevant_doc_ids)

    claims = GroundedAnswerGenerator._split_claims(answer)
    valid_id_set = set(source_to_doc.keys())
    if not claims:
        claim_cov = 0.0
    else:
        cited_claims = 0
        for claim in claims:
            found_ids = {
                f"S{m}" for m in GroundedAnswerGenerator.CITATION_PATTERN.findall(claim)
            }
            if found_ids & valid_id_set:
                cited_claims += 1
        claim_cov = cited_claims / len(claims)

    return {
        "cited_doc_ids": list(dict.fromkeys(valid_cited_docs)),
        "citation_precision": cit_prec,
        "citation_recall": cit_rec,
        "claim_citation_coverage": claim_cov,
    }


@traceable(name="evaluation.e2e.collect", run_type="chain")
def collect_e2e_outputs(
    split: str = "train",
    limit: int | None = 15,
    dataset_dir: str | Path = DEFAULT_IBM_DATASET_DIR,
    persist_directory: str | Path = DEFAULT_BENCHMARK_CHROMA_DIR,
    collection_name: str = DEFAULT_BENCHMARK_COLLECTION,
    config: RetrievalConfig | None = None,
    retrieval_pipeline: Any | None = None,
    answer_generator: GroundedAnswerGenerator | None = None,
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Step 1: Run full retrieval + grounded generation pipeline and cache outputs."""
    dataset = load_ibm_split(split=split, dataset_dir=dataset_dir, text_column="document")
    cases = list(dataset.cases[:limit] if limit else dataset.cases)
    config = config or RetrievalConfig(
        persist_directory=str(persist_directory),
        collection_name=collection_name,
    )

    reranker = None
    if retrieval_pipeline is None:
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
        retrieval_pipeline = RetrievalPipeline(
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

    generator = answer_generator or GroundedAnswerGenerator()

    rows: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        t0 = time.perf_counter()
        docs = retrieval_pipeline.search(case.question)
        t_ret = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ans_res = generator.generate(query=case.question, documents=docs)
        t_gen = (time.perf_counter() - t1) * 1000.0

        abstained = is_abstention_answer(ans_res.answer, ans_res.citation_ids)
        cit = compute_citation_metrics(
            answer=ans_res.answer,
            sources=ans_res.sources,
            citation_ids=ans_res.citation_ids,
            relevant_doc_ids=case.relevant_doc_ids,
            abstained=abstained,
        )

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
                "actual_output": ans_res.answer,
                "citation_ids": list(ans_res.citation_ids),
                "abstained": abstained,
                **cit,
                "retrieval_ms": t_ret,
                "generation_ms": t_gen,
                "total_ms": t_ret + t_gen,
            }
        )
        print(
            f"[e2e_run] {idx}/{len(cases)} {case.question_id}: "
            f"abstained={abstained}, citP={cit['citation_precision']:.2f}, "
            f"citR={cit['citation_recall']:.2f}, total_ms={t_ret + t_gen:.0f}",
            flush=True,
        )

    # Free CrossEncoder VRAM before Ollama judge runs.
    if reranker is not None:
        del reranker, retrieval_pipeline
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
        "sample_size": len(rows),
        "rows": rows,
    }
    if cache_path is not None:
        out = Path(cache_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload


@traceable(name="evaluation.e2e.score", run_type="chain")
def score_e2e_outputs(
    outputs_payload: dict[str, Any],
    judge_model: str = "qwen2.5:7b",
    threshold: float = 0.5,
    checkpoint_path: str | Path | None = None,
    judge: Any | None = None,
) -> dict[str, Any]:
    """Step 2: Score cached E2E outputs with DeepEval + local Ollama judge sequentially."""
    resolved_judge = judge or LocalOllamaJudge(model=judge_model, temperature=0.0)

    checkpoint: dict[str, dict[str, Any]] = {}
    cp_file = Path(checkpoint_path) if checkpoint_path else None
    if cp_file and cp_file.is_file():
        checkpoint = json.loads(cp_file.read_text(encoding="utf-8"))

    rows = outputs_payload["rows"]
    scored: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        qid = row["question_id"]
        if qid in checkpoint:
            scored.append(checkpoint[qid])
            continue

        retrieval_ctx = row["retrieval_context"]
        test_case = LLMTestCase(
            input=row["question"],
            actual_output=row["actual_output"],
            expected_output=row["expected_output"],
            retrieval_context=retrieval_ctx,
            context=[row["ground_truth_context"]],
        )

        scores: dict[str, float | None] = {}
        reasons: dict[str, str | None] = {}
        errors: list[str] = []
        started = time.perf_counter()

        # Retrieval contextual metrics
        if not retrieval_ctx:
            scores["contextual_precision"] = 0.0
            scores["contextual_recall"] = 0.0
            reasons["contextual_precision"] = "No chunks retrieved."
            reasons["contextual_recall"] = "No chunks retrieved."
        else:
            for m_name, metric in (
                (
                    "contextual_precision",
                    ContextualPrecisionMetric(
                        threshold=threshold,
                        model=resolved_judge,
                        include_reason=True,
                        async_mode=False,
                    ),
                ),
                (
                    "contextual_recall",
                    ContextualRecallMetric(
                        threshold=threshold,
                        model=resolved_judge,
                        include_reason=True,
                        async_mode=False,
                    ),
                ),
            ):
                try:
                    metric.measure(test_case, _show_indicator=False)
                    scores[m_name] = float(metric.score)
                    reasons[m_name] = getattr(metric, "reason", None)
                except Exception as exc:
                    scores[m_name] = None
                    reasons[m_name] = None
                    errors.append(f"{m_name}: {exc}")

        # End-to-end answer metrics
        if row["abstained"]:
            scores["answer_correctness"] = 0.0
            scores["faithfulness"] = 1.0
            scores["answer_relevancy"] = 0.0
            reasons["answer_note"] = "Generator abstained on answerable query."
        else:
            ans_metrics = {
                "answer_correctness": GEval(
                    name="Answer Correctness",
                    criteria=(
                        "Evaluate whether the actual output is factually correct compared "
                        "to the expected output for the given input."
                    ),
                    evaluation_params=[
                        SingleTurnParams.INPUT,
                        SingleTurnParams.ACTUAL_OUTPUT,
                        SingleTurnParams.EXPECTED_OUTPUT,
                    ],
                    model=resolved_judge,
                    threshold=threshold,
                    async_mode=False,
                ),
                "faithfulness": FaithfulnessMetric(
                    threshold=threshold,
                    model=resolved_judge,
                    include_reason=True,
                    async_mode=False,
                ),
                "answer_relevancy": AnswerRelevancyMetric(
                    threshold=threshold,
                    model=resolved_judge,
                    include_reason=True,
                    async_mode=False,
                ),
            }
            for m_name, metric in ans_metrics.items():
                try:
                    metric.measure(test_case, _show_indicator=False)
                    scores[m_name] = float(metric.score)
                    reasons[m_name] = getattr(metric, "reason", None)
                except Exception as exc:
                    scores[m_name] = None
                    reasons[m_name] = None
                    errors.append(f"{m_name}: {exc}")

        record = {
            **row,
            **scores,
            "reasons": reasons,
            "errors": errors,
            "judge_ms": (time.perf_counter() - started) * 1000.0,
        }
        checkpoint[qid] = record
        scored.append(record)
        print(
            f"[e2e_judge] {idx}/{len(rows)} {qid}: "
            f"CP={scores['contextual_precision']} CR={scores['contextual_recall']} "
            f"Corr={scores['answer_correctness']} Faith={scores['faithfulness']} "
            f"Rel={scores['answer_relevancy']} Abst={row['abstained']}",
            flush=True,
        )
        if cp_file:
            cp_file.parent.mkdir(parents=True, exist_ok=True)
            cp_file.write_text(
                json.dumps(checkpoint, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    def _mean(key: str) -> float | None:
        vals = [r[key] for r in scored if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    ret_lats = sorted(r["retrieval_ms"] for r in scored)
    gen_lats = sorted(r["generation_ms"] for r in scored)
    tot_lats = sorted(r["total_ms"] for r in scored)
    abst_count = sum(1 for r in scored if r["abstained"])

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": outputs_payload["split"],
        "sample_size": len(scored),
        "judge_model": resolved_judge.get_model_name(),
        "threshold": threshold,
        "summary": {
            "contextual_precision": _mean("contextual_precision"),
            "contextual_recall": _mean("contextual_recall"),
            "answer_correctness": _mean("answer_correctness"),
            "faithfulness": _mean("faithfulness"),
            "answer_relevancy": _mean("answer_relevancy"),
            "citation_precision": _mean("citation_precision"),
            "citation_recall": _mean("citation_recall"),
            "claim_citation_coverage": _mean("claim_citation_coverage"),
            "abstention_count": abst_count,
            "abstention_rate": abst_count / len(scored) if scored else 0.0,
            "judge_error_count": sum(len(r.get("errors", [])) for r in scored),
            "latency_ms": {
                "retrieval_mean": sum(ret_lats) / len(ret_lats) if ret_lats else 0.0,
                "generation_mean": sum(gen_lats) / len(gen_lats) if gen_lats else 0.0,
                "total_mean": sum(tot_lats) / len(tot_lats) if tot_lats else 0.0,
                "total_p95": _percentile(tot_lats, 0.95),
            },
        },
        "per_query": scored,
    }


def render_e2e_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lat = s["latency_ms"]

    def _fmt(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "n/a"

    lines = [
        f"# IBM watsonxDocsQA End-to-End RAG Evaluation (split={report['split']})",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Sample size:** `n={report['sample_size']}`",
        f"- **Judge model:** `{report['judge_model']}` (`threshold={report['threshold']}`)",
        "",
        "## End-to-End Metrics Summary",
        "",
        "| Metric | Score |",
        "|---|---:|",
        f"| Contextual Precision (`DeepEval`) | {_fmt(s['contextual_precision'])} |",
        f"| Contextual Recall (`DeepEval`) | {_fmt(s['contextual_recall'])} |",
        f"| Answer Correctness (`GEval`) | {_fmt(s['answer_correctness'])} |",
        f"| Faithfulness (`DeepEval`) | {_fmt(s['faithfulness'])} |",
        f"| Answer Relevancy (`DeepEval`) | {_fmt(s['answer_relevancy'])} |",
        f"| Citation Precision (deterministic) | {_fmt(s['citation_precision'])} |",
        f"| Citation Recall (deterministic) | {_fmt(s['citation_recall'])} |",
        f"| Claim Citation Coverage (deterministic) | {_fmt(s['claim_citation_coverage'])} |",
        f"| False Abstention Rate | {s['abstention_rate']:.3f} ({s['abstention_count']}/{report['sample_size']}) |",
        f"| Mean Retrieval / Generation / Total Latency (ms) | {lat['retrieval_mean']:.1f} / {lat['generation_mean']:.1f} / {lat['total_mean']:.1f} |",
        f"| p95 Total Latency (ms) | {lat['total_p95']:.1f} |",
        f"| Judge Errors | {s['judge_error_count']} |",
        "",
    ]

    threshold = report["threshold"]
    failed = []
    for row in report.get("per_query", []):
        vals = [
            row.get("contextual_precision"),
            row.get("contextual_recall"),
            row.get("answer_correctness"),
            row.get("faithfulness"),
            row.get("answer_relevancy"),
        ]
        if (
            row.get("abstained")
            or row.get("errors")
            or any(v is not None and v < threshold for v in vals)
        ):
            failed.append(row)

    lines.extend(
        [
            f"## Failed / Below-Threshold Cases ({len(failed)}/{report['sample_size']})",
            "",
            "| Question ID | Abstained | CP | CR | Corr | Faith | Rel | CitP | CitR | Reason / Error |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    if not failed:
        lines.append("| (none) | — | — | — | — | — | — | — | — | All cases passed threshold |")
    else:
        for row in failed:
            reasons = row.get("reasons") or {}
            parts = [f"{k}: {v}" for k, v in reasons.items() if v]
            if row.get("errors"):
                parts.append("ERR: " + "; ".join(row["errors"]))
            reason_text = " | ".join(parts).replace("\n", " ").replace("|", "\\|")
            lines.append(
                f"| `{row['question_id']}` | `{row['abstained']}` "
                f"| {_fmt(row.get('contextual_precision'))} "
                f"| {_fmt(row.get('contextual_recall'))} "
                f"| {_fmt(row.get('answer_correctness'))} "
                f"| {_fmt(row.get('faithfulness'))} "
                f"| {_fmt(row.get('answer_relevancy'))} "
                f"| {_fmt(row.get('citation_precision'))} "
                f"| {_fmt(row.get('citation_recall'))} "
                f"| {reason_text} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    configure_langsmith(default_project=DEFAULT_EVAL_PROJECT, load_env=True)
    parser = argparse.ArgumentParser(
        description="Run End-to-End RAG evaluation on IBM watsonxDocsQA."
    )
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument(
        "--limit",
        type=int,
        default=15,
        help="Max cases to evaluate (default: 15 for train/test; 0 = full split).",
    )
    parser.add_argument("--judge-model", default="qwen2.5:7b")
    parser.add_argument("--output-dir", default=str(DEFAULT_REPORTS_DIR))
    args = parser.parse_args()

    effective_limit = None if args.limit <= 0 else args.limit
    out_dir = Path(args.output_dir)
    cache_path = out_dir / f"ibm_e2e_outputs_{args.split}.json"
    cp_path = out_dir / f"ibm_e2e_eval_{args.split}_checkpoint.json"

    outputs = collect_e2e_outputs(
        split=args.split,
        limit=effective_limit,
        cache_path=cache_path,
    )
    report = score_e2e_outputs(
        outputs,
        judge_model=args.judge_model,
        checkpoint_path=cp_path,
    )
    json_path = out_dir / f"ibm_e2e_eval_{args.split}.json"
    md_path = out_dir / f"ibm_e2e_eval_{args.split}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_e2e_markdown(report), encoding="utf-8")
    print(render_e2e_markdown(report))
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
