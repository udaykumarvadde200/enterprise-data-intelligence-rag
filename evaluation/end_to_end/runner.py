import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import math
import os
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
from langchain_core.documents import Document

from app.core.langsmith import DEFAULT_EVAL_PROJECT, configure_langsmith, traceable
from app.llm.groq_client import GroqClient
from app.llm.ollama_client import OllamaClient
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
from evaluation.experiments.tracker import (
    apply_random_seed,
    collect_package_versions,
    current_git_state,
    disable_langsmith_tracing,
    hash_dataset_files,
    resolve_hf_cached_revision,
    resolve_model_provenance,
    sha256_file,
    sha256_json,
    write_experiment_bundle,
)
from evaluation.generator.runner import is_abstention_answer
from evaluation.judges.ollama_judge import LocalOllamaJudge
from evaluation.retriever.indexer import (
    DEFAULT_BENCHMARK_CHROMA_DIR,
    DEFAULT_BENCHMARK_COLLECTION,
    build_or_load_benchmark_index,
)
from evaluation.stats import wilson_interval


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
    invalid_citation_ids: list[str] = []
    uncited_claim_count = 0
    if not claims:
        claim_cov = 0.0
    else:
        cited_claims = 0
        for claim in claims:
            found_ids = [
                f"S{m}" for m in GroundedAnswerGenerator.CITATION_PATTERN.findall(claim)
            ]
            for cid in found_ids:
                if cid not in valid_id_set and cid not in invalid_citation_ids:
                    invalid_citation_ids.append(cid)
            if set(found_ids) & valid_id_set:
                cited_claims += 1
            else:
                uncited_claim_count += 1
        claim_cov = cited_claims / len(claims)

    return {
        "cited_doc_ids": list(dict.fromkeys(valid_cited_docs)),
        "citation_precision": cit_prec,
        "citation_recall": cit_rec,
        "claim_citation_coverage": claim_cov,
        "invalid_citation_ids": invalid_citation_ids,
        "uncited_claim_count": uncited_claim_count,
    }


def load_replay_contexts(
    path: str | Path,
) -> tuple[dict[str, list[Document]], dict[str, Any]]:
    """
    Load exact ordered retrieved documents from a saved .jsonl or .json artifact.

    Rejects missing/empty/mismatched records instead of silently falling back
    to live retrieval. Preserves exact rank ordering so [S1]..[Sk] map cleanly.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Replay contexts file not found: {file_path}")

    raw_rows: list[dict[str, Any]]
    if file_path.suffix.lower() == ".jsonl":
        raw_rows = [
            json.loads(line)
            for line in file_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            raw_rows = payload
        elif isinstance(payload, dict):
            raw_rows = payload.get("rows") or payload.get("per_query") or []
        else:
            raise ValueError(f"Unsupported replay file format: {file_path}")

    if not raw_rows:
        raise ValueError(f"Replay contexts file is empty: {file_path}")

    docs_by_qid: dict[str, list[Document]] = {}
    for idx, row in enumerate(raw_rows, start=1):
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Replay row #{idx} is missing valid 'question_id'.")
        contexts = row.get("retrieval_context")
        doc_ids = row.get("retrieved_doc_ids")
        if not isinstance(contexts, list) or not isinstance(doc_ids, list):
            raise ValueError(
                f"Replay row {qid!r} must include list fields 'retrieval_context' and 'retrieved_doc_ids'."
            )
        if not contexts:
            raise ValueError(f"Replay row {qid!r} has empty 'retrieval_context'.")
        if len(contexts) != len(doc_ids):
            raise ValueError(
                f"Replay row {qid!r} has mismatched lengths: "
                f"retrieval_context={len(contexts)} vs retrieved_doc_ids={len(doc_ids)}."
            )
        reconstructed: list[Document] = []
        for rank, (text, doc_id) in enumerate(zip(contexts, doc_ids), start=1):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Replay row {qid!r} chunk #{rank} has empty text.")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"Replay row {qid!r} chunk #{rank} has empty doc_id.")
            reconstructed.append(
                Document(
                    page_content=text,
                    metadata={"source": doc_id, "doc_id": doc_id, "replay_rank": rank},
                )
            )
        docs_by_qid[qid] = reconstructed

    meta = {
        "replay_source_path": str(file_path),
        "replay_source_sha256": sha256_file(file_path),
        "replay_question_count": len(docs_by_qid),
    }
    return docs_by_qid, meta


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
    replay_contexts: dict[str, list[Document]] | None = None,
) -> dict[str, Any]:
    """Step 1: Run retrieval (or exact context replay) + grounded generation and cache outputs."""
    dataset = load_ibm_split(split=split, dataset_dir=dataset_dir, text_column="document")
    cases = list(dataset.cases[:limit] if limit else dataset.cases)

    if replay_contexts is not None:
        missing_qids = [c.question_id for c in cases if c.question_id not in replay_contexts]
        if missing_qids:
            raise ValueError(
                f"Replay contexts missing required question ID(s): {missing_qids}. "
                "Refusing to fall back to live retrieval."
            )

    config = config or RetrievalConfig(
        persist_directory=str(persist_directory),
        collection_name=collection_name,
    )

    reranker = None
    if replay_contexts is None and retrieval_pipeline is None:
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
        if replay_contexts is not None:
            docs = list(replay_contexts[case.question_id])
        else:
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
                "verification_trace": getattr(ans_res, "verification_trace", None),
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
    rows = outputs_payload["rows"]
    outputs_hash = sha256_json(rows)

    checkpoint: dict[str, Any] = {}
    cp_file = Path(checkpoint_path) if checkpoint_path else None
    if cp_file and cp_file.is_file():
        loaded_cp = json.loads(cp_file.read_text(encoding="utf-8"))
        meta = loaded_cp.get("__meta__") if isinstance(loaded_cp, dict) else None
        if isinstance(meta, dict) and meta.get("outputs_sha256") == outputs_hash:
            checkpoint = loaded_cp
        else:
            print(
                "[e2e_judge] Ignoring stale checkpoint (outputs_sha256 mismatch).",
                flush=True,
            )
            checkpoint = {}

    checkpoint["__meta__"] = {
        "outputs_sha256": outputs_hash,
        "judge_model": resolved_judge.get_model_name(),
        "threshold": threshold,
    }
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

    def _mean(key: str, subset: list[dict[str, Any]] | None = None) -> float | None:
        target = scored if subset is None else subset
        vals = [r[key] for r in target if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    non_abstained = [r for r in scored if not r["abstained"]]
    ret_lats = sorted(r["retrieval_ms"] for r in scored)
    gen_lats = sorted(r["generation_ms"] for r in scored)
    tot_lats = sorted(r["total_ms"] for r in scored)
    abst_count = sum(1 for r in scored if r["abstained"])
    abst_ci_low, abst_ci_high = wilson_interval(abst_count, len(scored))

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": outputs_payload["split"],
        "sample_size": len(scored),
        "outputs_sha256": outputs_hash,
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
            "abstention_rate_ci95": [round(abst_ci_low, 4), round(abst_ci_high, 4)],
            "non_abstained_count": len(non_abstained),
            "non_abstained_summary": {
                "answer_correctness": _mean("answer_correctness", non_abstained),
                "faithfulness": _mean("faithfulness", non_abstained),
                "answer_relevancy": _mean("answer_relevancy", non_abstained),
                "citation_precision": _mean("citation_precision", non_abstained),
                "citation_recall": _mean("citation_recall", non_abstained),
                "claim_citation_coverage": _mean("claim_citation_coverage", non_abstained),
            },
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
    error_analysis = build_e2e_error_analysis(report)
    report["error_analysis"] = error_analysis
    report["error_category_counts"] = dict(
        sorted(Counter(r["failure_category"] for r in error_analysis).items())
    )
    return report


def build_e2e_error_analysis(
    report: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build structured error-analysis records for every failed/abstained case."""
    threshold = float(report.get("threshold", 0.5))
    records: list[dict[str, Any]] = []
    for row in report.get("per_query", []):
        cr = row.get("contextual_recall")
        corr = row.get("answer_correctness")
        faith = row.get("faithfulness")
        rel = row.get("answer_relevancy")
        cit_p = row.get("citation_precision")
        abstained = bool(row.get("abstained"))
        errors = row.get("errors") or []

        is_failure = abstained or bool(errors) or any(
            v is not None and v < threshold for v in (corr, faith, rel)
        )
        if not is_failure:
            continue

        if errors:
            category = "judge_error"
            root_cause = "DeepEval judge error during scoring."
            action = "Inspect judge output/timeout and re-score with clean checkpoint."
        elif abstained and (cr is not None and cr >= 0.5):
            category = "false_abstention_after_retrieval"
            root_cause = "Evidence was retrieved, but generator/verifier abstained."
            action = "Inspect verifier rejection reason and retry feedback."
        elif abstained:
            category = "retrieval_miss_or_abstention"
            root_cause = "Insufficient relevant evidence retrieved or low contextual recall."
            action = "Inspect retriever ranking and candidate pool."
        elif faith is not None and faith < threshold:
            category = "unfaithful_claim"
            root_cause = "Generated answer introduced contradicted or unsupported fact."
            action = "Tighten claim-level verifier check for numeric/entity accuracy."
        elif rel is not None and rel < threshold and (cit_p is not None and cit_p < threshold):
            category = "tangential_context_dump"
            root_cause = "Answer cited unrelated retrieved chunks alongside the target chunk."
            action = "Suppress irrelevant chunks during generation and verify per-claim support."
        else:
            category = "incomplete_or_low_relevance_answer"
            root_cause = "Answer missed expected details or included low-relevance text."
            action = "Improve multi-part coverage and answer focus."

        records.append(
            {
                "question_id": row.get("question_id"),
                "question": row.get("question"),
                "expected_output": row.get("expected_output"),
                "retrieved_doc_ids": row.get("retrieved_doc_ids", []),
                "actual_output": row.get("actual_output"),
                "abstained": abstained,
                "failure_category": category,
                "root_cause": root_cause,
                "proposed_corrective_action": action,
                "metrics": {
                    "contextual_precision": row.get("contextual_precision"),
                    "contextual_recall": cr,
                    "answer_correctness": corr,
                    "faithfulness": faith,
                    "answer_relevancy": rel,
                    "citation_precision": cit_p,
                    "citation_recall": row.get("citation_recall"),
                },
            }
        )
    return records


def render_e2e_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lat = s["latency_ms"]

    def _fmt(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "n/a"

    abst_ci = s.get("abstention_rate_ci95") or [0.0, 0.0]
    na = s.get("non_abstained_summary") or {}
    na_n = s.get("non_abstained_count", 0)
    lines = [
        f"# IBM watsonxDocsQA End-to-End RAG Evaluation (split={report['split']})",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Sample size:** `n={report['sample_size']}` (`non_abstained={na_n}`)",
        f"- **Outputs SHA-256:** `{(report.get('outputs_sha256') or '')[:12]}`",
        f"- **Judge model:** `{report['judge_model']}` (`threshold={report['threshold']}`)",
        "",
        "## End-to-End Metrics Summary",
        "",
        "| Metric | All Cases | Non-Abstained Only |",
        "|---|---:|---:|",
        f"| Contextual Precision (`DeepEval`) | {_fmt(s['contextual_precision'])} | — |",
        f"| Contextual Recall (`DeepEval`) | {_fmt(s['contextual_recall'])} | — |",
        f"| Answer Correctness (`GEval`) | {_fmt(s['answer_correctness'])} | {_fmt(na.get('answer_correctness'))} |",
        f"| Faithfulness (`DeepEval`) | {_fmt(s['faithfulness'])} | {_fmt(na.get('faithfulness'))} |",
        f"| Answer Relevancy (`DeepEval`) | {_fmt(s['answer_relevancy'])} | {_fmt(na.get('answer_relevancy'))} |",
        f"| Citation Precision (deterministic) | {_fmt(s['citation_precision'])} | {_fmt(na.get('citation_precision'))} |",
        f"| Citation Recall (deterministic) | {_fmt(s['citation_recall'])} | {_fmt(na.get('citation_recall'))} |",
        f"| Claim Citation Coverage (deterministic) | {_fmt(s['claim_citation_coverage'])} | {_fmt(na.get('claim_citation_coverage'))} |",
        f"| False Abstention Rate | {s['abstention_rate']:.3f} ({s['abstention_count']}/{report['sample_size']}, 95% CI [{abst_ci[0]:.3f}, {abst_ci[1]:.3f}]) | — |",
        f"| Mean Retrieval / Generation / Total Latency (ms) | {lat['retrieval_mean']:.1f} / {lat['generation_mean']:.1f} / {lat['total_mean']:.1f} | — |",
        f"| p95 Total Latency (ms) | {lat['total_p95']:.1f} | — |",
        f"| Judge Errors | {s['judge_error_count']} | — |",
        "",
    ]

    cat_counts = report.get("error_category_counts") or {}
    if cat_counts:
        lines.extend(
            [
                "## Error Category Breakdown",
                "",
                "| Failure Category | Count |",
                "|---|---:|",
            ]
        )
        for category, count in cat_counts.items():
            lines.append(f"| `{category}` | {count} |")
        lines.append("")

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
    parser.add_argument(
        "--provider",
        choices=("ollama", "groq"),
        default="ollama",
        help="Backend provider for generator and verifier (default: production ollama).",
    )
    parser.add_argument(
        "--generator-model",
        default="llama3.2:3b",
        help="Model ID for answer generation (default: production llama3.2:3b).",
    )
    parser.add_argument(
        "--verifier-model",
        default="llama3.2:3b",
        help="Model ID for claim verification (default: production llama3.2:3b).",
    )
    parser.add_argument(
        "--replay-contexts",
        default=None,
        help="Optional .jsonl/.json path to replay exact saved retrieved contexts (bypasses retrieval).",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=None,
        help="Optional Ollama num_predict max output tokens applied to generation.",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help="Optional Ollama num_ctx context window applied to generator and verifier.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="Optional HTTP timeout (seconds) applied to generator and verifier requests.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Optional experiment ID to write bundle under evaluation/experiments/<id>/.",
    )
    parser.add_argument(
        "--enable-langsmith",
        action="store_true",
        default=False,
        help="Enable optional LangSmith tracing (disabled by default for offline evals).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Optional random seed recorded in experiment manifest.",
    )
    args = parser.parse_args()

    # Disable tracing before any LangSmith client or callback initializes.
    if not args.enable_langsmith:
        disable_langsmith_tracing()
    else:
        configure_langsmith(default_project=DEFAULT_EVAL_PROJECT, load_env=True)

    # Apply random seed to available RNGs and record outcome.
    seed_status = apply_random_seed(args.random_seed)

    # Capture Git state BEFORE generating any reports or experiment artifacts.
    git_state = current_git_state()
    dataset_dir = Path(DEFAULT_IBM_DATASET_DIR)
    dataset_hashes = hash_dataset_files(
        {
            "ibm_corpus_parquet": dataset_dir / "corpus.parquet",
            f"ibm_qa_{args.split}_parquet": dataset_dir / f"qa_{args.split}.parquet",
        }
    )
    package_versions = collect_package_versions()
    retrieval_cfg = RetrievalConfig()
    reranker_revision = (
        os.getenv("RERANKER_REVISION")
        or resolve_hf_cached_revision(retrieval_cfg.reranker_model)
    )
    # Instantiate independent generator and verifier clients explicitly so
    # manifest provenance always matches the actual models invoked.
    if args.provider == "groq":
        gen_client = GroqClient(
            model=args.generator_model,
            temperature=0.0,
            num_predict=args.num_predict,
            timeout=args.request_timeout or 60.0,
        )
        ver_client = GroqClient(
            model=args.verifier_model,
            temperature=0.0,
            response_format="json",
            num_predict=args.num_predict,
            timeout=args.request_timeout or 60.0,
        )
    else:
        gen_client = OllamaClient(
            model=args.generator_model,
            temperature=0.0,
            num_predict=args.num_predict,
            num_ctx=args.num_ctx,
            timeout=args.request_timeout,
        )
        ver_client = OllamaClient(
            model=args.verifier_model,
            temperature=0.0,
            response_format="json",
            num_ctx=args.num_ctx,
            timeout=args.request_timeout,
        )
    answer_generator = GroundedAnswerGenerator(llm=gen_client, verifier=ver_client)

    replay_docs: dict[str, list[Document]] | None = None
    replay_meta: dict[str, Any] | None = None
    if args.replay_contexts:
        replay_docs, replay_meta = load_replay_contexts(args.replay_contexts)

    model_provenance = resolve_model_provenance(
        generator_model=gen_client.model,
        verifier_model=ver_client.model,
        judge_model=args.judge_model,
        embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        reranker_model=retrieval_cfg.reranker_model,
        reranker_revision=reranker_revision,
    )
    if args.provider == "groq":
        model_provenance["generator"] = {
            "provider": "groq",
            "model": gen_client.model,
            "digest": None,
            "error": "hosted_api_no_local_digest",
        }
        model_provenance["verifier"] = {
            "provider": "groq",
            "model": ver_client.model,
            "digest": None,
            "error": "hosted_api_no_local_digest",
        }
    generation_settings = {
        "provider": args.provider,
        "generator_model": gen_client.model,
        "verifier_model": ver_client.model,
        "generator_temperature": gen_client.temperature,
        "verifier_temperature": ver_client.temperature,
        "num_predict": args.num_predict,
        "num_ctx": args.num_ctx,
        "request_timeout": args.request_timeout,
    }

    effective_limit = None if args.limit <= 0 else args.limit
    out_dir = Path(args.output_dir)
    cache_path = out_dir / f"ibm_e2e_outputs_{args.split}.json"
    cp_path = out_dir / f"ibm_e2e_eval_{args.split}_checkpoint.json"

    outputs = collect_e2e_outputs(
        split=args.split,
        limit=effective_limit,
        answer_generator=answer_generator,
        cache_path=cache_path,
        replay_contexts=replay_docs,
    )
    report = score_e2e_outputs(
        outputs,
        judge_model=args.judge_model,
        checkpoint_path=cp_path,
    )
    report["reproducibility"] = {
        "git_state": git_state,
        "dataset_hashes": dataset_hashes,
        "model_provenance": model_provenance,
        "generation_settings": generation_settings,
        "replay": replay_meta,
        "package_versions": package_versions,
        "random_seed": args.random_seed,
        "seed_status": seed_status,
        "langsmith_enabled": bool(args.enable_langsmith),
    }
    json_path = out_dir / f"ibm_e2e_eval_{args.split}.json"
    md_path = out_dir / f"ibm_e2e_eval_{args.split}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_e2e_markdown(report), encoding="utf-8")

    if args.experiment_id:
        exp_dir = write_experiment_bundle(
            args.experiment_id,
            config={
                "split": args.split,
                "limit": args.limit,
                "judge_model": args.judge_model,
                "threshold": report["threshold"],
                "langsmith_enabled": bool(args.enable_langsmith),
                "random_seed": args.random_seed,
                "generation_settings": generation_settings,
                "replay": replay_meta,
            },
            metrics=report["summary"],
            per_question_rows=report["per_query"],
            error_analysis=report["error_analysis"],
            dataset_hashes=dataset_hashes,
            model_provenance=model_provenance,
            package_versions=package_versions,
            git_state=git_state,
            seed_status=seed_status,
            random_seed=args.random_seed,
        )
        print(f"Saved experiment bundle: {exp_dir}")

    print(render_e2e_markdown(report))
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
