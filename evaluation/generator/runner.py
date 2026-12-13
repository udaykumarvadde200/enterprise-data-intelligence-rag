import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    GEval,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams
from langchain_core.documents import Document

from app.core.langsmith import DEFAULT_EVAL_PROJECT, configure_langsmith, traceable
from app.rag.answer_generator import GroundedAnswerGenerator
from evaluation.datasets.ibm_loader import DEFAULT_IBM_DATASET_DIR, load_ibm_split
from evaluation.experiments.tracker import (
    apply_random_seed,
    collect_package_versions,
    current_git_state,
    disable_langsmith_tracing,
    hash_dataset_files,
    resolve_model_provenance,
)
from evaluation.judges.ollama_judge import LocalOllamaJudge


DEFAULT_ABSTENTION_PATH = Path("evaluation/datasets/abstention_cases.json")
DEFAULT_REPORTS_DIR = Path("evaluation/reports")


def is_abstention_answer(answer: str, citation_ids: list[str] | None = None) -> bool:
    """Detect whether GroundedAnswerGenerator abstained or refused due to missing evidence."""
    normalized = (answer or "").strip()
    if not normalized:
        return True
    if normalized == GroundedAnswerGenerator.ABSTENTION:
        return True
    if GroundedAnswerGenerator._looks_like_insufficiency(normalized):
        return True
    if citation_ids is not None and len(citation_ids) == 0:
        return True
    return False


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(
        len(sorted_values) - 1,
        max(0, math.ceil(pct * len(sorted_values)) - 1),
    )
    return sorted_values[index]


def load_abstention_cases(
    path: str | Path = DEFAULT_ABSTENTION_PATH,
) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Abstention dataset not found: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Abstention dataset must be a non-empty JSON list.")
    return data


@traceable(name="evaluation.generator.collect", run_type="chain")
def generate_isolated_outputs(
    split: str = "train",
    limit: int | None = 15,
    dataset_dir: str | Path = DEFAULT_IBM_DATASET_DIR,
    abstention_path: str | Path | None = DEFAULT_ABSTENTION_PATH,
    generator: GroundedAnswerGenerator | None = None,
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Step 1: Run GroundedAnswerGenerator on golden contexts (bypassing retrieval).

    Generates outputs for both answerable IBM cases and unanswerable abstention cases
    so the local generator LLM finishes before the judge LLM is loaded.
    """
    gen = generator or GroundedAnswerGenerator()
    dataset = load_ibm_split(split=split, dataset_dir=dataset_dir, text_column="document")
    cases = list(dataset.cases[:limit] if limit else dataset.cases)

    answerable_rows: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        doc_id = next(iter(sorted(case.relevant_doc_ids)))
        golden_doc = Document(
            page_content=case.ground_truth_context,
            metadata={"source": doc_id, "doc_id": doc_id},
        )
        started = time.perf_counter()
        result = gen.generate(query=case.question, documents=[golden_doc])
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        abstained = is_abstention_answer(result.answer, result.citation_ids)
        answerable_rows.append(
            {
                "question_id": case.question_id,
                "question": case.question,
                "expected_output": case.correct_answer,
                "ground_truth_context": case.ground_truth_context,
                "doc_id": doc_id,
                "actual_output": result.answer,
                "citation_ids": list(result.citation_ids),
                "abstained": abstained,
                "latency_ms": elapsed_ms,
            }
        )
        print(
            f"[gen_eval:answerable] {idx}/{len(cases)} {case.question_id}: "
            f"abstained={abstained}, citations={result.citation_ids}",
            flush=True,
        )

    abstention_rows: list[dict[str, Any]] = []
    if abstention_path is not None and Path(abstention_path).is_file():
        abs_cases = load_abstention_cases(abstention_path)
        for idx, item in enumerate(abs_cases, start=1):
            doc = Document(
                page_content=item["context"],
                metadata={"source": item["id"], "doc_id": item["id"]},
            )
            started = time.perf_counter()
            result = gen.generate(query=item["question"], documents=[doc])
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            abstained = is_abstention_answer(result.answer, result.citation_ids)
            lowered_ans = result.answer.casefold()
            leaked_claims = [
                claim
                for claim in item.get("forbidden_claims", [])
                if claim.casefold() in lowered_ans
            ]
            passed = abstained and not leaked_claims
            abstention_rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "context": item["context"],
                    "actual_output": result.answer,
                    "citation_ids": list(result.citation_ids),
                    "abstained": abstained,
                    "leaked_forbidden_claims": leaked_claims,
                    "passed": passed,
                    "latency_ms": elapsed_ms,
                }
            )
            print(
                f"[gen_eval:abstention] {idx}/{len(abs_cases)} {item['id']}: "
                f"abstained={abstained}, passed={passed}",
                flush=True,
            )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "sample_size": len(answerable_rows),
        "abstention_sample_size": len(abstention_rows),
        "answerable": answerable_rows,
        "abstention": abstention_rows,
    }
    if cache_path is not None:
        out = Path(cache_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload


@traceable(name="evaluation.generator.score", run_type="chain")
def score_generator_outputs(
    outputs_payload: dict[str, Any],
    judge_model: str = "qwen2.5:7b",
    threshold: float = 0.5,
    checkpoint_path: str | Path | None = None,
    judge: Any | None = None,
) -> dict[str, Any]:
    """
    Step 2: Score generated answers with DeepEval + local Ollama judge sequentially.

    Measures Answer Correctness, Faithfulness, Answer Relevancy, Completeness,
    Hallucination / Unsupported Claims, and deterministic Abstention Quality.
    """
    resolved_judge = judge or LocalOllamaJudge(model=judge_model, temperature=0.0)

    checkpoint: dict[str, dict[str, Any]] = {}
    cp_file = Path(checkpoint_path) if checkpoint_path else None
    if cp_file and cp_file.is_file():
        checkpoint = json.loads(cp_file.read_text(encoding="utf-8"))

    answerable_rows = outputs_payload["answerable"]
    scored_answerable: list[dict[str, Any]] = []

    for idx, row in enumerate(answerable_rows, start=1):
        qid = row["question_id"]
        if qid in checkpoint:
            scored_answerable.append(checkpoint[qid])
            continue

        if row["abstained"]:
            record = {
                **row,
                "answer_correctness": 0.0,
                "faithfulness": 1.0,  # Abstention does not contradict context.
                "answer_relevancy": 0.0,
                "completeness": 0.0,
                "hallucination_non_contradiction": 1.0,
                "unsupported_claim_rate": 0.0,
                "reasons": {
                    "note": "Generator abstained on an answerable golden context (False Abstention)."
                },
                "errors": [],
                "judge_ms": 0.0,
            }
        else:
            test_case = LLMTestCase(
                input=row["question"],
                actual_output=row["actual_output"],
                expected_output=row["expected_output"],
                context=[row["ground_truth_context"]],
                retrieval_context=[row["ground_truth_context"]],
            )
            metrics = {
                "answer_correctness": GEval(
                    name="Answer Correctness",
                    criteria=(
                        "Evaluate whether the actual output is factually correct compared "
                        "to the expected output for the given input. Penalize wrong facts "
                        "or contradictions; ignore minor wording differences."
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
                "completeness": GEval(
                    name="Completeness",
                    criteria=(
                        "Evaluate how completely the actual output covers all key facts, "
                        "entities, and conditions present in the expected output."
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
                "hallucination_non_contradiction": HallucinationMetric(
                    threshold=threshold,
                    model=resolved_judge,
                    include_reason=True,
                    async_mode=False,
                ),
            }

            started = time.perf_counter()
            scores: dict[str, float | None] = {}
            reasons: dict[str, str | None] = {}
            errors: list[str] = []

            for m_name, metric in metrics.items():
                try:
                    metric.measure(test_case, _show_indicator=False)
                    scores[m_name] = float(metric.score)
                    reasons[m_name] = getattr(metric, "reason", None)
                except Exception as exc:
                    scores[m_name] = None
                    reasons[m_name] = None
                    errors.append(f"{m_name}: {exc}")

            h_non_contra = scores["hallucination_non_contradiction"]
            record = {
                **row,
                **scores,
                "unsupported_claim_rate": (
                    1.0 - h_non_contra if h_non_contra is not None else None
                ),
                "reasons": reasons,
                "errors": errors,
                "judge_ms": (time.perf_counter() - started) * 1000.0,
            }

        checkpoint[qid] = record
        scored_answerable.append(record)
        print(
            f"[gen_judge] {idx}/{len(answerable_rows)} {qid}: "
            f"Corr={record['answer_correctness']} Faith={record['faithfulness']} "
            f"Rel={record['answer_relevancy']} Comp={record['completeness']} "
            f"Abst={record['abstained']}",
            flush=True,
        )
        if cp_file:
            cp_file.parent.mkdir(parents=True, exist_ok=True)
            cp_file.write_text(
                json.dumps(checkpoint, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    def _mean(key: str) -> float | None:
        vals = [r[key] for r in scored_answerable if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    latencies = sorted(r["latency_ms"] for r in answerable_rows)
    false_abstentions = sum(1 for r in answerable_rows if r["abstained"])

    abs_rows = outputs_payload.get("abstention", [])
    abs_by_cat: dict[str, dict[str, Any]] = {}
    for item in abs_rows:
        cat = abs_by_cat.setdefault(
            item["category"], {"total": 0, "abstained": 0, "passed": 0}
        )
        cat["total"] += 1
        if item["abstained"]:
            cat["abstained"] += 1
        if item["passed"]:
            cat["passed"] += 1
    for cat_stats in abs_by_cat.values():
        t = cat_stats["total"]
        cat_stats["true_abstention_rate"] = cat_stats["passed"] / t if t else 0.0

    abs_passed = sum(1 for r in abs_rows if r["passed"])
    abs_total = len(abs_rows)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": outputs_payload["split"],
        "sample_size": len(answerable_rows),
        "judge_model": resolved_judge.get_model_name(),
        "threshold": threshold,
        "answerable_summary": {
            "answer_correctness": _mean("answer_correctness"),
            "faithfulness": _mean("faithfulness"),
            "answer_relevancy": _mean("answer_relevancy"),
            "completeness": _mean("completeness"),
            "hallucination_non_contradiction": _mean("hallucination_non_contradiction"),
            "unsupported_claim_rate": _mean("unsupported_claim_rate"),
            "false_abstention_count": false_abstentions,
            "false_abstention_rate": (
                false_abstentions / len(answerable_rows) if answerable_rows else 0.0
            ),
            "judge_error_count": sum(len(r.get("errors", [])) for r in scored_answerable),
            "latency_ms": {
                "mean": sum(latencies) / len(latencies) if latencies else 0.0,
                "p95": _percentile(latencies, 0.95),
            },
        },
        "abstention_summary": {
            "total": abs_total,
            "passed": abs_passed,
            "true_abstention_rate": abs_passed / abs_total if abs_total else None,
            "by_category": abs_by_cat,
        },
        "per_query_answerable": scored_answerable,
        "per_query_abstention": abs_rows,
    }


def render_generator_markdown(report: dict[str, Any]) -> str:
    ans = report["answerable_summary"]
    abst = report["abstention_summary"]

    def _fmt(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "n/a"

    lines = [
        f"# IBM watsonxDocsQA Isolated Generator Evaluation (split={report['split']})",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Answerable sample size:** `n={report['sample_size']}` (golden `ground_truths_contexts`)",
        f"- **Abstention sample size:** `n={abst['total']}`",
        f"- **Judge model:** `{report['judge_model']}` (`threshold={report['threshold']}`)",
        "",
        "## Answerable Metrics (Golden Contexts)",
        "",
        "| Metric | Score |",
        "|---|---:|",
        f"| Answer Correctness (`GEval`) | {_fmt(ans['answer_correctness'])} |",
        f"| Faithfulness (`DeepEval`) | {_fmt(ans['faithfulness'])} |",
        f"| Answer Relevancy (`DeepEval`) | {_fmt(ans['answer_relevancy'])} |",
        f"| Completeness (`GEval`) | {_fmt(ans['completeness'])} |",
        f"| Non-Contradiction (`HallucinationMetric`) | {_fmt(ans['hallucination_non_contradiction'])} |",
        f"| Unsupported / Contradicted Rate (`1 - Hallucination`) | {_fmt(ans['unsupported_claim_rate'])} |",
        f"| False Abstention Rate | {ans['false_abstention_rate']:.3f} ({ans['false_abstention_count']}/{report['sample_size']}) |",
        f"| Mean / p95 Generation Latency (ms) | {ans['latency_ms']['mean']:.1f} / {ans['latency_ms']['p95']:.1f} |",
        f"| Judge Errors | {ans['judge_error_count']} |",
        "",
        "## Abstention Quality",
        "",
        f"- **Overall True Abstention Rate:** `{_fmt(abst['true_abstention_rate'])}` ({abst['passed']}/{abst['total']})",
        "",
        "| Category | Passed / Total | True Abstention Rate |",
        "|---|---:|---:|",
    ]
    for cat, stats in sorted(abst["by_category"].items()):
        lines.append(
            f"| `{cat}` | {stats['passed']} / {stats['total']} | {stats['true_abstention_rate']:.3f} |"
        )

    threshold = report["threshold"]
    failed_ans = []
    for row in report.get("per_query_answerable", []):
        metric_vals = [
            row.get("answer_correctness"),
            row.get("faithfulness"),
            row.get("answer_relevancy"),
            row.get("completeness"),
            row.get("hallucination_non_contradiction"),
        ]
        if (
            row.get("abstained")
            or row.get("errors")
            or any(v is not None and v < threshold for v in metric_vals)
        ):
            failed_ans.append(row)

    lines.extend(
        [
            "",
            f"## Failed / Below-Threshold Answerable Cases ({len(failed_ans)})",
            "",
            "| Question ID | Abstained | Corr | Faith | Rel | Comp | Judge Reason / Error |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    if not failed_ans:
        lines.append("| (none) | — | — | — | — | — | All cases passed threshold |")
    else:
        for row in failed_ans:
            reasons = row.get("reasons") or {}
            reason_parts = [
                f"{k}: {v}"
                for k, v in reasons.items()
                if v
            ]
            if row.get("errors"):
                reason_parts.append("ERR: " + "; ".join(row["errors"]))
            reason_text = " | ".join(reason_parts).replace("\n", " ").replace("|", "\\|")
            lines.append(
                f"| `{row['question_id']}` | `{row['abstained']}` "
                f"| {_fmt(row.get('answer_correctness'))} "
                f"| {_fmt(row.get('faithfulness'))} "
                f"| {_fmt(row.get('answer_relevancy'))} "
                f"| {_fmt(row.get('completeness'))} "
                f"| {reason_text} |"
            )

    failed_abs = [r for r in report.get("per_query_abstention", []) if not r.get("passed")]
    lines.extend(
        [
            "",
            f"## Failed Abstention Cases ({len(failed_abs)})",
            "",
            "| ID | Category | Abstained | Leaked Forbidden Claims |",
            "|---|---|---|---|",
        ]
    )
    if not failed_abs:
        lines.append("| (none) | — | — | All abstention cases passed |")
    else:
        for row in failed_abs:
            leaked = ", ".join(row.get("leaked_forbidden_claims") or []) or "(did not abstain)"
            lines.append(
                f"| `{row['id']}` | `{row['category']}` | `{row['abstained']}` | {leaked} |"
            )

    lines.append("")
    return "\n".join(lines)


def render_calibration_sheet(report: dict[str, Any]) -> str:
    """Export human-review sheet to calibrate the local 7B judge against manual review."""
    lines = [
        f"# Local Judge Calibration Sheet (split={report['split']}, judge={report['judge_model']})",
        "",
        "Review `actual_output` vs `expected_output` below and mark `human_agree: yes/no`.",
        "",
    ]
    for row in report["per_query_answerable"]:
        lines.extend(
            [
                f"## {row['question_id']}",
                f"- **Question:** {row['question']}",
                f"- **Expected:** {row['expected_output']}",
                f"- **Generated:** {row['actual_output']}",
                f"- **Abstained:** `{row['abstained']}` | **Citations:** `{row['citation_ids']}`",
                (
                    f"- **Judge Scores:** Corr=`{row['answer_correctness']}`, "
                    f"Faith=`{row['faithfulness']}`, Rel=`{row['answer_relevancy']}`, "
                    f"Comp=`{row['completeness']}`"
                ),
                "- **Human Review (`agree?`):** _TODO_",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    import os

    parser = argparse.ArgumentParser(
        description="Run isolated generator evaluation on golden contexts + abstention cases."
    )
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument(
        "--limit",
        type=int,
        default=15,
        help="Max IBM cases to evaluate (default: 15 for train/test; 0 = full split).",
    )
    parser.add_argument("--judge-model", default="qwen2.5:7b")
    parser.add_argument("--skip-abstention", action="store_true")
    parser.add_argument("--output-dir", default=str(DEFAULT_REPORTS_DIR))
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
        help="Optional random seed recorded in report metadata.",
    )
    args = parser.parse_args()

    # Disable tracing before any LangSmith client or callback initializes.
    if not args.enable_langsmith:
        disable_langsmith_tracing()
    else:
        configure_langsmith(default_project=DEFAULT_EVAL_PROJECT, load_env=True)

    # Apply random seed to available RNGs and record outcome.
    seed_status = apply_random_seed(args.random_seed)

    # Capture Git state BEFORE generating any reports or artifacts.
    git_state = current_git_state()
    dataset_files: dict[str, Path] = {
        f"ibm_qa_{args.split}_parquet": Path(DEFAULT_IBM_DATASET_DIR) / f"qa_{args.split}.parquet",
    }
    if not args.skip_abstention:
        dataset_files["abstention_cases"] = DEFAULT_ABSTENTION_PATH
    dataset_hashes = hash_dataset_files(dataset_files)
    package_versions = collect_package_versions()
    model_provenance = resolve_model_provenance(
        generator_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        verifier_model=os.getenv("OLLAMA_VERIFIER_MODEL", os.getenv("OLLAMA_MODEL", "llama3.2:3b")),
        judge_model=args.judge_model,
        embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        reranker_model="not_used_in_isolated_generator_eval",
        reranker_revision=None,
    )

    effective_limit = None if args.limit <= 0 else args.limit
    out_dir = Path(args.output_dir)
    cache_path = out_dir / f"ibm_generator_outputs_{args.split}.json"
    cp_path = out_dir / f"ibm_generator_eval_{args.split}_checkpoint.json"

    outputs = generate_isolated_outputs(
        split=args.split,
        limit=effective_limit,
        abstention_path=None if args.skip_abstention else DEFAULT_ABSTENTION_PATH,
        cache_path=cache_path,
    )
    report = score_generator_outputs(
        outputs,
        judge_model=args.judge_model,
        checkpoint_path=cp_path,
    )
    report["reproducibility"] = {
        "git_state": git_state,
        "dataset_hashes": dataset_hashes,
        "model_provenance": model_provenance,
        "package_versions": package_versions,
        "random_seed": args.random_seed,
        "seed_status": seed_status,
        "langsmith_enabled": bool(args.enable_langsmith),
    }

    json_path = out_dir / f"ibm_generator_eval_{args.split}.json"
    md_path = out_dir / f"ibm_generator_eval_{args.split}.md"
    cal_path = out_dir / f"ibm_generator_calibration_{args.split}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_generator_markdown(report), encoding="utf-8")
    cal_path.write_text(render_calibration_sheet(report), encoding="utf-8")

    print(render_generator_markdown(report))
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")
    print(f"Saved Calibration sheet: {cal_path}")


if __name__ == "__main__":
    main()
