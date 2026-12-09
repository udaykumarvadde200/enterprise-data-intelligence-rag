import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from app.core.langsmith import DEFAULT_EVAL_PROJECT, configure_langsmith, traceable
from app.graph.workflow import EnterpriseWorkflow
from app.rag.agentic_rag import AgenticRAGService


DEFAULT_DATASET_PATH = Path("evaluation/datasets/agentic_reformulation_cases.json")
DEFAULT_REPORTS_DIR = Path("evaluation/reports")


def _run_mode(
    wf: EnterpriseWorkflow,
    cases: list[dict[str, Any]],
    *,
    enabled: bool,
) -> dict[str, Any]:
    wf._get_rag_service()
    wf._agentic_rag = AgenticRAGService(
        wf._rag_service,
        enabled=enabled,
        max_retries=1,
    )

    per_case: list[dict[str, Any]] = []
    for case in cases:
        t0 = time.perf_counter()
        res = wf._agentic_rag.ask(case["question"], user_role=case.get("user_role"))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        trace = wf._agentic_rag.last_trace.to_dict() if wf._agentic_rag.last_trace else {}
        sources = [str(s.get("source", "")) for s in res.sources]
        ans_lower = res.answer.casefold()
        src_ok = all(any(exp in s for s in sources) for exp in case.get("expected_sources", []))
        kw_ok = all(kw.casefold() in ans_lower for kw in case.get("expected_keywords", []))
        passed = src_ok and kw_ok and bool(res.citation_ids)
        per_case.append(
            {
                "id": case["id"],
                "passed": passed,
                "src_ok": src_ok,
                "kw_ok": kw_ok,
                "retried": bool(trace.get("retried", False)),
                "attempts": int(trace.get("attempts", 1)),
                "queries_tried": trace.get("queries_tried", []),
                "latency_ms": round(latency_ms, 2),
                "sources": sources,
                "answer_preview": res.answer[:200],
            }
        )

    total = len(per_case)
    passed_cnt = sum(1 for c in per_case if c["passed"])
    retried_cnt = sum(1 for c in per_case if c["retried"])
    recovered_cnt = sum(1 for c in per_case if c["retried"] and c["passed"])
    mean_latency = sum(c["latency_ms"] for c in per_case) / total if total else 0.0
    return {
        "enabled": enabled,
        "sample_size": total,
        "passed_count": passed_cnt,
        "pass_rate": (passed_cnt / total) if total else 0.0,
        "retried_count": retried_cnt,
        "retry_recovery_count": recovered_cnt,
        "mean_latency_ms": round(mean_latency, 2),
        "per_case": per_case,
    }


@traceable(name="evaluation.enterprise.agentic_ab", run_type="chain")
def run_agentic_ab(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    wf = EnterpriseWorkflow()
    wf.long_term_memory.initialize()
    wf.initialize_databases()
    try:
        baseline = _run_mode(wf, cases, enabled=False)
        agentic = _run_mode(wf, cases, enabled=True)
    finally:
        wf.close()

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_size": len(cases),
        "baseline_single_pass": baseline,
        "agentic_crag": agentic,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "agentic_ab_eval.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Agentic RAG A/B Evaluation",
        "",
        f"- Generated: `{report['generated_at_utc']}`",
        f"- Sample size: `{len(cases)}`",
        "",
        "| Mode | Passed | Pass Rate | Retries Triggered | Retry Recoveries | Mean Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Single-Pass (`AGENTIC_RAG_ENABLED=false`) | {baseline['passed_count']}/{baseline['sample_size']} | {baseline['pass_rate']:.1%} | 0 | 0 | {baseline['mean_latency_ms']} |",
        f"| Agentic CRAG (`AGENTIC_RAG_ENABLED=true`) | {agentic['passed_count']}/{agentic['sample_size']} | {agentic['pass_rate']:.1%} | {agentic['retried_count']} | {agentic['retry_recovery_count']} | {agentic['mean_latency_ms']} |",
    ]
    (reports_dir / "agentic_ab_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    configure_langsmith(default_project=DEFAULT_EVAL_PROJECT, load_env=True)
    parser = argparse.ArgumentParser(description="Run Agentic RAG A/B evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    args = parser.parse_args()
    report = run_agentic_ab(args.dataset, args.reports_dir)
    b = report["baseline_single_pass"]
    a = report["agentic_crag"]
    print(
        f"Baseline: {b['passed_count']}/{b['sample_size']} ({b['pass_rate']:.1%}, {b['mean_latency_ms']}ms) | "
        f"Agentic: {a['passed_count']}/{a['sample_size']} ({a['pass_rate']:.1%}, retries={a['retried_count']}, recovered={a['retry_recovery_count']}, {a['mean_latency_ms']}ms)"
    )


if __name__ == "__main__":
    main()
