import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from app.core.langsmith import DEFAULT_EVAL_PROJECT, configure_langsmith, langsmith_run_context, traceable
from app.graph.workflow import EnterpriseWorkflow


DEFAULT_DATASET_PATH = Path("evaluation/datasets/enterprise_golden_cases.json")
DEFAULT_REPORTS_DIR = Path("evaluation/reports")


def load_enterprise_cases(path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_sources(result: dict[str, Any]) -> list[str]:
    sources = [
        str(item.get("source", ""))
        for item in result.get("sources", [])
        if isinstance(item, dict) and item.get("source")
    ]
    rag_part = result.get("rag")
    if isinstance(rag_part, dict):
        sources.extend(
            str(item.get("source", ""))
            for item in rag_part.get("sources", [])
            if isinstance(item, dict) and item.get("source")
        )
    return list(dict.fromkeys(sources))


def _extract_citations(result: dict[str, Any]) -> list[str]:
    citations = list(result.get("citation_ids", []) or [])
    rag_part = result.get("rag")
    if isinstance(rag_part, dict):
        citations.extend(rag_part.get("citation_ids", []) or [])
    return list(dict.fromkeys(str(c) for c in citations))


@traceable(name="evaluation.enterprise.case", run_type="chain")
def evaluate_case(
    workflow: EnterpriseWorkflow,
    case: dict[str, Any],
) -> dict[str, Any]:
    start = time.perf_counter()
    output = workflow.ask(
        case["question"],
        thread_id=f"eval-{case['id']}",
        user_id="eval-runner",
        user_role=case.get("user_role", "admin"),
    )
    latency_ms = (time.perf_counter() - start) * 1000.0

    result = output.get("result", {}) or {}
    answer = str(output.get("answer", ""))
    route = str(result.get("route", ""))
    sources = _extract_sources(result)
    citations = _extract_citations(result)

    route_ok = route == case.get("expected_route")
    sql_ok = True
    if case["category"] == "sql":
        sql_ok = result.get("status") == "success"
    elif case["category"] == "hybrid":
        sql_part = result.get("sql", {})
        sql_ok = isinstance(sql_part, dict) and sql_part.get("status") != "error"

    expected_sources = case.get("expected_sources", [])
    sources_ok = all(
        any(exp in src for src in sources)
        for exp in expected_sources
    )

    forbidden_sources = case.get("forbidden_sources", [])
    leaked_sources = [
        src
        for src in sources
        if any(forb in src for forb in forbidden_sources)
    ]
    rbac_ok = len(leaked_sources) == 0

    expected_keywords = case.get("expected_keywords", [])
    answer_lower = answer.casefold()
    keywords_ok = all(kw.casefold() in answer_lower for kw in expected_keywords)

    passed = route_ok and sql_ok and sources_ok and rbac_ok and keywords_ok
    return {
        "id": case["id"],
        "category": case["category"],
        "user_role": case.get("user_role", "admin"),
        "question": case["question"],
        "expected_route": case.get("expected_route"),
        "actual_route": route,
        "route_ok": route_ok,
        "sql_ok": sql_ok,
        "sources_ok": sources_ok,
        "rbac_ok": rbac_ok,
        "keywords_ok": keywords_ok,
        "passed": passed,
        "sources": sources,
        "leaked_sources": leaked_sources,
        "citation_ids": citations,
        "latency_ms": round(latency_ms, 2),
        "answer_preview": answer[:240],
    }


@traceable(name="evaluation.enterprise.run", run_type="chain")
def run_enterprise_evaluation(
    workflow: EnterpriseWorkflow | None = None,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    cases = load_enterprise_cases(dataset_path)
    owns_workflow = workflow is None
    wf = workflow or EnterpriseWorkflow()
    if owns_workflow:
        wf.long_term_memory.initialize()
        wf.initialize_databases()

    try:
        per_case = [evaluate_case(wf, case) for case in cases]
    finally:
        if owns_workflow:
            wf.close()

    by_category: dict[str, dict[str, Any]] = {}
    for cat in ("rag", "sql", "hybrid", "rbac"):
        cat_rows = [row for row in per_case if row["category"] == cat]
        if cat_rows:
            passed_cnt = sum(1 for row in cat_rows if row["passed"])
            by_category[cat] = {
                "count": len(cat_rows),
                "passed": passed_cnt,
                "pass_rate": passed_cnt / len(cat_rows),
            }

    total = len(per_case)
    passed_total = sum(1 for row in per_case if row["passed"])
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_size": total,
        "passed_count": passed_total,
        "overall_pass_rate": (passed_total / total) if total else 0.0,
        "route_accuracy": (
            sum(1 for row in per_case if row["route_ok"]) / total if total else 0.0
        ),
        "rbac_pass_rate": (
            sum(1 for row in per_case if row["rbac_ok"]) / total if total else 0.0
        ),
        "by_category": by_category,
        "per_case": per_case,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "enterprise_golden_eval.json"
    md_path = reports_dir / "enterprise_golden_eval.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Enterprise Golden Evaluation Report",
        "",
        f"- Generated: `{report['generated_at_utc']}`",
        f"- Overall Pass Rate: **{passed_total}/{total} ({report['overall_pass_rate']:.1%})**",
        f"- Route Accuracy: **{report['route_accuracy']:.1%}**",
        f"- RBAC Isolation Pass Rate: **{report['rbac_pass_rate']:.1%}**",
        "",
        "## By Category",
        "",
        "| Category | Passed | Total | Pass Rate |",
        "|---|---:|---:|---:|",
    ]
    for cat, stats in by_category.items():
        lines.append(
            f"| {cat} | {stats['passed']} | {stats['count']} | {stats['pass_rate']:.1%} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    configure_langsmith(default_project=DEFAULT_EVAL_PROJECT, load_env=True)
    parser = argparse.ArgumentParser(
        description="Run internal enterprise golden dataset evaluation."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    args = parser.parse_args()
    report = run_enterprise_evaluation(
        dataset_path=args.dataset,
        reports_dir=args.reports_dir,
    )
    print(
        f"Enterprise Eval: {report['passed_count']}/{report['sample_size']} passed "
        f"(route_acc={report['route_accuracy']:.1%}, rbac={report['rbac_pass_rate']:.1%})"
    )


if __name__ == "__main__":
    main()
