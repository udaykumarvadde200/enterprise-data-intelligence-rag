"""
Experiment B: Controlled verifier A/B comparison on identical frozen drafts and contexts.

Replays exact pre-generated `initial_draft` answers and ordered `retrieval_context`
chunks through production `GroundedAnswerGenerator` parsing, citation checks, and
`_verify_answer_detailed()` — changing ONLY the verifier model.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

from langchain_core.documents import Document

from app.llm.ollama_client import OllamaClient
from app.rag.answer_generator import GroundedAnswerGenerator
from evaluation.experiments.tracker import (
    apply_random_seed,
    collect_package_versions,
    current_git_state,
    disable_langsmith_tracing,
    fetch_ollama_model_digests,
    sha256_file,
    write_experiment_bundle,
)


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, math.ceil(pct * len(sorted_values)) - 1))
    return sorted_values[idx]


def load_frozen_draft_cases(
    path: str | Path,
    *,
    limit: int | None = None,
    question_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load frozen initial drafts + ordered retrieved contexts from .jsonl/.json."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Frozen cases file not found: {file_path}")

    if file_path.suffix.lower() == ".jsonl":
        raw_rows = [
            json.loads(line)
            for line in file_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        raw_rows = payload if isinstance(payload, list) else (payload.get("rows") or payload.get("per_query") or [])

    if not raw_rows:
        raise ValueError(f"Frozen cases file is empty: {file_path}")

    wanted = set(question_ids) if question_ids else None
    cases: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows, start=1):
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Row #{idx} missing valid 'question_id'.")
        if wanted is not None and qid not in wanted:
            continue

        trace = row.get("verification_trace") or {}
        draft = row.get("initial_draft")
        if not isinstance(draft, str):
            draft = trace.get("initial_draft")
        if not isinstance(draft, str):
            raise ValueError(f"Row {qid!r} missing 'initial_draft' (top-level or in verification_trace).")

        contexts = row.get("retrieval_context")
        doc_ids = row.get("retrieved_doc_ids")
        if not isinstance(contexts, list) or not isinstance(doc_ids, list) or not contexts:
            raise ValueError(f"Row {qid!r} missing non-empty 'retrieval_context'/'retrieved_doc_ids'.")
        if len(contexts) != len(doc_ids):
            raise ValueError(
                f"Row {qid!r} mismatched lengths: retrieval_context={len(contexts)} vs retrieved_doc_ids={len(doc_ids)}."
            )

        docs = [
            Document(
                page_content=text,
                metadata={"source": doc_id, "doc_id": doc_id, "replay_rank": rank},
            )
            for rank, (text, doc_id) in enumerate(zip(contexts, doc_ids), start=1)
        ]
        cases.append(
            {
                "question_id": qid,
                "question": row.get("question", ""),
                "initial_draft": draft,
                "documents": docs,
            }
        )
        if limit is not None and limit > 0 and len(cases) >= limit:
            break

    if not cases:
        raise ValueError("No frozen cases matched the requested filter.")

    meta = {
        "source_path": str(file_path),
        "source_sha256": sha256_file(file_path),
        "case_count": len(cases),
    }
    return cases, meta


def run_verifier_comparison(
    cases: list[dict[str, Any]],
    verifiers: dict[str, Any],
) -> dict[str, Any]:
    """
    Run identical frozen drafts & contexts through each verifier client.

    Uses production GroundedAnswerGenerator methods verbatim so claim parsing,
    citation validation, and fail-closed verification match live behavior.
    """
    if len(verifiers) < 1:
        raise ValueError("At least one verifier must be supplied.")

    per_verifier_summary: dict[str, dict[str, Any]] = {}
    decisions_by_verifier: dict[str, dict[str, dict[str, Any]]] = {}

    for v_name, v_client in verifiers.items():
        gen = GroundedAnswerGenerator(llm=v_client, verifier=v_client)
        decisions: dict[str, dict[str, Any]] = {}
        latencies: list[float] = []
        accepted = 0
        no_valid_citations = 0
        det_failures = 0
        sem_failures = 0
        malformed_reasons = 0

        for case in cases:
            qid = case["question_id"]
            sources, context = gen._build_sources(case["documents"])
            valid_ids = {s["id"] for s in sources}
            sanitized, citation_ids = gen._sanitize_citations(case["initial_draft"], valid_ids)
            prepared = gen._attach_lead_in_citations(sanitized)

            t0 = time.perf_counter()
            if not citation_ids:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                no_valid_citations += 1
                det_failures += 1
                entry = {
                    "question_id": qid,
                    "supported": False,
                    "failed_claim": "",
                    "failed_reason": "no_valid_citations",
                    "reason_is_deterministic": True,
                    "malformed_reason": False,
                    "latency_ms": round(elapsed_ms, 2),
                    "claims": [],
                }
            else:
                ver_ctx = gen._context_for_citations(context, citation_ids)
                if not ver_ctx:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    det_failures += 1
                    entry = {
                        "question_id": qid,
                        "supported": False,
                        "failed_claim": "",
                        "failed_reason": "cited_evidence_not_found",
                        "reason_is_deterministic": True,
                        "malformed_reason": False,
                        "latency_ms": round(elapsed_ms, 2),
                        "claims": [],
                    }
                else:
                    ver = gen._verify_answer_detailed(prepared, ver_ctx)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    is_malformed = "malformed/incomplete rejection reason" in (ver.failed_reason or "")
                    if ver.supported:
                        accepted += 1
                    else:
                        if ver.reason_is_deterministic:
                            det_failures += 1
                        else:
                            sem_failures += 1
                        if is_malformed:
                            malformed_reasons += 1
                    entry = {
                        "question_id": qid,
                        "supported": ver.supported,
                        "failed_claim": ver.failed_claim,
                        "failed_reason": ver.failed_reason,
                        "reason_is_deterministic": ver.reason_is_deterministic,
                        "malformed_reason": is_malformed,
                        "latency_ms": round(elapsed_ms, 2),
                        "claims": [
                            {
                                "claim": c.claim,
                                "cited_ids": list(c.cited_ids),
                                "verdict": c.supported,
                                "reason": c.reason,
                                "reason_is_deterministic": c.reason_is_deterministic,
                            }
                            for c in ver.claims
                        ],
                    }
            latencies.append(entry["latency_ms"])
            decisions[qid] = entry

        n = len(cases)
        lat_sorted = sorted(latencies)
        decisions_by_verifier[v_name] = decisions
        per_verifier_summary[v_name] = {
            "sample_size": n,
            "accepted_count": accepted,
            "accepted_rate": round(accepted / n, 4),
            "rejected_count": n - accepted,
            "abstention_rate": round((n - accepted) / n, 4),
            "no_valid_citations_count": no_valid_citations,
            "deterministic_failure_count": det_failures,
            "semantic_failure_count": sem_failures,
            "malformed_reason_count": malformed_reasons,
            "latency_mean_ms": round(sum(latencies) / n, 2),
            "latency_p95_ms": round(_percentile(lat_sorted, 0.95), 2),
        }

    # Build paired disagreements across all verifiers.
    disagreements: list[dict[str, Any]] = []
    v_names = list(verifiers.keys())
    paired_rows: list[dict[str, Any]] = []
    for case in cases:
        qid = case["question_id"]
        verdicts = {v: decisions_by_verifier[v][qid]["supported"] for v in v_names}
        row = {
            "question_id": qid,
            "question": case["question"],
            "verdicts": verdicts,
            "details": {v: decisions_by_verifier[v][qid] for v in v_names},
        }
        paired_rows.append(row)
        if len(set(verdicts.values())) > 1:
            disagreements.append(row)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_size": len(cases),
        "verifiers": v_names,
        "summary": per_verifier_summary,
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "per_question": paired_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment B: compare verifier models on identical frozen drafts and contexts."
    )
    parser.add_argument("--frozen-cases", required=True, help="Path to frozen .jsonl/.json (e.g. exp_003 per_question_results.jsonl).")
    parser.add_argument("--verifiers", nargs="+", required=True, help="Two or more Ollama model tags to compare.")
    parser.add_argument("--limit", type=int, default=0, help="Max cases (0 = all).")
    parser.add_argument("--num-ctx", type=int, default=None)
    parser.add_argument("--request-timeout", type=float, default=None)
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()

    disable_langsmith_tracing()
    seed_status = apply_random_seed(args.random_seed)
    git_state = current_git_state()

    cases, source_meta = load_frozen_draft_cases(
        args.frozen_cases,
        limit=None if args.limit <= 0 else args.limit,
    )
    verifier_clients = {
        tag: OllamaClient(
            model=tag,
            temperature=0.0,
            response_format="json",
            num_ctx=args.num_ctx,
            timeout=args.request_timeout,
        )
        for tag in args.verifiers
    }
    report = run_verifier_comparison(cases, verifier_clients)
    digests = fetch_ollama_model_digests(list(verifier_clients.keys()))

    exp_dir = write_experiment_bundle(
        args.experiment_id,
        config={
            "experiment_type": "verifier_ab",
            "verifiers": list(verifier_clients.keys()),
            "num_ctx": args.num_ctx,
            "request_timeout": args.request_timeout,
            "frozen_source": source_meta,
            "random_seed": args.random_seed,
        },
        metrics=report["summary"],
        per_question_rows=report["per_question"],
        error_analysis=report["disagreements"],
        dataset_hashes={"frozen_cases": source_meta},
        model_provenance=digests,
        package_versions=collect_package_versions(),
        git_state=git_state,
        seed_status=seed_status,
        random_seed=args.random_seed,
    )
    print(f"Saved Experiment B bundle: {exp_dir}")
    print(json.dumps(report["summary"], indent=2))
    print(f"Disagreements: {report['disagreement_count']}/{report['sample_size']}")


if __name__ == "__main__":
    main()
