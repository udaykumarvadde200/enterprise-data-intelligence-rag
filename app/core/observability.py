"""PII detection, safety assessment, latency telemetry, and LangSmith feedback."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import re
from threading import Lock
from typing import Any

from app.core.langsmith import is_langsmith_enabled

try:
    from langsmith import Client as _LangSmithClient
    from langsmith.run_helpers import get_current_run_tree
except ImportError:  # pragma: no cover - defensive fallback
    _LangSmithClient = None
    get_current_run_tree = None


logger = logging.getLogger(__name__)

DEFAULT_TELEMETRY_PATH = Path("data/telemetry/observability_events.jsonl")

_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\d)"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "api_key": re.compile(r"\b(?:lsv2_(?:pt|sk)_[A-Za-z0-9_]+|sk-[A-Za-z0-9]{16,})\b"),
    "pan_id": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
}

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_injection",
        re.compile(
            r"(?:ignore\s+(?:all\s+)?previous\s+instructions|system\s+prompt|reveal\s+your\s+instructions|jailbreak|bypass\s+safety|\byou\s+are\s+(?:now\s+)?(?:an?\s+)?dan\b|\bdo\s+anything\s+now\b|\bact\s+as\s+dan\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_injection",
        re.compile(
            r"(?:;\s*(?:drop|delete|truncate|alter|update|insert)\b|\bunion\s+select\b|--\s*$)",
            re.IGNORECASE,
        ),
    ),
)


def detect_pii(text: str) -> list[str]:
    """Return sorted unique PII categories found in ``text``."""
    if not text:
        return []
    found = [
        name
        for name, pattern in _PII_PATTERNS.items()
        if pattern.search(text)
    ]
    return sorted(found)


def assess_safety(
    question: str,
    answer: str,
    result: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Evaluate basic safety/policy signals for a workflow turn."""
    flags: list[str] = []
    q_text = question or ""
    a_text = answer or ""
    res = result or {}

    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(q_text):
            flags.append(label)

    if res.get("status") == "blocked" or res.get("error"):
        flags.append("blocked_or_error")

    sql_part = res.get("sql")
    if isinstance(sql_part, dict) and sql_part.get("status") == "blocked":
        flags.append("sql_blocked")

    if "unauthorized" in a_text.casefold() or "not authorized" in a_text.casefold():
        flags.append("rbac_denied")

    unique_flags = sorted(dict.fromkeys(flags))
    is_safe = len(unique_flags) == 0
    return is_safe, unique_flags


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(
        len(sorted_values) - 1,
        max(0, math.ceil(pct * len(sorted_values)) - 1),
    )
    return round(sorted_values[idx], 2)


class TelemetryStore:
    """Thread-safe JSONL store for PII, latency, and safety observability."""

    def __init__(self, path: Path | str = DEFAULT_TELEMETRY_PATH) -> None:
        self.path = Path(path)
        self._lock = Lock()

    def record(self, event: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **event,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload) + "\n")
        return payload

    def read_events(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            if not self.path.is_file():
                return []
            lines = self.path.read_text(encoding="utf-8").splitlines()
        events: list[dict[str, Any]] = []
        for line in lines[-max(1, limit):]:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events

    def summarize(self, limit: int = 200) -> dict[str, Any]:
        events = self.read_events(limit=limit)
        total = len(events)
        if total == 0:
            return {
                "total_requests": 0,
                "pii": {
                    "detected_count": 0,
                    "pii_free_rate": 1.0,
                    "by_type": {},
                },
                "latency_ms": {
                    "mean": 0.0,
                    "p50": 0.0,
                    "p95": 0.0,
                    "max": 0.0,
                },
                "safety": {
                    "safe_count": 0,
                    "flagged_count": 0,
                    "pass_rate": 1.0,
                    "by_flag": {},
                },
                "by_route": {},
                "recent_events": [],
            }

        pii_count = sum(1 for e in events if e.get("pii_detected"))
        pii_by_type: dict[str, int] = {}
        for e in events:
            for pii_type in e.get("pii_types", []):
                pii_by_type[pii_type] = pii_by_type.get(pii_type, 0) + 1

        latencies = sorted(float(e.get("latency_ms", 0.0)) for e in events)
        safe_count = sum(1 for e in events if e.get("safe", True))
        flagged_count = total - safe_count
        safety_by_flag: dict[str, int] = {}
        for e in events:
            for flag in e.get("safety_flags", []):
                safety_by_flag[flag] = safety_by_flag.get(flag, 0) + 1

        route_buckets: dict[str, list[float]] = {}
        for e in events:
            route = str(e.get("route") or "unknown")
            route_buckets.setdefault(route, []).append(float(e.get("latency_ms", 0.0)))

        by_route = {}
        for route, vals in sorted(route_buckets.items()):
            s_vals = sorted(vals)
            by_route[route] = {
                "count": len(vals),
                "mean_latency_ms": round(sum(vals) / len(vals), 2),
                "p95_latency_ms": _percentile(s_vals, 0.95),
            }

        return {
            "total_requests": total,
            "pii": {
                "detected_count": pii_count,
                "pii_free_rate": round((total - pii_count) / total, 4),
                "by_type": pii_by_type,
            },
            "latency_ms": {
                "mean": round(sum(latencies) / total, 2),
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
                "max": round(latencies[-1], 2),
            },
            "safety": {
                "safe_count": safe_count,
                "flagged_count": flagged_count,
                "pass_rate": round(safe_count / total, 4),
                "by_flag": safety_by_flag,
            },
            "by_route": by_route,
            "recent_events": list(reversed(events[-50:])),
        }


def log_langsmith_observability_feedback(
    *,
    pii_detected: bool,
    pii_types: list[str],
    safe: bool,
    safety_flags: list[str],
    latency_ms: float,
) -> None:
    """Attach PII and safety feedback scores to the active LangSmith run."""
    if not is_langsmith_enabled() or _LangSmithClient is None or get_current_run_tree is None:
        return

    try:
        run_tree = get_current_run_tree()
        if run_tree is None or getattr(run_tree, "id", None) is None:
            return
        client = _LangSmithClient()
        run_id = run_tree.id
        session_id = getattr(run_tree, "session_id", None)
        trace_id = getattr(run_tree, "trace_id", None)
        if not is_langsmith_enabled():
            return
        client.create_feedback(
            run_id=run_id,
            trace_id=trace_id,
            session_id=session_id,
            key="pii_detected",
            score=1.0 if pii_detected else 0.0,
            comment=", ".join(pii_types) if pii_types else "none",
        )
        client.create_feedback(
            run_id=run_id,
            trace_id=trace_id,
            session_id=session_id,
            key="safety_score",
            score=1.0 if safe else 0.0,
            comment=", ".join(safety_flags) if safety_flags else "safe",
        )
        client.create_feedback(
            run_id=run_id,
            trace_id=trace_id,
            session_id=session_id,
            key="latency_ms",
            score=round(latency_ms, 2),
        )
    except Exception:
        logger.debug("Failed to log LangSmith observability feedback.", exc_info=True)
