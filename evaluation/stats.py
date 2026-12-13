"""Statistical reporting helpers for reproducible RAG evaluation comparisons."""

from __future__ import annotations

import math
import random
from typing import Any


def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval (default 95%) for a proportion."""
    if total <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > total:
        raise ValueError("successes must be between 0 and total.")

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (
        z
        * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
        / denom
    )
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def paired_bootstrap_ci(
    baseline: list[float],
    improved: list[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compute paired bootstrap confidence interval for mean(improved - baseline).

    Returns exact delta, relative change (when baseline mean != 0), CI bounds,
    and whether the interval excludes zero (statistically distinguishable at
    the chosen alpha level).
    """
    if len(baseline) != len(improved):
        raise ValueError("baseline and improved must have equal length for paired comparison.")
    n = len(baseline)
    if n == 0:
        return {
            "sample_size": 0,
            "baseline_mean": None,
            "improved_mean": None,
            "abs_diff": None,
            "rel_pct": None,
            "ci_low": None,
            "ci_high": None,
            "significant": False,
            "interpretation": "insufficient_data",
        }

    base_mean = sum(baseline) / n
    imp_mean = sum(improved) / n
    diffs = [imp - base for base, imp in zip(baseline, improved)]
    abs_diff = sum(diffs) / n
    rel_pct = ((abs_diff / base_mean) * 100.0) if base_mean != 0.0 else None

    if n < 2:
        return {
            "sample_size": n,
            "baseline_mean": base_mean,
            "improved_mean": imp_mean,
            "abs_diff": abs_diff,
            "rel_pct": rel_pct,
            "ci_low": abs_diff,
            "ci_high": abs_diff,
            "significant": False,
            "interpretation": "inconclusive_small_sample",
        }

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()

    low_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    high_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    ci_low = boot_means[low_idx]
    ci_high = boot_means[high_idx]
    significant = (ci_low > 0.0) or (ci_high < 0.0)

    if not significant:
        interpretation = "inconclusive"
    elif ci_low > 0.0:
        interpretation = "improved"
    else:
        interpretation = "regressed"

    return {
        "sample_size": n,
        "baseline_mean": round(base_mean, 6),
        "improved_mean": round(imp_mean, 6),
        "abs_diff": round(abs_diff, 6),
        "rel_pct": round(rel_pct, 2) if rel_pct is not None else None,
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "significant": significant,
        "interpretation": interpretation,
    }


def compare_paired_by_id(
    baseline_rows: list[dict[str, Any]],
    improved_rows: list[dict[str, Any]],
    metric_keys: list[str],
    *,
    id_key: str = "question_id",
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Align baseline and improved per-question rows by ID and run paired bootstrap."""
    base_by_id = {str(r[id_key]): r for r in baseline_rows if id_key in r}
    imp_by_id = {str(r[id_key]): r for r in improved_rows if id_key in r}
    common_ids = sorted(set(base_by_id) & set(imp_by_id))

    results: dict[str, dict[str, Any]] = {}
    for key in metric_keys:
        b_vals: list[float] = []
        i_vals: list[float] = []
        for qid in common_ids:
            bv = base_by_id[qid].get(key)
            iv = imp_by_id[qid].get(key)
            if bv is None or iv is None:
                continue
            b_vals.append(float(bv))
            i_vals.append(float(iv))
        results[key] = paired_bootstrap_ci(
            b_vals,
            i_vals,
            n_resamples=n_resamples,
            seed=seed,
        )
    return results
