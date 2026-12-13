"""Structured experiment artifact writer for reproducible RAG evaluations."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
from pathlib import Path
import subprocess
from typing import Any
from urllib import request as url_request


DEFAULT_EXPERIMENTS_DIR = Path("evaluation/experiments")
DEFAULT_TRACKED_PACKAGES = (
    "deepeval",
    "langchain",
    "langgraph",
    "chromadb",
    "sentence-transformers",
    "transformers",
    "torch",
    "sqlglot",
    "fastapi",
    "ollama",
)


def sha256_json(payload: Any) -> str:
    """Compute a stable SHA-256 hex digest for a JSON-serializable object."""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 hex digest for a file's raw bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_dataset_files(files: dict[str, str | Path]) -> dict[str, dict[str, str | None]]:
    """Hash the exact dataset files consumed by an evaluation run."""
    hashes: dict[str, dict[str, str | None]] = {}
    for label, raw_path in files.items():
        path = Path(raw_path)
        if path.is_file():
            hashes[label] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "error": None,
            }
        else:
            hashes[label] = {
                "path": str(path),
                "sha256": None,
                "error": f"file_not_found: {path}",
            }
    return hashes


def current_git_commit() -> str:
    """Return the current short Git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def current_git_state() -> dict[str, Any]:
    """
    Capture Git commit hash, dirty flag, and the COMPLETE list of modified/untracked files.

    Call this at the beginning of an evaluation run, before writing reports or artifacts.
    """
    commit = current_git_commit()
    try:
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        modified_files = [line for line in status_out.splitlines() if line.strip()]
        return {
            "git_commit": commit,
            "git_dirty": bool(modified_files),
            "git_modified_files": modified_files,
            "git_status_error": None,
        }
    except Exception as exc:
        return {
            "git_commit": commit,
            "git_dirty": None,
            "git_modified_files": [],
            "git_status_error": f"{type(exc).__name__}: {exc}",
        }


def collect_package_versions(
    packages: tuple[str, ...] = DEFAULT_TRACKED_PACKAGES,
) -> dict[str, str | None]:
    """Record installed versions of evaluation-relevant packages."""
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def fetch_ollama_model_digests(
    model_names: list[str],
    *,
    base_url: str | None = None,
    timeout_seconds: float = 2.0,
) -> dict[str, dict[str, str | None]]:
    """
    Query Ollama /api/tags for model digests without failing the run.

    Always returns an entry per requested model containing `digest` and `error`
    (set when Ollama is unreachable or the model tag is not listed).
    """
    resolved_url = (
        base_url
        or os.getenv("OLLAMA_HOST")
        or os.getenv("OLLAMA_BASE_URL")
        or "http://127.0.0.1:11434"
    ).rstrip("/")
    if not resolved_url.startswith(("http://", "https://")):
        resolved_url = f"http://{resolved_url}"

    tags_url = f"{resolved_url}/api/tags"
    try:
        with url_request.urlopen(tags_url, timeout=timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models") if isinstance(payload, dict) else None
        digest_by_name: dict[str, str] = {}
        if isinstance(models, list):
            for entry in models:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name") or entry.get("model")
                digest = entry.get("digest")
                if isinstance(name, str) and isinstance(digest, str):
                    digest_by_name[name] = digest
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        return {
            name: {"provider": "ollama", "model": name, "digest": None, "error": err}
            for name in model_names
        }

    result: dict[str, dict[str, str | None]] = {}
    for name in model_names:
        digest = digest_by_name.get(name) or digest_by_name.get(f"{name}:latest")
        result[name] = {
            "provider": "ollama",
            "model": name,
            "digest": digest,
            "error": None if digest else f"model_tag_not_found_in_ollama: {name}",
        }
    return result


def resolve_model_provenance(
    *,
    generator_model: str,
    verifier_model: str,
    judge_model: str,
    embedding_model: str,
    reranker_model: str,
    reranker_revision: str | None = None,
    ollama_base_url: str | None = None,
    ollama_timeout_seconds: float = 2.0,
) -> dict[str, dict[str, str | None]]:
    """Collect provenance for all evaluation model components (Ollama + HF)."""
    ollama_names = list(
        dict.fromkeys([generator_model, verifier_model, judge_model, embedding_model])
    )
    digests = fetch_ollama_model_digests(
        ollama_names,
        base_url=ollama_base_url,
        timeout_seconds=ollama_timeout_seconds,
    )
    return {
        "generator": digests[generator_model],
        "verifier": digests[verifier_model],
        "judge": digests[judge_model],
        "embedding": digests[embedding_model],
        "reranker": {
            "provider": "huggingface",
            "model": reranker_model,
            "revision": reranker_revision,
            "error": None if reranker_revision else "revision_not_pinned",
        },
    }


def disable_langsmith_tracing() -> None:
    """Disable optional LangSmith tracing before any tracing client initializes."""
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGCHAIN_TRACING"] = "false"


def apply_random_seed(seed: int | None) -> dict[str, Any]:
    """
    Apply random_seed across Python stdlib random, NumPy, and PyTorch when available.

    Returns a structured status record indicating which RNGs were seeded.
    """
    if seed is None:
        return {
            "seed": None,
            "applied": False,
            "targets": {},
            "note": "no_seed_provided",
        }

    import random as stdlib_random

    targets: dict[str, dict[str, Any]] = {}
    try:
        stdlib_random.seed(seed)
        targets["python_random"] = {"seeded": True, "error": None}
    except Exception as exc:
        targets["python_random"] = {"seeded": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
        targets["numpy"] = {"seeded": True, "error": None}
    except ModuleNotFoundError:
        targets["numpy"] = {"seeded": False, "error": "module_not_installed"}
    except Exception as exc:
        targets["numpy"] = {"seeded": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        targets["torch"] = {"seeded": True, "error": None}
    except ModuleNotFoundError:
        targets["torch"] = {"seeded": False, "error": "module_not_installed"}
    except Exception as exc:
        targets["torch"] = {"seeded": False, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "seed": seed,
        "applied": any(t["seeded"] for t in targets.values()),
        "targets": targets,
        "note": None,
    }


def resolve_hf_cached_revision(model_id: str) -> str | None:
    """
    Resolve the pinned snapshot commit hash for a Hugging Face model from the local cache.

    Checks `refs/main` first, then falls back to the single cached directory in `snapshots/`.
    """
    if not model_id or "/" not in model_id:
        return None
    cache_dir_name = f"models--{model_id.replace('/', '--')}"
    hub_candidates = [Path.home() / ".cache" / "huggingface" / "hub"]
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        hub_candidates.insert(0, Path(hf_home) / "hub")

    for hub in hub_candidates:
        model_root = hub / cache_dir_name
        ref_main = model_root / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8").strip()
            if rev:
                return rev
        snapshots_dir = model_root / "snapshots"
        if snapshots_dir.is_dir():
            entries = sorted(p.name for p in snapshots_dir.iterdir() if p.is_dir())
            if len(entries) == 1:
                return entries[0]
    return None


def _to_simple_yaml(data: dict[str, Any], indent: int = 0) -> str:
    """Minimal YAML serializer for flat/nested dicts without extra dependencies."""
    lines: list[str] = []
    pad = "  " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            lines.append(_to_simple_yaml(value, indent + 1))
        else:
            lines.append(f"{pad}{key}: {json.dumps(value, ensure_ascii=False)}")
    return "\n".join(lines)


def write_experiment_bundle(
    experiment_id: str,
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    per_question_rows: list[dict[str, Any]],
    error_analysis: list[dict[str, Any]],
    dataset_hashes: dict[str, Any] | None = None,
    model_provenance: dict[str, Any] | None = None,
    package_versions: dict[str, str | None] | None = None,
    git_state: dict[str, Any] | None = None,
    seed_status: dict[str, Any] | None = None,
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
    random_seed: int | None = None,
    allow_overwrite: bool = False,
) -> Path:
    """
    Write a reproducible experiment directory:
      evaluation/experiments/<experiment_id>/
        config.yaml
        manifest.json
        metrics.json
        per_question_results.jsonl
        error_analysis.json
    """
    exp_dir = Path(experiments_dir) / experiment_id
    if exp_dir.exists() and any(exp_dir.iterdir()) and not allow_overwrite:
        raise FileExistsError(
            f"Experiment directory already exists and is non-empty: {exp_dir}. "
            "Choose a new experiment_id to avoid overwriting historical artifacts."
        )
    exp_dir.mkdir(parents=True, exist_ok=True)

    resolved_git = git_state if git_state is not None else current_git_state()
    manifest = {
        "experiment_id": experiment_id,
        "git_commit": resolved_git.get("git_commit", "unknown"),
        "git_dirty": resolved_git.get("git_dirty"),
        "git_modified_files": list(resolved_git.get("git_modified_files") or []),
        "git_status_error": resolved_git.get("git_status_error"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sample_size": len(per_question_rows),
        "dataset_hashes": dataset_hashes if dataset_hashes is not None else {},
        "model_provenance": model_provenance if model_provenance is not None else {},
        "package_versions": (
            package_versions if package_versions is not None else collect_package_versions()
        ),
        "random_seed": random_seed,
        "seed_status": seed_status,
        "config_sha256": sha256_json(config),
        "outputs_sha256": sha256_json(per_question_rows),
    }

    (exp_dir / "config.yaml").write_text(_to_simple_yaml(config) + "\n", encoding="utf-8")
    (exp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    with (exp_dir / "per_question_results.jsonl").open("w", encoding="utf-8") as fh:
        for row in per_question_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    (exp_dir / "error_analysis.json").write_text(
        json.dumps(error_analysis, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return exp_dir


def render_comparison_markdown(
    title: str,
    comparison: dict[str, dict[str, Any]],
    *,
    baseline_id: str,
    improved_id: str,
) -> str:
    """Render a paired baseline-vs-improved comparison Markdown table."""
    lines = [
        f"# {title}",
        "",
        f"- **Baseline:** `{baseline_id}`",
        f"- **Improved:** `{improved_id}`",
        "",
        "| Metric | Baseline | Improved | Abs. Change | Rel. % | 95% Paired CI | n | Status |",
        "|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for metric, stats in comparison.items():
        if stats["baseline_mean"] is None:
            lines.append(f"| `{metric}` | n/a | n/a | n/a | n/a | n/a | 0 | insufficient_data |")
            continue
        rel = f"{stats['rel_pct']:+.1f}%" if stats["rel_pct"] is not None else "n/a"
        ci = f"[{stats['ci_low']:+.3f}, {stats['ci_high']:+.3f}]"
        lines.append(
            f"| `{metric}` | {stats['baseline_mean']:.3f} | {stats['improved_mean']:.3f} "
            f"| {stats['abs_diff']:+.3f} | {rel} | {ci} | {stats['sample_size']} "
            f"| `{stats['interpretation']}` |"
        )
    lines.append("")
    return "\n".join(lines)
