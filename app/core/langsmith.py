"""Shared LangSmith tracing configuration and helpers.

Supports both ``LANGSMITH_*`` and ``LANGCHAIN_*`` environment variables and
acts as a safe, zero-network no-op when tracing is disabled or no API key is
configured.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from typing import Any

from dotenv import load_dotenv

try:
    from langsmith import traceable as _ls_traceable
    from langsmith import tracing_context as _ls_tracing_context
except ImportError:  # pragma: no cover - defensive fallback
    _ls_traceable = None
    _ls_tracing_context = None


DEFAULT_APP_PROJECT = "enterprise-data-intelligence-rag"
DEFAULT_EVAL_PROJECT = "enterprise-rag-evals"
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUTHY_VALUES


def _first_non_empty(*names: str) -> str | None:
    for name in names:
        val = os.getenv(name, "").strip()
        if val:
            return val
    return None


def is_langsmith_enabled() -> bool:
    """Return True only when tracing is explicitly enabled and an API key exists."""
    tracing_flag = _first_non_empty("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")
    api_key = _first_non_empty("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
    return _is_truthy(tracing_flag) and bool(api_key)


def configure_langsmith(
    default_project: str | None = None,
    *,
    load_env: bool = False,
) -> bool:
    """Normalize LangSmith/LangChain tracing env vars and return enabled status."""
    if load_env:
        load_dotenv()

    if not is_langsmith_enabled():
        return False

    api_key = _first_non_empty("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY") or ""
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ.setdefault("LANGSMITH_API_KEY", api_key)
    os.environ.setdefault("LANGCHAIN_API_KEY", api_key)

    project = (
        _first_non_empty("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT")
        or default_project
        or DEFAULT_APP_PROJECT
    )
    os.environ.setdefault("LANGSMITH_PROJECT", project)
    os.environ.setdefault("LANGCHAIN_PROJECT", project)

    endpoint = _first_non_empty("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT")
    if endpoint:
        os.environ.setdefault("LANGSMITH_ENDPOINT", endpoint)
        os.environ.setdefault("LANGCHAIN_ENDPOINT", endpoint)

    return True


def traceable(*args: Any, **kwargs: Any) -> Any:
    """Wrap ``langsmith.traceable`` with a safe no-op fallback."""
    if _ls_traceable is not None:
        return _ls_traceable(*args, **kwargs)

    # Fallback when langsmith is unavailable or called as bare @traceable
    if args and callable(args[0]) and not kwargs:
        return args[0]

    def _decorator(fn: Any) -> Any:
        return fn

    return _decorator


@contextmanager
def langsmith_run_context(
    *,
    project_name: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    enabled: bool | None = None,
) -> Iterator[None]:
    """Enter a LangSmith ``tracing_context`` when tracing is active."""
    active = is_langsmith_enabled() if enabled is None else (enabled and is_langsmith_enabled())
    if not active or _ls_tracing_context is None:
        yield
        return

    resolved_project = (
        project_name
        or _first_non_empty("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT")
        or DEFAULT_APP_PROJECT
    )
    with _ls_tracing_context(
        enabled=True,
        project_name=resolved_project,
        tags=tags,
        metadata=metadata,
    ):
        yield
