import os

import pytest

from app.core.langsmith import (
    DEFAULT_APP_PROJECT,
    DEFAULT_EVAL_PROJECT,
    configure_langsmith,
    is_langsmith_enabled,
    langsmith_run_context,
    traceable,
)

_LANGSMITH_ENV_VARS = (
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_PROJECT",
    "LANGSMITH_ENDPOINT",
    "LANGCHAIN_ENDPOINT",
)


@pytest.fixture(autouse=True)
def _isolated_langsmith_env(monkeypatch):
    for var in _LANGSMITH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    yield
    for var in _LANGSMITH_ENV_VARS:
        os.environ.pop(var, None)


def test_langsmith_disabled_by_default_and_without_api_key(monkeypatch):
    assert is_langsmith_enabled() is False
    assert configure_langsmith() is False

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert is_langsmith_enabled() is False
    assert configure_langsmith() is False


def test_configure_langsmith_mirrors_langsmith_to_langchain(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test_key")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    enabled = configure_langsmith(default_project=DEFAULT_EVAL_PROJECT)
    assert enabled is True
    assert is_langsmith_enabled() is True
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGCHAIN_API_KEY"] == "lsv2_test_key"
    assert os.environ["LANGSMITH_PROJECT"] == DEFAULT_EVAL_PROJECT
    assert os.environ["LANGCHAIN_PROJECT"] == DEFAULT_EVAL_PROJECT
    assert os.environ["LANGCHAIN_ENDPOINT"] == "https://api.smith.langchain.com"


def test_configure_langsmith_mirrors_langchain_to_langsmith(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "1")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "lsv2_legacy_key")

    assert configure_langsmith() is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2_legacy_key"
    assert os.environ["LANGSMITH_PROJECT"] == DEFAULT_APP_PROJECT


def test_langsmith_run_context_noop_when_disabled():
    executed = False
    with langsmith_run_context(project_name=DEFAULT_EVAL_PROJECT, tags=["eval"]):
        executed = True
    assert executed is True


def test_traceable_preserves_function_return_value():
    @traceable(name="test.sample_fn", run_type="chain")
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5


def test_no_langsmith_network_calls_when_tracing_disabled(monkeypatch):
    import requests
    from app.core import observability

    calls: list[str] = []

    def fail_request(self, method, url, *args, **kwargs):
        calls.append(f"{method} {url}")
        raise AssertionError(f"Unexpected network call while tracing disabled: {method} {url}")

    monkeypatch.setattr(requests.Session, "request", fail_request)
    monkeypatch.setattr(
        observability,
        "_LangSmithClient",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Client should not be created")),
    )

    @traceable(name="test.offline_fn", run_type="chain")
    def run_offline(x: int) -> int:
        observability.log_langsmith_observability_feedback(
            pii_detected=False,
            pii_types=[],
            safe=True,
            safety_flags=[],
            latency_ms=10.0,
        )
        return x * 2

    with langsmith_run_context(project_name=DEFAULT_EVAL_PROJECT, tags=["offline"]):
        assert run_offline(7) == 14

    assert calls == []


def test_is_langsmith_enabled_reads_env_at_call_time(monkeypatch):
    assert is_langsmith_enabled() is False
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_runtime_key")
    assert is_langsmith_enabled() is True
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    assert is_langsmith_enabled() is False
