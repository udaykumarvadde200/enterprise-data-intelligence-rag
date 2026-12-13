import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from app.llm.groq_client import GroqClient
from app.llm.ollama_client import IncompleteGenerationError, OllamaClient
from app.rag.answer_generator import GroundedAnswerGenerator
from evaluation.end_to_end.runner import collect_e2e_outputs, load_replay_contexts
from evaluation.experiments.verifier_ab import load_frozen_draft_cases, run_verifier_comparison


def test_ollama_client_defaults_preserved_and_options_isolated():
    with patch("app.llm.ollama_client.ChatOllama") as mock_chat:
        default_client = OllamaClient()
        assert default_client.model == "llama3.2:3b"
        assert default_client.temperature == 0.0
        assert default_client.response_format is None
        assert default_client.num_predict is None
        assert default_client.num_ctx is None
        assert default_client.timeout is None
        mock_chat.assert_called_with(model="llama3.2:3b", temperature=0.0)

        gen = OllamaClient(
            model="qwen2.5:3b",
            temperature=0.0,
            num_predict=512,
            num_ctx=4096,
            timeout=30.0,
        )
        ver = OllamaClient(
            model="llama3.1:8b",
            temperature=0.0,
            response_format="json",
            num_ctx=4096,
            timeout=30.0,
        )
        assert gen.model == "qwen2.5:3b"
        assert ver.model == "llama3.1:8b"
        assert ver.response_format == "json"
        assert gen is not ver
        mock_chat.assert_any_call(
            model="qwen2.5:3b",
            temperature=0.0,
            num_predict=512,
            num_ctx=4096,
            client_kwargs={"timeout": 30.0},
        )
        mock_chat.assert_any_call(
            model="llama3.1:8b",
            temperature=0.0,
            format="json",
            num_ctx=4096,
            client_kwargs={"timeout": 30.0},
        )


def test_ollama_client_rejects_length_truncated_generation_when_num_predict_set():
    with patch("app.llm.ollama_client.ChatOllama") as mock_chat:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = SimpleNamespace(
            content="Truncated answer without closing",
            response_metadata={"done_reason": "length", "eval_count": 64},
        )
        mock_chat.return_value = mock_llm

        client = OllamaClient(model="llama3.2:3b", num_predict=64)
        with pytest.raises(IncompleteGenerationError, match="done_reason='length'"):
            client.invoke("Some prompt")

        # GroundedAnswerGenerator must NOT turn incomplete output into a valid answer.
        gen = GroundedAnswerGenerator(llm=client, verifier=MagicMock())
        docs = [Document(page_content="Fact A.", metadata={"source": "a.txt"})]
        res = gen.generate("Question?", docs)
        assert "couldn't generate an answer" in res.answer.lower()
        assert res.citation_ids == []


def test_ollama_client_timeout_propagates_and_never_succeeds():
    with patch("app.llm.ollama_client.ChatOllama") as mock_chat:
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = TimeoutError("request timed out")
        mock_chat.return_value = mock_llm

        client = OllamaClient(model="llama3.2:3b", timeout=1.0)
        with pytest.raises(TimeoutError):
            client.invoke("Some prompt")


def test_load_replay_contexts_preserves_order_and_rejects_bad_records(tmp_path: Path):
    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps(
            {
                "question_id": "train_1",
                "retrieval_context": ["First chunk text.", "Second chunk text."],
                "retrieved_doc_ids": ["doc_A", "doc_B"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    docs_by_qid, meta = load_replay_contexts(good)
    assert list(docs_by_qid.keys()) == ["train_1"]
    assert [d.metadata["doc_id"] for d in docs_by_qid["train_1"]] == ["doc_A", "doc_B"]
    assert [d.metadata["replay_rank"] for d in docs_by_qid["train_1"]] == [1, 2]
    assert meta["replay_source_sha256"]
    assert meta["replay_question_count"] == 1

    # Mismatched lengths must fail closed.
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(
            {
                "question_id": "train_1",
                "retrieval_context": ["Only one chunk."],
                "retrieved_doc_ids": ["doc_A", "doc_B"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mismatched lengths"):
        load_replay_contexts(bad)


def test_collect_e2e_outputs_replay_never_invokes_retrieval():
    fake_case = SimpleNamespace(
        question_id="q1",
        question="What is Apollo?",
        correct_answer="Apollo is managed by Priya.",
        ground_truth_context="Apollo is managed by Priya.",
        relevant_doc_ids={"doc_A"},
    )
    fake_dataset = SimpleNamespace(cases=[fake_case])
    replay = {
        "q1": [
            Document(page_content="Apollo is managed by Priya.", metadata={"source": "doc_A", "doc_id": "doc_A"}),
            Document(page_content="Other unrelated doc.", metadata={"source": "doc_B", "doc_id": "doc_B"}),
        ]
    }
    mock_pipeline = MagicMock()
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = "Apollo is managed by Priya [S1]."
    mock_ver = MagicMock()
    mock_ver.invoke.return_value = '{"supported": true, "reason": "Supported."}'
    generator = GroundedAnswerGenerator(llm=mock_llm, verifier=mock_ver)

    with patch("evaluation.end_to_end.runner.load_ibm_split", return_value=fake_dataset), patch(
        "evaluation.end_to_end.runner.build_or_load_benchmark_index"
    ) as mock_index:
        payload = collect_e2e_outputs(
            split="train",
            limit=1,
            retrieval_pipeline=mock_pipeline,
            answer_generator=generator,
            replay_contexts=replay,
        )
    mock_index.assert_not_called()
    mock_pipeline.search.assert_not_called()
    assert payload["rows"][0]["retrieved_doc_ids"] == ["doc_A", "doc_B"]
    assert payload["rows"][0]["citation_ids"] == ["S1"]
    assert payload["rows"][0]["cited_doc_ids"] == ["doc_A"]
    assert payload["rows"][0]["abstained"] is False

    # Missing question ID in replay must raise instead of falling back to live retrieval.
    with patch("evaluation.end_to_end.runner.load_ibm_split", return_value=fake_dataset):
        with pytest.raises(ValueError, match="Refusing to fall back to live retrieval"):
            collect_e2e_outputs(split="train", limit=1, replay_contexts={})


def test_verifier_ab_compares_verifiers_on_identical_frozen_inputs(tmp_path: Path):
    frozen = tmp_path / "frozen.jsonl"
    frozen.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "question_id": "q1",
                        "question": "What does Box support?",
                        "retrieval_context": ["Box supports CSV and SAV."],
                        "retrieved_doc_ids": ["box_doc"],
                        "verification_trace": {
                            "initial_draft": "Box supports CSV and SAV [S1]."
                        },
                    }
                ),
                json.dumps(
                    {
                        "question_id": "q2",
                        "question": "What is SMAPE?",
                        "retrieval_context": ["SMAPE uses half the sum of actual and predicted."],
                        "retrieved_doc_ids": ["smape_doc"],
                        "verification_trace": {
                            "initial_draft": "SMAPE uses half the sum of actual and predicted [S1]."
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cases, meta = load_frozen_draft_cases(frozen)
    assert meta["case_count"] == 2

    v_strict_bad = MagicMock()
    v_strict_bad.invoke.side_effect = [
        '{"supported": false, "reason": "False"}',  # malformed bare boolean on q1
        '{"supported": true, "reason": "ok"}',
    ]
    v_good = MagicMock()
    v_good.invoke.return_value = '{"supported": true, "reason": "Supported."}'

    report = run_verifier_comparison(
        cases,
        {"llama3.2:3b": v_strict_bad, "candidate": v_good},
    )
    assert report["sample_size"] == 2
    assert report["summary"]["llama3.2:3b"]["accepted_count"] == 1
    assert report["summary"]["llama3.2:3b"]["malformed_reason_count"] == 1
    assert report["summary"]["candidate"]["accepted_count"] == 2
    assert report["disagreement_count"] == 1
    assert report["disagreements"][0]["question_id"] == "q1"


def test_groq_client_json_mode_and_length_truncation():
    captured: dict = {}

    class FakeResp:
        def __init__(self, payload: dict):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

    def fake_urlopen(req, timeout=None):
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResp(
            {
                "model": "llama-3.1-8b-instant",
                "choices": [
                    {
                        "message": {"content": '{"supported": true, "reason": "ok"}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 20},
            }
        )

    client = GroqClient(
        model="llama-3.1-8b-instant",
        response_format="json",
        num_predict=256,
        api_key="test-secret-key",
    )
    with patch("app.llm.groq_client.url_request.urlopen", side_effect=fake_urlopen):
        out = client.invoke("Verify claim")
    assert out == '{"supported": true, "reason": "ok"}'
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert captured["body"]["max_tokens"] == 256
    assert client.last_response_metadata["provider"] == "groq"

    def fake_truncated(req, timeout=None):
        return FakeResp(
            {
                "model": "llama-3.1-8b-instant",
                "choices": [{"message": {"content": "Cut off"}, "finish_reason": "length"}],
            }
        )

    with patch("app.llm.groq_client.url_request.urlopen", side_effect=fake_truncated):
        with pytest.raises(IncompleteGenerationError, match="finish_reason='length'"):
            client.invoke("Long prompt")


def test_groq_client_error_does_not_leak_api_key():
    from urllib import error as url_error

    client = GroqClient(model="llama-3.1-8b-instant", api_key="super-secret-value", max_retries=0)
    with patch(
        "app.llm.groq_client.url_request.urlopen",
        side_effect=url_error.HTTPError("https://api.groq.com", 401, "Unauthorized", {}, None),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            client.invoke("hello")
    assert "super-secret-value" not in str(exc_info.value)
    assert "HTTP 401" in str(exc_info.value)
