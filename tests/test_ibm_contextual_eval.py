import json

from deepeval.models.base_model import DeepEvalBaseLLM

from evaluation.judges.ollama_judge import LocalOllamaJudge
from evaluation.retriever.contextual_eval import (
    render_contextual_markdown,
    score_contextual_metrics,
)


def test_local_ollama_judge_strips_fences():
    raw = '```json\n{"verdict": "yes", "reason": "ok"}\n```'
    assert LocalOllamaJudge._clean_output(raw) == '{"verdict": "yes", "reason": "ok"}'


def test_score_contextual_metrics_with_mock_judge(tmp_path):
    class FakeJudge(DeepEvalBaseLLM):
        def __init__(self):
            super().__init__(model="fake-judge")

        def get_model_name(self):
            return "fake-judge"

        def load_model(self):
            return self

        def generate(self, prompt: str, schema=None) -> str:
            schema_name = getattr(schema, "__name__", "").lower()
            if "verdict" in schema_name:
                return json.dumps(
                    {"verdicts": [{"verdict": "yes", "reason": "relevant"}]}
                )
            if "reason" in schema_name:
                return json.dumps({"reason": "Good retrieval."})
            lower = prompt.lower()
            if "verdicts" in lower or '"verdict"' in lower:
                return json.dumps(
                    {"verdicts": [{"verdict": "yes", "reason": "relevant"}]}
                )
            return json.dumps({"reason": "Good retrieval."})

        async def a_generate(self, prompt: str, schema=None) -> str:
            return self.generate(prompt, schema=schema)

    payload = {
        "split": "train",
        "sample_size": 1,
        "stages": {
            "hybrid_rrf_rerank_filter": [
                {
                    "question_id": "train_1",
                    "question": "What foundation models have been built by IBM?",
                    "expected_output": "Granite models.",
                    "ground_truth_context": "The Granite family of foundation models was built by IBM.",
                    "retrieval_context": [
                        "The Granite family of foundation models was built by IBM."
                    ],
                }
            ]
        },
    }
    cp = tmp_path / "cp.json"
    report = score_contextual_metrics(
        payload,
        checkpoint_path=cp,
        judge=FakeJudge(),
    )
    stage = report["stages"]["hybrid_rrf_rerank_filter"]
    assert stage["sample_size"] == 1
    assert stage["error_count"] == 0
    assert stage["mean_contextual_precision"] == 1.0
    assert stage["mean_contextual_recall"] == 1.0
    md = render_contextual_markdown(report)
    assert "Contextual Precision" in md
