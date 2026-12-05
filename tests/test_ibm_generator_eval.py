import json

from deepeval.models.base_model import DeepEvalBaseLLM

from app.rag.answer_generator import AnswerResult, GroundedAnswerGenerator
from evaluation.generator.runner import (
    generate_isolated_outputs,
    is_abstention_answer,
    render_calibration_sheet,
    render_generator_markdown,
    score_generator_outputs,
)


def test_is_abstention_answer_detects_abstentions():
    assert is_abstention_answer(GroundedAnswerGenerator.ABSTENTION, []) is True
    assert is_abstention_answer("I don't have enough information.", []) is True
    assert is_abstention_answer("Granite models were built by IBM [S1].", ["S1"]) is False
    assert is_abstention_answer("Uncited text.", []) is True


def test_isolated_generator_pipeline_with_mocks(tmp_path):
    class FakeGenerator:
        def generate(self, query: str, documents):
            if "discount price" in query.lower() or "roadmap" in query.lower():
                return AnswerResult(answer=GroundedAnswerGenerator.ABSTENTION, sources=[], citation_ids=[])
            return AnswerResult(
                answer="Granite models include granite-13b-chat-v2 [S1].",
                sources=[{"id": "S1", "source": "doc1", "content": documents[0].page_content}],
                citation_ids=["S1"],
            )

    class FakeJudge(DeepEvalBaseLLM):
        def __init__(self):
            super().__init__(model="fake-judge")

        def get_model_name(self):
            return "fake-judge"

        def load_model(self):
            return self

        def generate(self, prompt: str, schema=None) -> str:
            lower = prompt.lower()
            if "steps" in lower and "score" not in lower:
                return json.dumps({"steps": ["Compare actual vs expected output."]})
            if '"score"' in lower or "evaluation steps" in lower or "criteria" in lower:
                return json.dumps({"score": 9, "reason": "Accurate and complete."})
            if "claims" in lower:
                return json.dumps({"claims": ["Granite models include granite-13b-chat-v2."]})
            if "truths" in lower:
                return json.dumps({"truths": ["Granite models include granite-13b-chat-v2."]})
            if "statements" in lower:
                return json.dumps({"statements": ["Granite models include granite-13b-chat-v2."]})
            if "verdicts" in lower:
                return json.dumps({"verdicts": [{"verdict": "yes", "reason": "Supported."}]})
            return json.dumps({"reason": "Good."})

        async def a_generate(self, prompt: str, schema=None) -> str:
            return self.generate(prompt, schema=schema)

    abs_file = tmp_path / "abs.json"
    abs_file.write_text(
        json.dumps(
            [
                {
                    "id": "abs_01",
                    "category": "out_of_scope",
                    "question": "What is the discount price?",
                    "context": "Granite models exist.",
                    "expected_behavior": "abstain",
                    "forbidden_claims": ["$0.50"],
                }
            ]
        ),
        encoding="utf-8",
    )

    outputs = generate_isolated_outputs(
        split="train",
        limit=2,
        abstention_path=abs_file,
        generator=FakeGenerator(),
        cache_path=tmp_path / "outputs.json",
    )
    assert outputs["sample_size"] == 2
    assert outputs["abstention_sample_size"] == 1

    report = score_generator_outputs(
        outputs,
        checkpoint_path=tmp_path / "cp.json",
        judge=FakeJudge(),
    )
    assert report["sample_size"] == 2
    assert report["abstention_summary"]["true_abstention_rate"] == 1.0
    md = render_generator_markdown(report)
    cal = render_calibration_sheet(report)
    assert "Isolated Generator Evaluation" in md
    assert "Calibration Sheet" in cal
