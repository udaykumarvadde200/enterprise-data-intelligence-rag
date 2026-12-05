import json

from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_core.documents import Document

from app.rag.answer_generator import AnswerResult
from evaluation.end_to_end.runner import (
    collect_e2e_outputs,
    compute_citation_metrics,
    render_e2e_markdown,
    score_e2e_outputs,
)


def test_compute_citation_metrics_deterministic():
    sources = [
        {"id": "S1", "source": "doc_a"},
        {"id": "S2", "source": "doc_b"},
    ]
    res = compute_citation_metrics(
        answer="IBM built Granite [S1]. It is used in watsonx [S2].",
        sources=sources,
        citation_ids=["S1", "S2"],
        relevant_doc_ids={"doc_a"},
        abstained=False,
    )
    assert res["citation_precision"] == 0.5
    assert res["citation_recall"] == 1.0
    assert res["claim_citation_coverage"] == 1.0


def test_e2e_runner_with_mocks(tmp_path):
    class FakeRetrievalPipeline:
        def search(self, query: str):
            return [
                Document(
                    page_content="IBM built granite-13b-chat-v2.",
                    metadata={"doc_id": "B2593108FA446C4B4B0EF5ADC2CD5D9585B0B63C", "source": "B2593108FA446C4B4B0EF5ADC2CD5D9585B0B63C"},
                )
            ]

    class FakeGenerator:
        def generate(self, query: str, documents):
            return AnswerResult(
                answer="IBM built granite-13b-chat-v2 [S1].",
                sources=[{"id": "S1", "source": documents[0].metadata["source"], "content": documents[0].page_content}],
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
                return json.dumps({"score": 9, "reason": "Accurate."})
            if "claims" in lower:
                return json.dumps({"claims": ["IBM built granite-13b-chat-v2."]})
            if "truths" in lower:
                return json.dumps({"truths": ["IBM built granite-13b-chat-v2."]})
            if "statements" in lower:
                return json.dumps({"statements": ["IBM built granite-13b-chat-v2."]})
            if "verdicts" in lower:
                return json.dumps({"verdicts": [{"verdict": "yes", "reason": "Supported."}]})
            return json.dumps({"reason": "Good."})

        async def a_generate(self, prompt: str, schema=None) -> str:
            return self.generate(prompt, schema=schema)

    outputs = collect_e2e_outputs(
        split="train",
        limit=2,
        retrieval_pipeline=FakeRetrievalPipeline(),
        answer_generator=FakeGenerator(),
        cache_path=tmp_path / "e2e_outputs.json",
    )
    report = score_e2e_outputs(
        outputs,
        checkpoint_path=tmp_path / "e2e_cp.json",
        judge=FakeJudge(),
    )
    assert report["sample_size"] == 2
    assert report["summary"]["citation_recall"] >= 0.0
    md = render_e2e_markdown(report)
    assert "End-to-End RAG Evaluation" in md
