from types import SimpleNamespace

import pytest
import torch
from langchain_core.documents import Document

from app.rag.config import RetrievalConfig
from app.rag.context_filter import ContextFilter
from app.rag.ollama_reranker import OllamaRelevanceReranker
from app.rag.reranker import CrossEncoderReranker
from app.rag.retrieval_pipeline import DocumentReranker, RetrievalPipeline


def doc(text, source="policy.txt"):
    return Document(page_content=text, metadata={"source": source})


class FakeCrossEncoder:
    def predict(self, pairs):
        # Higher scores should rank higher.
        return [0.2, 0.9, 0.5][:len(pairs)]


class FakeHybridRetriever:
    def __init__(self, documents):
        self.documents = documents
        self.last_query = None
        self.last_top_k = None

    def search(self, query, top_k=5):
        self.last_query = query
        self.last_top_k = top_k
        return self.documents[:top_k]

class FakeQueryGenerator:
    def __init__(self, queries=None):
        self.queries = queries

    def generate(self, question):
        return self.queries or [question]


def test_reranker_orders_documents_by_score():
    documents = [doc("First"), doc("Second"), doc("Third")]
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    results = reranker.rerank("test query", documents, top_k=3)

    assert [item.page_content for item in results] == [
        "Second", "Third", "First"
    ]
    assert results[0].metadata["rerank_score"] == pytest.approx(0.9)


def test_reranker_limits_results():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    results = reranker.rerank(
        "test query",
        [doc("A"), doc("B"), doc("C")],
        top_k=2,
    )

    assert len(results) == 2


def test_reranker_empty_documents():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    assert reranker.rerank("test query", []) == []


@pytest.mark.parametrize("query", ["", "   "])
def test_reranker_rejects_empty_query(query):
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    with pytest.raises(ValueError, match="Query must not be empty"):
        reranker.rerank(query, [doc("Example")])


def test_context_filter_removes_duplicates_and_empty_chunks():
    context_filter = ContextFilter()
    documents = [
        doc("Confidential information."),
        doc("Confidential information."),
        doc("   "),
        doc("Password policy."),
    ]

    results = context_filter.filter(documents)

    assert [item.page_content for item in results] == [
        "Confidential information.",
        "Password policy.",
    ]


def test_context_filter_removes_identical_content_from_different_sources():
    documents = [
        Document(
            page_content="Project Manager: Priya Sharma",
            metadata={"source": "rag_smoke_test.txt"},
        ),
        Document(
            page_content="Project Manager: Priya Sharma",
            metadata={"source": "rag_smoke_test_v2.txt"},
        ),
    ]

    results = ContextFilter().filter(documents)

    assert len(results) == 1
    assert results[0].page_content == "Project Manager: Priya Sharma"
    assert results[0].metadata["source"] == "rag_smoke_test.txt"

def test_context_filter_respects_character_budget():
    context_filter = ContextFilter(max_chunks=5, max_characters=10)

    results = context_filter.filter([
        doc("12345678"),
        doc("abcdefgh"),
    ])

    assert "".join(item.page_content for item in results) == "12345678ab"
    assert sum(len(item.page_content) for item in results) <= 10


def test_context_filter_respects_chunk_limit():
    context_filter = ContextFilter(max_chunks=2)

    results = context_filter.filter([
        doc("One"),
        doc("Two"),
        doc("Three"),
    ])

    assert len(results) == 2


def test_pipeline_connects_retrieval_reranking_and_filtering():
    documents = [
        doc("First candidate"),
        doc("Second candidate"),
        doc("Third candidate"),
    ]
    hybrid = FakeHybridRetriever(documents)
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())
    pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid,
        reranker=reranker,
        context_filter=ContextFilter(max_chunks=2),
        candidate_k=3,
        rerank_k=3,
	query_generator=FakeQueryGenerator(),
    )

    results = pipeline.search("test query")

    assert hybrid.last_query == "test query"
    assert hybrid.last_top_k == 3
    assert [item.page_content for item in results] == [
        "Second candidate",
        "Third candidate",
    ]


def test_pipeline_rejects_empty_query():
    pipeline = RetrievalPipeline(
        hybrid_retriever=FakeHybridRetriever([]),
        reranker=CrossEncoderReranker(model=FakeCrossEncoder()),
    )

    with pytest.raises(ValueError, match="Query must not be empty"):
        pipeline.search("  ")


class FakeTokenizer:
    def __call__(self, queries, texts, **kwargs):
        return {
            "input_ids": torch.zeros((len(texts), 4), dtype=torch.long),
            "attention_mask": torch.ones((len(texts), 4), dtype=torch.long),
        }


class FakeBatchTorchModel:
    def __init__(self, score_fn):
        self.score_fn = score_fn

    def __call__(self, **encoded):
        return SimpleNamespace(logits=self.score_fn(encoded["input_ids"].shape[0]))


def make_torch_reranker(score_fn):
    reranker = CrossEncoderReranker(model=FakeBatchTorchModel(score_fn))
    reranker.torch = torch
    reranker.device = "cpu"
    reranker.tokenizer = FakeTokenizer()
    return reranker


def test_torch_reranker_handles_zero_candidates():
    reranker = make_torch_reranker(lambda _batch_size: torch.tensor([]))

    assert reranker.rerank("query", [], top_k=5) == []


@pytest.mark.parametrize(
    "logit_tensor",
    [
        torch.tensor([[2.5]]),
        torch.tensor([2.5]),
        torch.tensor(2.5),
    ],
)
def test_torch_reranker_handles_single_candidate_logit_shapes(logit_tensor):
    reranker = make_torch_reranker(lambda _batch_size: logit_tensor)

    results = reranker.rerank("query", [doc("Only doc")], top_k=5)

    assert len(results) == 1
    assert results[0].page_content == "Only doc"
    assert results[0].metadata["rerank_score"] == pytest.approx(2.5)


def test_torch_reranker_handles_multiple_batches_with_single_item_tail():
    seen_scores = iter([float(i) for i in range(9)])
    reranker = make_torch_reranker(
        lambda n: torch.tensor([[next(seen_scores)] for _ in range(n)])
    )
    documents = [doc(f"Doc {i}", source=f"doc_{i}.txt") for i in range(9)]

    results = reranker.rerank("query", documents, top_k=9)

    assert [d.page_content for d in results] == [f"Doc {i}" for i in range(8, -1, -1)]
    assert [d.metadata["source"] for d in results] == [
        f"doc_{i}.txt" for i in range(8, -1, -1)
    ]
    assert [d.metadata["rerank_score"] for d in results] == [
        pytest.approx(float(i)) for i in range(8, -1, -1)
    ]


def test_reranker_preserves_input_order_on_tied_scores():
    class TiedModel:
        def predict(self, pairs):
            return [0.5, 0.9, 0.5]

    reranker = CrossEncoderReranker(model=TiedModel())
    documents = [doc("First"), doc("Second"), doc("Third")]

    results = reranker.rerank("query", documents, top_k=3)

    assert [d.page_content for d in results] == ["Second", "First", "Third"]


def test_rerankers_implement_shared_protocol():
    cross = CrossEncoderReranker(model=FakeCrossEncoder())
    ollama = OllamaRelevanceReranker(model=SimpleNamespace(invoke=lambda p: None))

    assert isinstance(cross, DocumentReranker)
    assert isinstance(ollama, DocumentReranker)


def test_torch_reranker_preserves_score_and_document_association_across_batches():
    score_by_text = {
        "Doc 0": 0.1,
        "Doc 1": 9.5,
        "Doc 2": -2.0,
        "Doc 3": 4.2,
        "Doc 4": 0.5,
        "Doc 5": 8.1,
        "Doc 6": 3.3,
        "Doc 7": -1.0,
        "Doc 8": 6.0,
        "Doc 9": 9.9,
        "Doc 10": 2.2,
        "Doc 11": 5.4,
        "Doc 12": -3.5,
        "Doc 13": 7.7,
        "Doc 14": 1.1,
        "Doc 15": 8.8,
        "Doc 16": 7.4,
    }
    batched_inputs = []

    class MappingTokenizer:
        def __call__(self, queries, texts, **kwargs):
            batched_inputs.append(list(texts))
            batch_scores = torch.tensor(
                [[score_by_text[text]] for text in texts],
                dtype=torch.float32,
            )
            return {"batch_scores": batch_scores}

    class MappingModel:
        def __call__(self, **encoded):
            return SimpleNamespace(logits=encoded["batch_scores"])

    reranker = CrossEncoderReranker(model=MappingModel())
    reranker.torch = torch
    reranker.device = "cpu"
    reranker.tokenizer = MappingTokenizer()

    documents = [doc(f"Doc {i}", source=f"src_{i}.txt") for i in range(17)]
    results = reranker.rerank("query", documents, top_k=5)

    assert [len(batch) for batch in batched_inputs] == [8, 8, 1]
    assert [item.page_content for item in results] == [
        "Doc 9",
        "Doc 1",
        "Doc 15",
        "Doc 5",
        "Doc 13",
    ]
    for item in results:
        idx = item.page_content.split()[1]
        assert item.metadata["source"] == f"src_{idx}.txt"
        assert item.metadata["rerank_score"] == pytest.approx(
            score_by_text[item.page_content]
        )


def test_retrieval_config_preserves_production_defaults_and_validates():
    cfg = RetrievalConfig()
    assert cfg.chunk_size == 800
    assert cfg.chunk_overlap == 150
    assert cfg.dense_k == 10
    assert cfg.sparse_k == 10
    assert cfg.fusion_k == 60
    assert cfg.candidate_k == 10
    assert cfg.rerank_k == 5
    assert cfg.max_chunks == 5
    assert cfg.max_characters == 6000
    assert cfg.min_score == -8.0
    assert cfg.multi_query_alternatives == 0
    assert cfg.dedup_before_rerank is False

    with pytest.raises(ValueError, match="chunk_overlap"):
        RetrievalConfig(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError, match="min_score"):
        RetrievalConfig(min_score=float("nan"))
    with pytest.raises(ValueError, match="multi_query_alternatives"):
        RetrievalConfig(multi_query_alternatives=-1)


def test_pipeline_dedup_before_rerank_frees_rerank_slots():
    # Two duplicate texts across distinct sources followed by a unique doc.
    docs = [
        doc("Shared summary text.", source="doc_a.txt"),
        doc("Shared summary text.", source="doc_b.txt"),
        doc("Unique third document.", source="doc_c.txt"),
    ]

    class SpyReranker:
        def __init__(self):
            self.seen_inputs = []

        def rerank(self, query, documents, top_k=5):
            self.seen_inputs.append([d.page_content for d in documents])
            return [
                Document(
                    page_content=d.page_content,
                    metadata={**d.metadata, "rerank_score": 1.0},
                )
                for d in documents[:top_k]
            ]

    reranker_after = SpyReranker()
    pipeline_after = RetrievalPipeline(
        hybrid_retriever=FakeHybridRetriever(docs),
        reranker=reranker_after,
        context_filter=ContextFilter(max_chunks=5),
        candidate_k=3,
        rerank_k=2,
        query_generator=FakeQueryGenerator(),
        dedup_before_rerank=False,
    )
    out_after = pipeline_after.search("test query")
    assert reranker_after.seen_inputs == [
        ["Shared summary text.", "Shared summary text.", "Unique third document."]
    ]
    assert [d.page_content for d in out_after] == ["Shared summary text."]

    reranker_before = SpyReranker()
    pipeline_before = RetrievalPipeline(
        hybrid_retriever=FakeHybridRetriever(docs),
        reranker=reranker_before,
        context_filter=ContextFilter(max_chunks=5),
        candidate_k=3,
        rerank_k=2,
        query_generator=FakeQueryGenerator(),
        dedup_before_rerank=True,
    )
    out_before = pipeline_before.search("test query")
    assert reranker_before.seen_inputs == [
        ["Shared summary text.", "Unique third document."]
    ]
    assert [d.page_content for d in out_before] == [
        "Shared summary text.",
        "Unique third document.",
    ]