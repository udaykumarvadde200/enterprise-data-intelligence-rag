from pathlib import Path

from langchain_core.documents import Document
import pytest

from app.evaluation.retrieval_benchmark import DeterministicHashEmbeddings
from app.rag.config import RetrievalConfig
from evaluation.datasets.ibm_loader import (
    load_ibm_corpus,
    load_ibm_split,
    verify_train_test_disjointness,
)
from evaluation.retriever.indexer import (
    assert_isolated_store_target,
    build_or_load_benchmark_index,
    chunk_ibm_corpus,
)
from evaluation.retriever.metrics import ndcg_at_k
from evaluation.retriever.runner import (
    evaluate_ibm_stage,
    render_ibm_retriever_markdown,
    run_ibm_retriever_baseline,
)


def test_ibm_dataset_loads_and_maps_all_ids():
    corpus, corpus_hash = load_ibm_corpus()
    train = load_ibm_split("train")
    test = load_ibm_split("test")
    disjoint = verify_train_test_disjointness()

    assert len(corpus) == 1144
    assert len(corpus_hash) == 64
    assert len(train.cases) == 45
    assert len(test.cases) == 30
    assert disjoint["question_id_overlap"] == 0
    assert disjoint["normalized_question_overlap"] == 0


def test_ndcg_at_k_deterministic_cases():
    assert ndcg_at_k(["d1", "d2", "d3"], {"d1"}, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(["d2", "d3", "d1"], {"d1"}, k=3) == pytest.approx(0.5)
    assert ndcg_at_k(["d1", "d1", "d2"], {"d1", "d2"}, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(["d3", "d4"], {"d1"}, k=2) == pytest.approx(0.0)
    assert ndcg_at_k(["d1"], set(), k=3) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        ndcg_at_k(["d1"], {"d1"}, k=0)


def test_isolated_store_guards_reject_production_targets():
    with pytest.raises(ValueError, match="production 'chroma_db'"):
        assert_isolated_store_target("chroma_db", "ibm_test")

    with pytest.raises(ValueError, match="enterprise_knowledge"):
        assert_isolated_store_target("evaluation/chroma_db_benchmark", "enterprise_knowledge")


def test_chunk_mapping_deduplicates_chunks_per_doc():
    corpus, _ = load_ibm_corpus()
    sample_docs = corpus[:2]
    chunks, ids = chunk_ibm_corpus(sample_docs, chunk_size=800, chunk_overlap=150)

    assert len(chunks) >= 2
    assert len(chunks) == len(ids)
    assert all(c.metadata["doc_id"] == c.metadata["source"] for c in chunks)

    train = load_ibm_split("train")
    first_case = train.cases[0]
    target_id = next(iter(first_case.relevant_doc_ids))

    fake_chunks = [
        Document(page_content="c1", metadata={"doc_id": target_id, "source": target_id}),
        Document(page_content="c2", metadata={"doc_id": target_id, "source": target_id}),
        Document(page_content="c3", metadata={"doc_id": "other_doc", "source": "other_doc"}),
    ]
    res = evaluate_ibm_stage([first_case], lambda _q: fake_chunks, ks=(1, 3))
    assert res["metrics_at"]["1"]["precision"] == pytest.approx(1.0)
    assert res["metrics_at"]["3"]["precision"] == pytest.approx(1.0 / 3.0)
    assert res["metrics_at"]["3"]["recall"] == pytest.approx(1.0)
    assert res["metrics_at"]["3"]["ndcg"] == pytest.approx(1.0)


def _write_mini_ibm_dataset(root: Path, n_docs: int = 12, n_train: int = 4) -> Path:
    import pandas as pd

    base = Path("evaluation/datasets/ibm_watsonx_docsqa")
    corpus_df = pd.read_parquet(base / "corpus.parquet")
    train_df = pd.read_parquet(base / "qa_train.parquet").head(n_train)
    target_ids = set(train_df["correct_answer_document_ids"].astype(str))
    mini_corpus = pd.concat(
        [
            corpus_df[corpus_df["doc_id"].isin(target_ids)],
            corpus_df[~corpus_df["doc_id"].isin(target_ids)].head(max(0, n_docs - len(target_ids))),
        ],
        ignore_index=True,
    )
    ds_dir = root / "mini_ibm"
    ds_dir.mkdir(parents=True, exist_ok=True)
    mini_corpus.to_parquet(ds_dir / "corpus.parquet")
    train_df.to_parquet(ds_dir / "qa_train.parquet")
    return ds_dir


def test_resumable_benchmark_index_in_temp_dir(tmp_path: Path):
    ds_dir = _write_mini_ibm_dataset(tmp_path, n_docs=8, n_train=3)
    corpus, _ = load_ibm_corpus(dataset_dir=ds_dir)
    cfg = RetrievalConfig(
        persist_directory=str(tmp_path / "bench_chroma"),
        collection_name="ibm_unit_test_v1",
    )
    first = build_or_load_benchmark_index(
        dataset_dir=ds_dir,
        persist_directory=cfg.persist_directory,
        collection_name=cfg.collection_name,
        config=cfg,
        embeddings=DeterministicHashEmbeddings(),
        batch_size=16,
    )
    assert first["manifest"]["document_count"] == len(corpus)
    assert first["manifest"]["newly_embedded_chunks"] == first["manifest"]["chunk_count"]

    second = build_or_load_benchmark_index(
        dataset_dir=ds_dir,
        persist_directory=cfg.persist_directory,
        collection_name=cfg.collection_name,
        config=cfg,
        embeddings=DeterministicHashEmbeddings(),
        batch_size=16,
    )
    assert second["manifest"]["newly_embedded_chunks"] == 0
    assert second["manifest"]["collection_count"] == first["manifest"]["chunk_count"]


def test_deterministic_retriever_runner_with_fake_reranker(tmp_path: Path):
    class FakeReranker:
        model_name = "fake-reranker"

        def rerank(self, query: str, documents: list[Document], top_k: int = 5) -> list[Document]:
            out = []
            for idx, doc in enumerate(documents[:top_k]):
                meta = dict(doc.metadata)
                meta["rerank_score"] = float(-idx)
                out.append(Document(page_content=doc.page_content, metadata=meta))
            return out

    ds_dir = _write_mini_ibm_dataset(tmp_path, n_docs=10, n_train=4)
    cfg = RetrievalConfig(
        persist_directory=str(tmp_path / "det_chroma"),
        collection_name="ibm_det_test",
    )
    report = run_ibm_retriever_baseline(
        split="train",
        dataset_dir=ds_dir,
        persist_directory=cfg.persist_directory,
        collection_name=cfg.collection_name,
        config=cfg,
        mode="deterministic",
        embeddings=DeterministicHashEmbeddings(),
        reranker=FakeReranker(),
        batch_size=16,
    )
    assert report["dataset"]["sample_size"] == 4
    assert set(report["stages"].keys()) == {
        "dense_only",
        "bm25_only",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
        "hybrid_rrf_rerank_filter",
    }
    md = render_ibm_retriever_markdown(report)
    assert "IBM watsonxDocsQA Retriever Baseline" in md
    assert "NDCG@5" in md
