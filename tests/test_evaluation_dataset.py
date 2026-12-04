import json
from pathlib import Path

import pytest

from app.evaluation.dataset import load_benchmark_dataset, load_evaluation_cases
from app.ingestion.text_splitter import TextChunker
from langchain_core.documents import Document


def test_loads_evaluation_cases(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps([
            {
                "query": "  Find security policy  ",
                "relevant_ids": ["security_policy"],
            }
        ]),
        encoding="utf-8",
    )

    cases = load_evaluation_cases(path)

    assert len(cases) == 1
    assert cases[0].query == "Find security policy"
    assert cases[0].relevant_ids == frozenset({"security_policy"})


def test_rejects_empty_dataset(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty JSON list"):
        load_evaluation_cases(path)


def test_rejects_empty_query(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps([{"query": " ", "relevant_ids": ["doc-1"]}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="non-empty query"):
        load_evaluation_cases(path)


def test_rejects_missing_relevant_ids(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps([{"query": "Find security policy", "relevant_ids": []}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="non-empty list of document IDs"):
        load_evaluation_cases(path)


def test_rejects_invalid_json(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_evaluation_cases(path)


def test_v2_benchmark_datasets_are_valid_non_overlapping_and_multichunk():
    base = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "v2"
    val = load_benchmark_dataset(base / "corpus.json", base / "validation_cases.json")
    test = load_benchmark_dataset(base / "corpus.json", base / "test_cases.json")
    holdout = load_benchmark_dataset(base / "corpus.json", base / "holdout_cases.json")

    assert val.version == "2.0.0"
    assert test.version == "2.0.0"
    assert holdout.version == "2.0.0"
    assert 18 <= len(val.documents) <= 25
    assert 30 <= len(val.cases) + len(test.cases) <= 45
    assert len(holdout.cases) == 22

    splits = [val.cases, test.cases, holdout.cases]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            assert not ({c.query for c in splits[i]} & {c.query for c in splits[j]})
            assert not ({c.case_id for c in splits[i]} & {c.case_id for c in splits[j]})

    chunker = TextChunker(chunk_size=800, chunk_overlap=150)
    for doc in val.documents:
        chunks = chunker.split_documents(
            [Document(page_content=doc.content, metadata={"source": doc.doc_id})]
        )
        assert len(chunks) >= 2, f"Expected multi-chunk document for {doc.doc_id}"


def test_benchmark_dataset_rejects_unknown_doc_and_bad_unanswerable(tmp_path):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps({
            "dataset_version": "2.0.0",
            "documents": [{"doc_id": "d1", "title": "T", "domain": "sec", "content": "text"}],
        }),
        encoding="utf-8",
    )

    bad_ref = tmp_path / "bad_ref.json"
    bad_ref.write_text(
        json.dumps({
            "dataset_version": "2.0.0",
            "split": "validation",
            "cases": [{"id": "c1", "query": "q", "relevant_ids": ["missing"], "category": "exact_keyword"}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown doc_ids"):
        load_benchmark_dataset(corpus, bad_ref)

    bad_unans = tmp_path / "bad_unans.json"
    bad_unans.write_text(
        json.dumps({
            "dataset_version": "2.0.0",
            "split": "validation",
            "cases": [{"id": "c2", "query": "q", "relevant_ids": ["d1"], "category": "unanswerable"}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty relevant_ids"):
        load_benchmark_dataset(corpus, bad_unans)
