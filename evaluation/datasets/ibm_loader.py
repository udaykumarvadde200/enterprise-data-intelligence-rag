from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_IBM_DATASET_DIR = Path("evaluation/datasets/ibm_watsonx_docsqa")
VALID_TEXT_COLUMNS = frozenset({"document", "md_document", "html_document"})
VALID_SPLITS = frozenset({"train", "test"})


@dataclass(frozen=True)
class IBMCorpusDocument:
    """One document from the IBM watsonxDocsQA corpus."""

    doc_id: str
    url: str
    title: str
    text: str


@dataclass(frozen=True)
class IBMQuestionAnswer:
    """One QA benchmark record with document-level and context references."""

    question_id: str
    question: str
    correct_answer: str
    relevant_doc_ids: frozenset[str]
    ground_truth_context: str
    split: str


@dataclass(frozen=True)
class IBMBenchmarkSplit:
    """Validated IBM watsonxDocsQA corpus and QA split with SHA-256 hashes."""

    dataset_name: str
    split: str
    text_column: str
    corpus_hash: str
    split_hash: str
    corpus: tuple[IBMCorpusDocument, ...]
    cases: tuple[IBMQuestionAnswer, ...]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_doc_ids(raw_value: object) -> frozenset[str]:
    """Normalize scalar or sequence doc ID fields into a non-empty frozenset."""
    if raw_value is None:
        return frozenset()
    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
        return frozenset({cleaned}) if cleaned else frozenset()
    if isinstance(raw_value, Iterable):
        ids = {
            str(item).strip()
            for item in raw_value
            if item is not None and str(item).strip()
        }
        return frozenset(ids)
    cleaned = str(raw_value).strip()
    return frozenset({cleaned}) if cleaned else frozenset()


def load_ibm_corpus(
    dataset_dir: str | Path = DEFAULT_IBM_DATASET_DIR,
    text_column: str = "document",
) -> tuple[tuple[IBMCorpusDocument, ...], str]:
    """Load and validate the read-only IBM watsonxDocsQA corpus Parquet file."""
    if text_column not in VALID_TEXT_COLUMNS:
        raise ValueError(
            f"Unsupported text_column {text_column!r}. "
            f"Expected one of {sorted(VALID_TEXT_COLUMNS)}."
        )

    corpus_path = Path(dataset_dir) / "corpus.parquet"
    if not corpus_path.is_file():
        raise FileNotFoundError(f"IBM corpus parquet not found: {corpus_path}")

    corpus_df = pd.read_parquet(corpus_path)
    required = {"doc_id", "url", "title", text_column}
    missing = required - set(corpus_df.columns)
    if missing:
        raise ValueError(f"Corpus missing required columns: {sorted(missing)}")

    documents: list[IBMCorpusDocument] = []
    seen_ids: set[str] = set()
    for index, row in corpus_df.iterrows():
        doc_id = str(row["doc_id"]).strip()
        text = "" if pd.isna(row[text_column]) else str(row[text_column])
        if not doc_id:
            raise ValueError(f"Corpus row {index} has empty doc_id.")
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate doc_id in corpus: {doc_id}")
        if not text.strip():
            raise ValueError(f"Corpus document {doc_id} has empty {text_column}.")
        seen_ids.add(doc_id)
        documents.append(
            IBMCorpusDocument(
                doc_id=doc_id,
                url="" if pd.isna(row["url"]) else str(row["url"]).strip(),
                title="" if pd.isna(row["title"]) else str(row["title"]).strip(),
                text=text,
            )
        )

    return tuple(documents), _sha256_file(corpus_path)


def load_ibm_split(
    split: str = "train",
    dataset_dir: str | Path = DEFAULT_IBM_DATASET_DIR,
    text_column: str = "document",
) -> IBMBenchmarkSplit:
    """Load and validate one IBM watsonxDocsQA split ('train' or 'test')."""
    if split not in VALID_SPLITS:
        raise ValueError(
            f"Unsupported split {split!r}. Expected one of {sorted(VALID_SPLITS)}."
        )

    base_dir = Path(dataset_dir)
    corpus, corpus_hash = load_ibm_corpus(base_dir, text_column=text_column)
    corpus_ids = {doc.doc_id for doc in corpus}

    qa_path = base_dir / f"qa_{split}.parquet"
    if not qa_path.is_file():
        raise FileNotFoundError(f"IBM QA split parquet not found: {qa_path}")

    qa_df = pd.read_parquet(qa_path)
    required = {
        "question_id",
        "question",
        "correct_answer",
        "correct_answer_document_ids",
        "ground_truths_contexts",
    }
    missing = required - set(qa_df.columns)
    if missing:
        raise ValueError(f"QA split {split} missing columns: {sorted(missing)}")

    cases: list[IBMQuestionAnswer] = []
    seen_qids: set[str] = set()
    for index, row in qa_df.iterrows():
        qid = str(row["question_id"]).strip()
        question = "" if pd.isna(row["question"]) else str(row["question"]).strip()
        correct_answer = (
            "" if pd.isna(row["correct_answer"]) else str(row["correct_answer"]).strip()
        )
        gt_context = (
            ""
            if pd.isna(row["ground_truths_contexts"])
            else str(row["ground_truths_contexts"]).strip()
        )
        relevant_doc_ids = _normalize_doc_ids(row["correct_answer_document_ids"])

        if not qid:
            raise ValueError(f"QA row {index} in {split} has empty question_id.")
        if qid in seen_qids:
            raise ValueError(f"Duplicate question_id in {split}: {qid}")
        if not question:
            raise ValueError(f"QA row {qid} has empty question.")
        if not relevant_doc_ids:
            raise ValueError(f"QA row {qid} has empty correct_answer_document_ids.")

        unknown = set(relevant_doc_ids) - corpus_ids
        if unknown:
            raise ValueError(
                f"QA row {qid} references unknown doc_ids: {sorted(unknown)}"
            )

        seen_qids.add(qid)
        cases.append(
            IBMQuestionAnswer(
                question_id=qid,
                question=question,
                correct_answer=correct_answer,
                relevant_doc_ids=relevant_doc_ids,
                ground_truth_context=gt_context,
                split=split,
            )
        )

    return IBMBenchmarkSplit(
        dataset_name="ibm-research/watsonxDocsQA",
        split=split,
        text_column=text_column,
        corpus_hash=corpus_hash,
        split_hash=_sha256_file(qa_path),
        corpus=corpus,
        cases=tuple(cases),
    )


def verify_train_test_disjointness(
    dataset_dir: str | Path = DEFAULT_IBM_DATASET_DIR,
) -> dict[str, int]:
    """Verify that qa_train and qa_test share zero question IDs or question texts."""
    train_split = load_ibm_split("train", dataset_dir=dataset_dir)
    test_split = load_ibm_split("test", dataset_dir=dataset_dir)

    train_qids = {c.question_id for c in train_split.cases}
    test_qids = {c.question_id for c in test_split.cases}
    train_qs = {" ".join(c.question.casefold().split()) for c in train_split.cases}
    test_qs = {" ".join(c.question.casefold().split()) for c in test_split.cases}

    qid_overlap = train_qids & test_qids
    qtext_overlap = train_qs & test_qs
    if qid_overlap or qtext_overlap:
        raise ValueError(
            f"Train/test leakage detected: qid_overlap={sorted(qid_overlap)}, "
            f"qtext_overlap={sorted(qtext_overlap)}"
        )

    return {
        "train_count": len(train_split.cases),
        "test_count": len(test_split.cases),
        "question_id_overlap": 0,
        "normalized_question_overlap": 0,
    }
