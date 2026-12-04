from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from app.evaluation.runner import EvaluationCase


VALID_BENCHMARK_CATEGORIES = frozenset(
    {
        "exact_keyword",
        "semantic",
        "multi_source",
        "multi_hop",
        "distractor",
        "unanswerable",
    }
)


@dataclass(frozen=True)
class BenchmarkDocument:
    """A versioned evaluation corpus document with a stable identifier."""

    doc_id: str
    title: str
    domain: str
    content: str


@dataclass(frozen=True)
class BenchmarkCase:
    """A categorized retrieval evaluation query with ground-truth doc IDs."""

    case_id: str
    query: str
    relevant_ids: frozenset[str]
    category: str
    split: str
    deterministic_paraphrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkDataset:
    """Versioned corpus and query split with cryptographic content hashes."""

    version: str
    corpus_hash: str
    cases_hash: str
    split: str
    documents: tuple[BenchmarkDocument, ...]
    cases: tuple[BenchmarkCase, ...]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_benchmark_dataset(
    corpus_path: str | Path,
    cases_path: str | Path,
) -> BenchmarkDataset:
    """Load and validate a versioned corpus and query split."""
    corpus_file = Path(corpus_path)
    cases_file = Path(cases_path)

    with corpus_file.open("r", encoding="utf-8-sig") as file:
        corpus_payload = json.load(file)

    if not isinstance(corpus_payload, dict):
        raise ValueError("Corpus JSON must be an object.")

    version = corpus_payload.get("dataset_version")
    raw_docs = corpus_payload.get("documents")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Corpus must specify a non-empty dataset_version.")
    if not isinstance(raw_docs, list) or not raw_docs:
        raise ValueError("Corpus must include a non-empty documents list.")

    documents: list[BenchmarkDocument] = []
    seen_doc_ids: set[str] = set()
    for index, item in enumerate(raw_docs):
        if not isinstance(item, dict):
            raise ValueError(f"Document {index} must be a JSON object.")
        doc_id = item.get("doc_id")
        content = item.get("content")
        title = item.get("title", "")
        domain = item.get("domain", "")

        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"Document {index} must have a non-empty doc_id.")
        if doc_id in seen_doc_ids:
            raise ValueError(f"Duplicate doc_id in corpus: {doc_id}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Document {doc_id} must have non-empty content.")

        seen_doc_ids.add(doc_id)
        documents.append(
            BenchmarkDocument(
                doc_id=doc_id.strip(),
                title=str(title).strip(),
                domain=str(domain).strip(),
                content=content,
            )
        )

    with cases_file.open("r", encoding="utf-8-sig") as file:
        cases_payload = json.load(file)

    if not isinstance(cases_payload, dict):
        raise ValueError("Cases JSON must be an object.")

    cases_version = cases_payload.get("dataset_version")
    split = cases_payload.get("split")
    raw_cases = cases_payload.get("cases")

    if cases_version != version:
        raise ValueError(
            f"Dataset version mismatch: corpus={version!r}, cases={cases_version!r}."
        )
    if not isinstance(split, str) or not split.strip():
        raise ValueError("Cases JSON must specify a non-empty split.")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Cases JSON must contain a non-empty cases list.")

    cases: list[BenchmarkCase] = []
    seen_case_ids: set[str] = set()
    for index, item in enumerate(raw_cases):
        if not isinstance(item, dict):
            raise ValueError(f"Case {index} must be a JSON object.")

        case_id = item.get("id")
        query = item.get("query")
        relevant_ids = item.get("relevant_ids")
        category = item.get("category")
        paraphrases = item.get("deterministic_paraphrases", [])

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Case {index} must have a non-empty id.")
        if case_id in seen_case_ids:
            raise ValueError(f"Duplicate case id: {case_id}")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Case {case_id} must have a non-empty query.")
        if category not in VALID_BENCHMARK_CATEGORIES:
            raise ValueError(
                f"Case {case_id} has invalid category {category!r}."
            )
        if not isinstance(relevant_ids, list) or any(
            not isinstance(doc_id, str) or not doc_id.strip()
            for doc_id in relevant_ids
        ):
            raise ValueError(
                f"Case {case_id} relevant_ids must be a list of document IDs."
            )

        unknown_ids = set(relevant_ids) - seen_doc_ids
        if unknown_ids:
            raise ValueError(
                f"Case {case_id} references unknown doc_ids: {sorted(unknown_ids)}"
            )

        if category == "unanswerable" and relevant_ids:
            raise ValueError(
                f"Unanswerable case {case_id} must have empty relevant_ids."
            )
        if category != "unanswerable" and not relevant_ids:
            raise ValueError(
                f"Answerable case {case_id} must have at least one relevant_id."
            )
        if category == "multi_source" and len(set(relevant_ids)) < 2:
            raise ValueError(
                f"Multi-source case {case_id} must have at least two distinct relevant_ids."
            )

        if not isinstance(paraphrases, list) or any(
            not isinstance(p, str) or not p.strip() for p in paraphrases
        ):
            raise ValueError(
                f"Case {case_id} deterministic_paraphrases must be non-empty strings."
            )

        seen_case_ids.add(case_id)
        cases.append(
            BenchmarkCase(
                case_id=case_id.strip(),
                query=query.strip(),
                relevant_ids=frozenset(relevant_ids),
                category=category,
                split=split.strip(),
                deterministic_paraphrases=tuple(p.strip() for p in paraphrases),
            )
        )

    return BenchmarkDataset(
        version=version.strip(),
        corpus_hash=_sha256_file(corpus_file),
        cases_hash=_sha256_file(cases_file),
        split=split.strip(),
        documents=tuple(documents),
        cases=tuple(cases),
    )


def load_evaluation_cases(path: str | Path) -> list[EvaluationCase]:
    """Load and validate retrieval evaluation cases from a JSON file."""
    file_path = Path(path)

    with file_path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, list) or not data:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    cases = []

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Case {index} must be a JSON object.")

        query = item.get("query")
        relevant_ids = item.get("relevant_ids")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Case {index} must have a non-empty query.")

        if (
            not isinstance(relevant_ids, list)
            or not relevant_ids
            or any(
                not isinstance(doc_id, str) or not doc_id.strip()
                for doc_id in relevant_ids
            )
        ):
            raise ValueError(
                f"Case {index} must have a non-empty list of document IDs."
            )

        cases.append(
            EvaluationCase(
                query=query.strip(),
                relevant_ids=frozenset(relevant_ids),
            )
        )

    return cases
