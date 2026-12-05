from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.ingestion.text_splitter import TextChunker
from app.rag.config import RetrievalConfig
from app.rag.vector_store import ChromaVectorStore
from evaluation.datasets.ibm_loader import (
    DEFAULT_IBM_DATASET_DIR,
    IBMCorpusDocument,
    load_ibm_corpus,
)


DEFAULT_BENCHMARK_CHROMA_DIR = Path("evaluation/chroma_db_benchmark")
DEFAULT_BENCHMARK_COLLECTION = "ibm_watsonx_docsqa_v1"
BENCHMARK_INGESTION_SOURCE = "ibm_watsonx_docsqa"

_PROD_CHROMA_DIR = Path("chroma_db").resolve()
_PROD_COLLECTION = "enterprise_knowledge"


def assert_isolated_store_target(
    persist_directory: str | Path,
    collection_name: str,
) -> None:
    """Prevent accidental writes into the production ChromaDB directory or collection."""
    resolved = Path(persist_directory).resolve()
    if resolved == _PROD_CHROMA_DIR:
        raise ValueError(
            "Refusing to write benchmark index into production 'chroma_db' directory."
        )
    if collection_name.strip() == _PROD_COLLECTION:
        raise ValueError(
            "Refusing to write benchmark index into production collection "
            f"'{_PROD_COLLECTION}'."
        )


def chunk_ibm_corpus(
    corpus: tuple[IBMCorpusDocument, ...] | list[IBMCorpusDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> tuple[list[Document], list[str]]:
    """
    Split IBM corpus documents into deterministic chunks with doc_id metadata.

    Sets both `metadata["doc_id"]` and `metadata["source"]` to the canonical
    document ID so chunk-to-document mapping and RRF deduplication remain exact.
    """
    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    all_chunks: list[Document] = []
    all_ids: list[str] = []

    for doc in corpus:
        base_doc = Document(
            page_content=doc.text,
            metadata={
                "doc_id": doc.doc_id,
                "source": doc.doc_id,
                "title": doc.title,
                "url": doc.url,
                "ingestion_source": BENCHMARK_INGESTION_SOURCE,
            },
        )
        chunks = chunker.split_documents([base_doc])
        for chunk_index, chunk in enumerate(chunks):
            chunk.metadata["doc_id"] = doc.doc_id
            chunk.metadata["source"] = doc.doc_id
            chunk.metadata["chunk_index"] = chunk_index
            chunk.metadata["chunk_id"] = f"{doc.doc_id}::chunk_{chunk_index}"
            chunk.metadata["ingestion_source"] = BENCHMARK_INGESTION_SOURCE
            chunk_uid = ChromaVectorStore._document_id(chunk)
            all_chunks.append(chunk)
            all_ids.append(chunk_uid)

    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate deterministic chunk IDs detected in IBM corpus.")

    return all_chunks, all_ids


def _manifest_path(persist_directory: str | Path, collection_name: str) -> Path:
    return Path(persist_directory) / f"{collection_name}_manifest.json"


def build_or_load_benchmark_index(
    dataset_dir: str | Path = DEFAULT_IBM_DATASET_DIR,
    persist_directory: str | Path = DEFAULT_BENCHMARK_CHROMA_DIR,
    collection_name: str = DEFAULT_BENCHMARK_COLLECTION,
    config: RetrievalConfig | None = None,
    text_column: str = "document",
    embeddings: Embeddings | None = None,
    batch_size: int = 64,
    rebuild: bool = False,
) -> dict[str, Any]:
    """
    Build or resume an isolated ChromaDB collection for IBM watsonxDocsQA.

    Returns the ChromaVectorStore, deterministic chunk list, and manifest metadata.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    config = config or RetrievalConfig(
        persist_directory=str(persist_directory),
        collection_name=collection_name,
    )
    assert_isolated_store_target(persist_directory, collection_name)

    corpus, corpus_hash = load_ibm_corpus(
        dataset_dir=dataset_dir,
        text_column=text_column,
    )
    all_chunks, all_ids = chunk_ibm_corpus(
        corpus,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)
    manifest_file = _manifest_path(persist_path, collection_name)

    expected_signature = {
        "corpus_hash": corpus_hash,
        "text_column": text_column,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": (
            type(embeddings).__name__
            if embeddings is not None
            else config.embedding_model
        ),
        "collection_name": collection_name,
    }

    if manifest_file.is_file() and not rebuild:
        existing_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        mismatches = [
            key
            for key, expected_val in expected_signature.items()
            if existing_manifest.get(key) != expected_val
        ]
        if mismatches:
            raise ValueError(
                f"Existing benchmark index manifest differs on {mismatches}. "
                "Use a new collection_name or pass rebuild=True."
            )

    vector_store = ChromaVectorStore(
        persist_directory=str(persist_path),
        collection_name=collection_name,
        embedding_model=config.embedding_model,
        embeddings=embeddings,
    )

    if rebuild:
        existing = vector_store.store.get(include=[])
        existing_ids = list(existing.get("ids") or [])
        for start in range(0, len(existing_ids), 1000):
            vector_store.store.delete(ids=existing_ids[start : start + 1000])

    existing_ids_set = set(vector_store.store.get(include=[]).get("ids") or [])
    expected_ids_set = set(all_ids)
    stale_ids = sorted(existing_ids_set - expected_ids_set)
    if stale_ids:
        for start in range(0, len(stale_ids), 1000):
            vector_store.store.delete(ids=stale_ids[start : start + 1000])
        existing_ids_set -= set(stale_ids)

    missing_indices = [
        idx for idx, chunk_id in enumerate(all_ids) if chunk_id not in existing_ids_set
    ]

    embedded_now = 0
    total_missing = len(missing_indices)
    for batch_num, start in enumerate(range(0, total_missing, batch_size), start=1):
        batch_indices = missing_indices[start : start + batch_size]
        batch_chunks = [all_chunks[i] for i in batch_indices]
        batch_ids = [all_ids[i] for i in batch_indices]
        raw_embeddings = vector_store.embeddings.embed_documents(
            [chunk.page_content for chunk in batch_chunks]
        )
        batch_embeddings = [
            vector_store._to_embedding_list(vec) for vec in raw_embeddings
        ]
        if len(batch_embeddings) != len(batch_chunks):
            raise ValueError("Embedding count did not match batch chunk count.")

        vector_store._upsert_records(
            ids=batch_ids,
            embeddings=batch_embeddings,
            documents=[chunk.page_content for chunk in batch_chunks],
            metadatas=[dict(chunk.metadata) for chunk in batch_chunks],
        )
        embedded_now += len(batch_chunks)
        if batch_num == 1 or batch_num % 10 == 0 or embedded_now == total_missing:
            print(
                f"[indexer] Embedded {embedded_now}/{total_missing} new chunks "
                f"(collection={collection_name})",
                flush=True,
            )

    manifest = {
        **expected_signature,
        "document_count": len(corpus),
        "chunk_count": len(all_chunks),
        "collection_count": vector_store.count(),
        "newly_embedded_chunks": embedded_now,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_file.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "vector_store": vector_store,
        "chunks": all_chunks,
        "manifest": manifest,
    }
