import hashlib
import math

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.rag.vector_store import ChromaVectorStore


class FakeEmbeddings(Embeddings):
    """Deterministic embeddings for isolated tests."""

    dimensions = 16

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions

        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[index] += 1.0

        magnitude = math.sqrt(sum(value * value for value in vector))

        if magnitude:
            vector = [value / magnitude for value in vector]

        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def store(tmp_path):
    """Create a fresh, isolated Chroma collection for each test."""
    return ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_collection",
        embedding_model="unused-in-tests",
    )


@pytest.fixture(autouse=True)
def use_fake_embeddings(monkeypatch):
    """Prevent tests from creating a real Ollama embedding client."""
    monkeypatch.setattr(
        "app.rag.vector_store.OllamaEmbeddings",
        lambda **kwargs: FakeEmbeddings(),
    )


def test_index_and_count_documents(store):
    documents = [
        Document(
            page_content="Protect confidential customer information.",
            metadata={"file_type": "txt"},
        )
    ]

    indexed = store.index_documents(
        documents,
        source="security_policy.txt",
    )

    assert indexed == 1
    assert store.count() == 1


def test_indexed_source_metadata_is_preserved(store):
    documents = [
        Document(
            page_content="Employees must protect customer data.",
            metadata={"file_type": "txt"},
        )
    ]

    store.index_documents(documents, source="security_policy.txt")
    results = store.search("protect customer data", k=1)

    assert len(results) == 1
    assert results[0].metadata["source"] == "security_policy.txt"
    assert results[0].metadata["file_type"] == "txt"


def test_reindex_replaces_old_chunks_for_same_source(store):
    first_version = [
        Document(page_content="Old policy text.", metadata={}),
        Document(page_content="Old additional policy text.", metadata={}),
    ]

    updated_version = [
        Document(page_content="Updated policy text.", metadata={}),
    ]

    store.index_documents(first_version, source="policy.txt")
    assert store.count() == 2

    store.index_documents(updated_version, source="policy.txt")

    assert store.count() == 1
    results = store.search("updated policy", k=1)
    assert results[0].page_content == "Updated policy text."


def test_different_sources_are_kept_separate(store):
    store.index_documents(
        [Document(page_content="Customer security rules.", metadata={})],
        source="security.txt",
    )
    store.index_documents(
        [Document(page_content="Annual leave rules.", metadata={})],
        source="leave.txt",
    )

    assert store.count() == 2

    results = store.search("annual leave", k=2)
    sources = {document.metadata["source"] for document in results}

    assert sources == {"security.txt", "leave.txt"}


@pytest.mark.parametrize("source", ["", "   "])
def test_empty_source_raises_error(store, source):
    with pytest.raises(ValueError, match="Source must not be empty"):
        store.index_documents(
            [Document(page_content="Some text.", metadata={})],
            source=source,
        )


def test_empty_document_list_raises_error(store):
    with pytest.raises(ValueError, match="Cannot index an empty document list"):
        store.index_documents([], source="policy.txt")


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_search_query_raises_error(store, query):
    with pytest.raises(ValueError, match="Search query must not be empty"):
        store.search(query)


def test_nonpositive_k_raises_error(store):
    with pytest.raises(ValueError, match="k must be greater than zero"):
        store.search("customer data", k=0)


def test_sync_documents_handles_added_modified_deleted_and_unchanged(tmp_path, monkeypatch):
    embedded_batches = []

    class TrackingEmbeddings(FakeEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            embedded_batches.append(list(texts))
            return super().embed_documents(texts)

    monkeypatch.setattr(
        "app.rag.vector_store.OllamaEmbeddings",
        lambda **kwargs: TrackingEmbeddings(),
    )

    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )

    first = store.sync_documents(
        {
            "unchanged.txt": [Document(page_content="Stable policy text.", metadata={})],
            "modified.txt": [Document(page_content="Old policy version.", metadata={})],
            "deleted.txt": [Document(page_content="Obsolete policy text.", metadata={})],
        },
        ingestion_source="documents_dir",
    )
    assert first == {"added": 3, "updated": 0, "unchanged": 0, "deleted": 0}
    assert store.count() == 3

    embedded_batches.clear()

    second = store.sync_documents(
        {
            "unchanged.txt": [Document(page_content="Stable policy text.", metadata={})],
            "modified.txt": [Document(page_content="New policy version.", metadata={})],
            "added.txt": [Document(page_content="Brand new policy.", metadata={})],
        },
        ingestion_source="documents_dir",
    )
    assert second == {"added": 1, "updated": 1, "unchanged": 1, "deleted": 1}
    assert store.count() == 3

    # Unchanged doc must not be re-embedded; only modified + added are embedded.
    flattened_embedded = [text for batch in embedded_batches for text in batch]
    assert "Stable policy text." not in flattened_embedded
    assert set(flattened_embedded) == {"New policy version.", "Brand new policy."}

    stored = store.store.get(include=["documents", "metadatas"])
    by_source = {
        meta["source"]: doc_text
        for doc_text, meta in zip(stored["documents"], stored["metadatas"])
    }
    assert by_source == {
        "unchanged.txt": "Stable policy text.",
        "modified.txt": "New policy version.",
        "added.txt": "Brand new policy.",
    }


def test_sync_documents_preserves_unrelated_vectors_and_other_collections(tmp_path):
    chroma_dir = str(tmp_path / "chroma")
    store = ChromaVectorStore(
        persist_directory=chroma_dir,
        collection_name="enterprise_knowledge",
    )
    other_collection = Chroma(
        collection_name="unrelated_collection",
        embedding_function=FakeEmbeddings(),
        persist_directory=chroma_dir,
    )
    other_collection.add_documents(
        [Document(page_content="Keep other collection intact.", metadata={"source": "other.txt"})],
        ids=["other-col-1"],
    )

    # Unrelated vector without ingestion_source and vector with a different ingestion_source,
    # including one sharing the same source filename.
    store.index_documents(
        [Document(page_content="External manual note.", metadata={})],
        source="external.txt",
    )
    store.index_documents(
        [Document(page_content="Other pipeline copy.", metadata={})],
        source="shared.txt",
        ingestion_source="other_pipeline",
    )

    store.sync_documents(
        {"shared.txt": [Document(page_content="Managed doc v1.", metadata={})]},
        ingestion_source="documents_dir",
    )
    # Remove shared.txt from documents_dir on the next sync.
    store.sync_documents(
        {"managed_only.txt": [Document(page_content="Managed doc v2.", metadata={})]},
        ingestion_source="documents_dir",
    )

    stored = store.store.get(include=["documents", "metadatas"])
    entries = list(zip(stored["documents"], stored["metadatas"]))
    assert ("External manual note.", {"source": "external.txt"}) in entries
    assert (
        "Other pipeline copy.",
        {"source": "shared.txt", "ingestion_source": "other_pipeline"},
    ) in entries
    assert (
        "Managed doc v2.",
        {"source": "managed_only.txt", "ingestion_source": "documents_dir"},
    ) in entries
    assert not any(text == "Managed doc v1." for text, _ in entries)
    assert other_collection._collection.count() == 1


def test_sync_documents_empty_set_raises_without_deleting_existing(store):
    store.sync_documents(
        {"a.txt": [Document(page_content="Keep me safe.", metadata={})]},
        ingestion_source="documents_dir",
    )

    with pytest.raises(ValueError, match="empty document set"):
        store.sync_documents({}, ingestion_source="documents_dir")

    assert store.count() == 1


def test_sync_documents_updates_modified_document_with_same_source_path(store):
    store.sync_documents(
        {"policy.txt": [Document(page_content="Policy version one.", metadata={})]},
        ingestion_source="documents_dir",
    )
    store.sync_documents(
        {"policy.txt": [Document(page_content="Policy version two.", metadata={})]},
        ingestion_source="documents_dir",
    )

    assert store.count() == 1
    results = store.search("Policy version", k=5)
    assert len(results) == 1
    assert results[0].page_content == "Policy version two."
    assert results[0].metadata["source"] == "policy.txt"


def test_sync_documents_embedding_failure_midway_leaves_collection_unchanged(
    tmp_path, monkeypatch
):
    fail_on_sync = False

    class FailingEmbeddings(FakeEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if fail_on_sync:
                raise RuntimeError("Ollama embedding timeout")
            return super().embed_documents(texts)

    monkeypatch.setattr(
        "app.rag.vector_store.OllamaEmbeddings",
        lambda **kwargs: FailingEmbeddings(),
    )

    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="enterprise_knowledge",
    )
    store.index_documents(
        [Document(page_content="Unrelated manual note.", metadata={})],
        source="unrelated.txt",
    )
    store.sync_documents(
        {
            "stay.txt": [Document(page_content="Original stay text.", metadata={})],
            "modify.txt": [Document(page_content="Original modify v1.", metadata={})],
            "remove.txt": [Document(page_content="Original remove text.", metadata={})],
        },
        ingestion_source="documents_dir",
    )

    fail_on_sync = True
    with pytest.raises(RuntimeError, match="embedding timeout"):
        store.sync_documents(
            {
                "stay.txt": [Document(page_content="Original stay text.", metadata={})],
                "modify.txt": [Document(page_content="Updated modify v2.", metadata={})],
                "add.txt": [Document(page_content="Brand new doc.", metadata={})],
            },
            ingestion_source="documents_dir",
        )

    stored = store.store.get(include=["documents", "metadatas"])
    by_source = {
        meta["source"]: text
        for text, meta in zip(stored["documents"], stored["metadatas"])
    }
    assert by_source == {
        "unrelated.txt": "Unrelated manual note.",
        "stay.txt": "Original stay text.",
        "modify.txt": "Original modify v1.",
        "remove.txt": "Original remove text.",
    }


def test_sync_documents_mid_write_failure_rolls_back_collection(tmp_path):
    chroma_dir = str(tmp_path / "chroma")
    store = ChromaVectorStore(
        persist_directory=chroma_dir,
        collection_name="enterprise_knowledge",
    )
    other_collection = Chroma(
        collection_name="unrelated_collection",
        embedding_function=FakeEmbeddings(),
        persist_directory=chroma_dir,
    )
    other_collection.add_documents(
        [Document(page_content="Other collection doc.", metadata={"source": "other.txt"})],
        ids=["other-1"],
    )
    store.index_documents(
        [Document(page_content="External manual note.", metadata={})],
        source="external.txt",
    )
    store.sync_documents(
        {
            "unchanged.txt": [Document(page_content="Unchanged text.", metadata={})],
            "modified.txt": [Document(page_content="Modified v1.", metadata={})],
            "deleted.txt": [Document(page_content="Deleted text.", metadata={})],
        },
        ingestion_source="documents_dir",
    )

    original_upsert = store._upsert_records
    upsert_calls = 0

    def fail_on_second_upsert(ids, embeddings, documents, metadatas):
        nonlocal upsert_calls
        upsert_calls += 1
        if upsert_calls == 2:
            raise RuntimeError("Simulated mid-sync write failure")
        return original_upsert(ids, embeddings, documents, metadatas)

    store._upsert_records = fail_on_second_upsert

    with pytest.raises(RuntimeError, match="Simulated mid-sync write failure"):
        store.sync_documents(
            {
                "unchanged.txt": [Document(page_content="Unchanged text.", metadata={})],
                "modified.txt": [Document(page_content="Modified v2.", metadata={})],
                "added.txt": [Document(page_content="Added text.", metadata={})],
            },
            ingestion_source="documents_dir",
        )

    # Restore real upsert and inspect full collection state after rollback.
    store._upsert_records = original_upsert
    stored = store.store.get(include=["documents", "metadatas"])
    by_source = {
        meta["source"]: text
        for text, meta in zip(stored["documents"], stored["metadatas"])
    }
    assert by_source == {
        "external.txt": "External manual note.",
        "unchanged.txt": "Unchanged text.",
        "modified.txt": "Modified v1.",
        "deleted.txt": "Deleted text.",
    }
    assert other_collection._collection.count() == 1


def test_direct_embeddings_injection_avoids_ollama_client(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="injected_collection",
        embeddings=FakeEmbeddings(),
    )

    count = store.index_documents(
        [Document(page_content="Injected embedding test.", metadata={})],
        source="injected.txt",
    )

    assert count == 1
    assert store.search("Injected embedding", k=1)[0].metadata["source"] == "injected.txt"