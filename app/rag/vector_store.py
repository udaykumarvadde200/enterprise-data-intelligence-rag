import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from app.core.langsmith import traceable


class ChromaVectorStore:
    """Persistent vector storage for document chunks."""

    def __init__(
        self,
        persist_directory: str = "chroma_db",
        collection_name: str = "enterprise_knowledge",
        embedding_model: str = "nomic-embed-text",
        embeddings: Embeddings | None = None,
    ) -> None:
        self.persist_directory = str(Path(persist_directory))
        self.collection_name = collection_name

        self.embeddings = (
            embeddings
            if embeddings is not None
            else OllamaEmbeddings(model=embedding_model)
        )

        self.store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

    @staticmethod
    def _document_id(document: Document) -> str:
        """Generate a deterministic ID from content and all chunk metadata."""
        identity = json.dumps(
            {
                "metadata": document.metadata,
                "content": document.page_content,
            },
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    @classmethod
    def _prepare_chunks(
        cls,
        documents: list[Document],
        source: str,
        ingestion_source: str | None = None,
    ) -> tuple[list[Document], list[str]]:
        if not source.strip():
            raise ValueError("Source must not be empty.")

        if ingestion_source is not None and not ingestion_source.strip():
            raise ValueError("Ingestion source must not be empty.")

        if not documents:
            raise ValueError("Cannot index an empty document list.")

        chunks = []

        for document in documents:
            metadata = dict(document.metadata)
            metadata["source"] = source
            if ingestion_source is not None:
                metadata["ingestion_source"] = ingestion_source

            chunks.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )

        ids = [cls._document_id(document) for document in chunks]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate chunk IDs detected. "
                "Each chunk must have unique content or metadata."
            )

        return chunks, ids

    @staticmethod
    def _to_embedding_list(embedding) -> list[float]:
        if hasattr(embedding, "tolist"):
            return [float(value) for value in embedding.tolist()]
        return [float(value) for value in embedding]

    @classmethod
    def _records_from_get(
        cls, result: dict
    ) -> list[tuple[str, str, dict, list[float]]]:
        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        embeddings = result.get("embeddings")
        if embeddings is None:
            embeddings = []

        records: list[tuple[str, str, dict, list[float]]] = []
        for doc_id, doc_text, metadata, embedding in zip(
            ids, documents, metadatas, embeddings
        ):
            records.append(
                (
                    str(doc_id),
                    str(doc_text),
                    dict(metadata or {}),
                    cls._to_embedding_list(embedding),
                )
            )
        return records

    def _upsert_records(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        if not ids:
            return

        non_empty = [index for index, meta in enumerate(metadatas) if meta]
        empty = [index for index, meta in enumerate(metadatas) if not meta]

        if non_empty:
            self.store._collection.upsert(
                ids=[ids[index] for index in non_empty],
                embeddings=[embeddings[index] for index in non_empty],
                documents=[documents[index] for index in non_empty],
                metadatas=[metadatas[index] for index in non_empty],
            )

        if empty:
            self.store._collection.upsert(
                ids=[ids[index] for index in empty],
                embeddings=[embeddings[index] for index in empty],
                documents=[documents[index] for index in empty],
            )

    def _rollback_records(
        self,
        upserted_ids: list[str],
        restore_records: list[tuple[str, str, dict, list[float]]],
    ) -> None:
        if upserted_ids:
            self.store.delete(ids=upserted_ids)

        if restore_records:
            self._upsert_records(
                ids=[record[0] for record in restore_records],
                documents=[record[1] for record in restore_records],
                metadatas=[record[2] for record in restore_records],
                embeddings=[record[3] for record in restore_records],
            )

    def index_documents(
        self,
        documents: list[Document],
        source: str,
        ingestion_source: str | None = None,
    ) -> int:
        """Replace the indexed chunks for one source document."""
        chunks, ids = self._prepare_chunks(
            documents,
            source=source,
            ingestion_source=ingestion_source,
        )

        where = (
            {
                "$and": [
                    {"source": source},
                    {"ingestion_source": ingestion_source},
                ]
            }
            if ingestion_source is not None
            else {"source": source}
        )
        existing = self.store.get(
            where=where,
            include=["documents", "metadatas", "embeddings"],
        )
        existing_records = self._records_from_get(existing)
        existing_ids = [record[0] for record in existing_records]

        if len(existing_ids) == len(ids) and set(existing_ids) == set(ids):
            return len(chunks)

        embeddings = [
            self._to_embedding_list(vec)
            for vec in self.embeddings.embed_documents(
                [chunk.page_content for chunk in chunks]
            )
        ]
        if len(embeddings) != len(chunks):
            raise ValueError(
                "Embedding count did not match document chunk count."
            )

        upserted_ids: list[str] = []
        deleted_records: list[tuple[str, str, dict, list[float]]] = []
        try:
            if existing_ids:
                self.store.delete(ids=existing_ids)
                deleted_records = existing_records

            self._upsert_records(
                ids=ids,
                embeddings=embeddings,
                documents=[chunk.page_content for chunk in chunks],
                metadatas=[dict(chunk.metadata) for chunk in chunks],
            )
            upserted_ids.extend(ids)
        except Exception:
            try:
                self._rollback_records(upserted_ids, deleted_records)
            except Exception:
                pass
            raise

        return len(chunks)

    def sync_documents(
        self,
        documents_by_source: dict[str, list[Document]],
        ingestion_source: str,
    ) -> dict[str, int]:
        """
        Synchronize one managed ingestion source within this collection.

        Unchanged documents are skipped, modified or added documents are
        updated, deleted documents from the same ingestion source are removed,
        and vectors belonging to other ingestion sources are preserved.
        Embeddings are computed before mutating the collection, and partial
        write failures roll back deleted or upserted records.
        """
        if not ingestion_source.strip():
            raise ValueError("Ingestion source must not be empty.")

        if not documents_by_source:
            raise ValueError("Cannot synchronize an empty document set.")

        prepared: dict[str, tuple[list[Document], list[str]]] = {}
        for source, documents in documents_by_source.items():
            prepared[source] = self._prepare_chunks(
                documents,
                source=source,
                ingestion_source=ingestion_source,
            )

        existing = self.store.get(
            where={"ingestion_source": ingestion_source},
            include=["documents", "metadatas", "embeddings"],
        )
        existing_by_source: dict[
            str, list[tuple[str, str, dict, list[float]]]
        ] = {}
        for record in self._records_from_get(existing):
            src = str(record[2].get("source", ""))
            existing_by_source.setdefault(src, []).append(record)

        deleted_sources = sorted(set(existing_by_source) - set(prepared))
        records_to_delete: list[tuple[str, str, dict, list[float]]] = []
        for source in deleted_sources:
            records_to_delete.extend(existing_by_source[source])

        added = 0
        updated = 0
        unchanged = 0
        upsert_plan: list[tuple[list[Document], list[str]]] = []

        for source, (chunks, ids) in prepared.items():
            managed_records = existing_by_source.get(source, [])
            managed_ids = [record[0] for record in managed_records]

            # Clean up any legacy untagged chunks for an active source without
            # touching vectors tagged by a different ingestion source.
            all_for_source = self.store.get(
                where={"source": source},
                include=["documents", "metadatas", "embeddings"],
            )
            legacy_records = [
                record
                for record in self._records_from_get(all_for_source)
                if "ingestion_source" not in record[2]
            ]
            if legacy_records:
                records_to_delete.extend(legacy_records)

            if len(managed_ids) == len(ids) and set(managed_ids) == set(ids):
                unchanged += 1
                continue

            if managed_records:
                records_to_delete.extend(managed_records)
                updated += 1
            else:
                added += 1

            upsert_plan.append((chunks, ids))

        # Precompute all embeddings before mutating Chroma so an embedding
        # failure leaves the existing collection untouched.
        texts_to_embed = [
            chunk.page_content
            for chunks, _ids in upsert_plan
            for chunk in chunks
        ]
        all_embeddings: list[list[float]] = []
        if texts_to_embed:
            raw_embeddings = self.embeddings.embed_documents(texts_to_embed)
            all_embeddings = [
                self._to_embedding_list(vec) for vec in raw_embeddings
            ]
            if len(all_embeddings) != len(texts_to_embed):
                raise ValueError(
                    "Embedding count did not match document chunk count."
                )

        # Deduplicate delete records by ID while preserving order.
        unique_delete_records: dict[
            str, tuple[str, str, dict, list[float]]
        ] = {}
        for record in records_to_delete:
            unique_delete_records.setdefault(record[0], record)
        restore_records = list(unique_delete_records.values())
        ids_to_delete = [record[0] for record in restore_records]

        deleted_applied = False
        upserted_ids: list[str] = []

        try:
            if ids_to_delete:
                self.store.delete(ids=ids_to_delete)
                deleted_applied = True

            offset = 0
            for chunks, ids in upsert_plan:
                batch_embeddings = all_embeddings[offset : offset + len(chunks)]
                offset += len(chunks)
                self._upsert_records(
                    ids=ids,
                    embeddings=batch_embeddings,
                    documents=[chunk.page_content for chunk in chunks],
                    metadatas=[dict(chunk.metadata) for chunk in chunks],
                )
                upserted_ids.extend(ids)
        except Exception:
            try:
                self._rollback_records(
                    upserted_ids,
                    restore_records if deleted_applied else [],
                )
            except Exception:
                pass
            raise

        return {
            "added": added,
            "updated": updated,
            "unchanged": unchanged,
            "deleted": len(deleted_sources),
        }

    @traceable(name="chroma_vector_store.search", run_type="retriever")
    def search(
        self,
        query: str,
        k: int = 4,
    ) -> list[Document]:
        """Return the most semantically similar chunks."""
        if not query.strip():
            raise ValueError("Search query must not be empty.")

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        return self.store.similarity_search(query, k=k)

    def count(self) -> int:
        """Return the number of chunks in this collection."""
        return self.store._collection.count()