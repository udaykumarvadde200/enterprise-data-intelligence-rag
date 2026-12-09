from typing import Protocol, runtime_checkable

from langchain_core.documents import Document

from app.auth.rbac import filter_authorized_documents
from app.core.langsmith import traceable
from app.rag.context_filter import ContextFilter
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.multi_query_generator import MultiQueryGenerator
from app.rag.rrf import ReciprocalRankFusion


@runtime_checkable
class DocumentReranker(Protocol):
    """Structural interface for reranking candidate documents."""

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 5,
    ) -> list[Document]:
        ...


@runtime_checkable
class QueryGenerator(Protocol):
    """Structural interface for query expansion / multi-query generation."""

    def generate(self, question: str) -> list[str]:
        ...


class RetrievalPipeline:
    """Generate queries, retrieve, fuse, rerank, and filter evidence."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: DocumentReranker,
        context_filter: ContextFilter | None = None,
        candidate_k: int = 10,
        rerank_k: int = 5,
        query_generator: QueryGenerator | None = None,
        query_fusion: ReciprocalRankFusion | None = None,
        dedup_before_rerank: bool = False,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")
        if rerank_k <= 0:
            raise ValueError("rerank_k must be greater than zero.")

        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.context_filter = context_filter or ContextFilter()
        self.query_generator = query_generator or MultiQueryGenerator()
        self.query_fusion = query_fusion or ReciprocalRankFusion()
        self.candidate_k = candidate_k
        self.rerank_k = rerank_k
        self.dedup_before_rerank = dedup_before_rerank

    @staticmethod
    def _deduplicate_by_content(documents: list[Document]) -> list[Document]:
        unique: list[Document] = []
        seen: set[str] = set()
        for document in documents:
            identity = document.page_content.strip()
            if not identity or identity in seen:
                continue
            seen.add(identity)
            unique.append(document)
        return unique

    @traceable(name="retrieval_pipeline.search", run_type="retriever")
    def search(
        self,
        query: str,
        user_role: str | None = None,
    ) -> list[Document]:
        if not query.strip():
            raise ValueError("Query must not be empty.")

        queries = self.query_generator.generate(query)

        ranked_lists = [
            self.hybrid_retriever.search(
                generated_query,
                top_k=self.candidate_k,
            )
            for generated_query in queries
        ]

        candidates = self.query_fusion.fuse(
            ranked_lists,
            top_k=self.candidate_k,
        )

        if self.dedup_before_rerank:
            candidates = self._deduplicate_by_content(candidates)

        if not candidates:
            return []

        reranked = self.reranker.rerank(
            query,
            candidates,
            top_k=self.rerank_k,
        )

        authorized = filter_authorized_documents(reranked, user_role)
        return self.context_filter.filter(authorized)