from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True)
class RetrievalConfig:
    """Central configuration for chunking, hybrid retrieval, reranking, and filtering."""

    chunk_size: int = 800
    chunk_overlap: int = 150
    persist_directory: str = "chroma_db"
    collection_name: str = "enterprise_knowledge"
    embedding_model: str = "nomic-embed-text"
    dense_k: int = 10
    sparse_k: int = 10
    fusion_k: int = 60
    candidate_k: int = 10
    rerank_k: int = 5
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    rerank_batch_size: int = 8
    rerank_max_length: int = 512
    max_chunks: int = 5
    max_characters: int = 6000
    min_score: float | None = -8.0
    multi_query_alternatives: int = 0
    dedup_before_rerank: bool = False

    def __post_init__(self) -> None:
        positive_int_fields = (
            "chunk_size",
            "dense_k",
            "sparse_k",
            "fusion_k",
            "candidate_k",
            "rerank_k",
            "rerank_batch_size",
            "rerank_max_length",
            "max_chunks",
            "max_characters",
        )
        for field_name in positive_int_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")

        if (
            isinstance(self.chunk_overlap, bool)
            or not isinstance(self.chunk_overlap, int)
            or self.chunk_overlap < 0
        ):
            raise ValueError("chunk_overlap must be a non-negative integer.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        if (
            isinstance(self.multi_query_alternatives, bool)
            or not isinstance(self.multi_query_alternatives, int)
            or self.multi_query_alternatives < 0
        ):
            raise ValueError(
                "multi_query_alternatives must be a non-negative integer."
            )

        if self.min_score is not None and (
            isinstance(self.min_score, bool)
            or not isinstance(self.min_score, Real)
            or not math.isfinite(self.min_score)
        ):
            raise ValueError("min_score must be a finite number or None.")

        if not self.persist_directory.strip():
            raise ValueError("persist_directory must not be empty.")
        if not self.collection_name.strip():
            raise ValueError("collection_name must not be empty.")
        if not self.embedding_model.strip():
            raise ValueError("embedding_model must not be empty.")
        if not self.reranker_model.strip():
            raise ValueError("reranker_model must not be empty.")
