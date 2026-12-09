from langchain_core.documents import Document

from app.core.langsmith import traceable


class CrossEncoderReranker:
    """Rerank documents using a local cross-encoder classification model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        model=None,
        batch_size: int = 8,
        max_length: int = 512,
        local_files_only: bool = False,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length must be a positive integer.")

        self.model_name = model_name
        self.model = model
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = None
        self.torch = None
        self.device = None

        # An injected fake model keeps unit tests independent of downloads.
        if model is None:
            try:
                import torch
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "Install torch and transformers to use cross-encoder reranking."
                ) from exc

            self.torch = torch
            self.device = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=local_files_only,
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                local_files_only=local_files_only,
            )
            self.model.to(self.device)
            self.model.eval()

    def _predict_scores(
        self,
        query: str,
        documents: list[Document],
    ) -> list[float]:
        pairs = [
            (query, document.page_content)
            for document in documents
        ]

        # Supports injected fake models used in unit tests.
        if self.tokenizer is None:
            return [
                float(score)
                for score in self.model.predict(pairs)
            ]

        scores = []

        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            encoded = self.tokenizer(
                [pair[0] for pair in batch],
                [pair[1] for pair in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {
                key: value.to(self.device)
                for key, value in encoded.items()
            }

            with self.torch.inference_mode():
                output = self.model(**encoded)
                logits = output.logits

            if getattr(logits, "ndim", 0) > 1 and logits.shape[-1] == 1:
                logits = logits.squeeze(-1)

            batch_scores = (
                logits.detach().float().cpu().reshape(-1).tolist()
            )
            scores.extend(float(score) for score in batch_scores)

        return scores

    @traceable(name="cross_encoder_reranker.rerank", run_type="chain")
    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 5,
    ) -> list[Document]:
        if not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not documents:
            return []

        scores = self._predict_scores(query, documents)

        if len(scores) != len(documents):
            raise ValueError(
                "The reranker returned an unexpected number of scores."
            )

        ranked = sorted(
            enumerate(zip(documents, scores)),
            key=lambda item: (-float(item[1][1]), item[0]),
        )

        results = []

        for _index, (document, score) in ranked[:top_k]:
            metadata = dict(document.metadata)
            metadata["rerank_score"] = float(score)

            results.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )

        return results