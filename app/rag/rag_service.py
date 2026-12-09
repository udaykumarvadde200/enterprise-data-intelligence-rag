from app.core.langsmith import traceable
from app.rag.answer_generator import AnswerResult, GroundedAnswerGenerator
from app.rag.retrieval_pipeline import RetrievalPipeline


class RAGService:
    """Coordinate retrieval and grounded answer generation."""

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        answer_generator: GroundedAnswerGenerator,
    ) -> None:
        self.retrieval_pipeline = retrieval_pipeline
        self.answer_generator = answer_generator

    @traceable(name="rag_service.ask", run_type="chain")
    def ask(
        self,
        query: str,
        user_role: str | None = None,
    ) -> AnswerResult:
        if not query.strip():
            raise ValueError("Query must not be empty.")

        if user_role is None:
            documents = self.retrieval_pipeline.search(query)
        else:
            documents = self.retrieval_pipeline.search(query, user_role=user_role)

        return self.answer_generator.generate(
            query=query,
            documents=documents,
        )