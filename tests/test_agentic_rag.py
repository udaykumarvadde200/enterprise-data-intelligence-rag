from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.rag.agentic_rag import AgenticRAGService, QueryReformulator, RetrievalGrader
from app.rag.answer_generator import AnswerResult
from app.rag.rag_service import RAGService


def test_agentic_rag_skips_retry_when_initial_retrieval_sufficient():
    doc = Document(page_content="Employees accrue 22 vacation days.", metadata={"source": "hr_leave_policy.txt"})
    pipeline = MagicMock()
    pipeline.search.return_value = [doc]
    generator = MagicMock()
    generator.generate.return_value = AnswerResult(answer="22 days [S1]", sources=[{"id": "S1", "source": "hr_leave_policy.txt"}], citation_ids=["S1"])

    grader_llm = MagicMock()
    grader_llm.invoke.return_value = '{"sufficient": true, "reason": "Directly states 22 days."}'
    reformulator_llm = MagicMock()

    service = AgenticRAGService(
        rag_service=RAGService(retrieval_pipeline=pipeline, answer_generator=generator),
        grader=RetrievalGrader(llm=grader_llm),
        reformulator=QueryReformulator(llm=reformulator_llm),
        enabled=True,
        max_retries=1,
    )

    result = service.ask("How many vacation days?", user_role="hr")
    assert result.answer == "22 days [S1]"
    assert service.last_trace is not None
    assert service.last_trace.attempts == 1
    assert service.last_trace.retried is False
    pipeline.search.assert_called_once_with("How many vacation days?", user_role="hr")
    reformulator_llm.invoke.assert_not_called()


def test_agentic_rag_reformulates_and_retries_when_initial_retrieval_misses():
    bad_doc = Document(page_content="Unrelated office snack policy.", metadata={"source": "ops_general.txt"})
    good_doc = Document(page_content="Purchase invoices must be retained for 7 years.", metadata={"source": "legal_retention_schedule.txt"})

    pipeline = MagicMock()
    pipeline.search.side_effect = [[bad_doc], [good_doc]]
    generator = MagicMock()
    generator.generate.return_value = AnswerResult(
        answer="Purchase invoices must be retained for 7 years [S1].",
        sources=[{"id": "S1", "source": "legal_retention_schedule.txt"}],
        citation_ids=["S1"],
    )

    grader_llm = MagicMock()
    grader_llm.invoke.return_value = '{"sufficient": false, "reason": "Does not mention bill retention."}'
    reformulator_llm = MagicMock()
    reformulator_llm.invoke.return_value = "purchase invoice retention schedule years"

    service = AgenticRAGService(
        rag_service=RAGService(retrieval_pipeline=pipeline, answer_generator=generator),
        grader=RetrievalGrader(llm=grader_llm),
        reformulator=QueryReformulator(llm=reformulator_llm),
        enabled=True,
        max_retries=1,
    )

    result = service.ask("How long do we keep supplier bills?", user_role="analyst")
    assert "7 years" in result.answer
    assert service.last_trace is not None
    assert service.last_trace.attempts == 2
    assert service.last_trace.retried is True
    assert service.last_trace.initial_grade_sufficient is False
    assert service.last_trace.queries_tried == [
        "How long do we keep supplier bills?",
        "purchase invoice retention schedule years",
    ]
    assert pipeline.search.call_count == 2
    pipeline.search.assert_any_call("How long do we keep supplier bills?", user_role="analyst")
    pipeline.search.assert_any_call("purchase invoice retention schedule years", user_role="analyst")
    generator.generate.assert_called_once_with(
        query="How long do we keep supplier bills?",
        documents=[good_doc],
    )


def test_agentic_rag_disabled_runs_single_pass():
    doc = Document(page_content="RPO is 5 minutes.", metadata={"source": "ops_disaster_recovery.txt"})
    pipeline = MagicMock()
    pipeline.search.return_value = [doc]
    generator = MagicMock()
    generator.generate.return_value = AnswerResult(answer="RPO is 5 minutes [S1].", sources=[], citation_ids=["S1"])
    grader_llm = MagicMock()

    service = AgenticRAGService(
        rag_service=RAGService(retrieval_pipeline=pipeline, answer_generator=generator),
        grader=RetrievalGrader(llm=grader_llm),
        enabled=False,
        max_retries=2,
    )

    service.ask("What is RPO?")
    assert service.last_trace is not None
    assert service.last_trace.enabled is False
    assert service.last_trace.attempts == 1
    assert service.last_trace.retried is False
    grader_llm.invoke.assert_not_called()
