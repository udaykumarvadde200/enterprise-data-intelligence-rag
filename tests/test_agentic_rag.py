from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.rag.agentic_rag import (
    AgenticRAGService,
    GradeStatus,
    QueryReformulator,
    RetrievalGrader,
)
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


def test_retrieval_grader_timeout_returns_unknown():
    doc = Document(page_content="Some policy text.", metadata={"source": "policy.txt"})
    grader_llm = MagicMock()
    grader_llm.invoke.side_effect = TimeoutError("Ollama timed out")

    result = RetrievalGrader(llm=grader_llm).grade("What is the policy?", [doc])
    assert result.status is GradeStatus.UNKNOWN
    assert result.sufficient is None
    assert "TimeoutError" in (result.raw_error or "")


def test_retrieval_grader_invalid_json_returns_unknown():
    doc = Document(page_content="Some policy text.", metadata={"source": "policy.txt"})
    grader_llm = MagicMock()
    grader_llm.invoke.return_value = "not valid json {"

    result = RetrievalGrader(llm=grader_llm).grade("What is the policy?", [doc])
    assert result.status is GradeStatus.UNKNOWN
    assert result.sufficient is None
    assert "JSONDecodeError" in (result.raw_error or "")


def test_retrieval_grader_missing_sufficient_field_returns_unknown():
    doc = Document(page_content="Some policy text.", metadata={"source": "policy.txt"})
    grader_llm = MagicMock()
    grader_llm.invoke.return_value = '{"reason": "Forgot sufficient key."}'

    result = RetrievalGrader(llm=grader_llm).grade("What is the policy?", [doc])
    assert result.status is GradeStatus.UNKNOWN
    assert result.sufficient is None
    assert result.raw_error == "missing_or_invalid_sufficient"


def test_retrieval_grader_non_bool_sufficient_returns_unknown():
    doc = Document(page_content="Some policy text.", metadata={"source": "policy.txt"})
    grader_llm = MagicMock()
    grader_llm.invoke.return_value = '{"sufficient": "true", "reason": "Wrong type."}'

    result = RetrievalGrader(llm=grader_llm).grade("What is the policy?", [doc])
    assert result.status is GradeStatus.UNKNOWN
    assert result.sufficient is None


def test_retrieval_grader_empty_documents_returns_insufficient():
    grader_llm = MagicMock()
    result = RetrievalGrader(llm=grader_llm).grade("What is the policy?", [])
    assert result.status is GradeStatus.INSUFFICIENT
    assert result.sufficient is False
    grader_llm.invoke.assert_not_called()


def test_retrieval_grader_relevant_irrelevant_and_mixed_docs():
    rel = Document(page_content="MFA is mandatory for VPN access.", metadata={"source": "sec.txt"})
    irrel = Document(page_content="Cafeteria opens at 8am.", metadata={"source": "ops.txt"})

    llm_rel = MagicMock()
    llm_rel.invoke.return_value = '{"sufficient": true, "reason": "States MFA requirement."}'
    assert RetrievalGrader(llm=llm_rel).grade("Is MFA required?", [rel]).status is GradeStatus.SUFFICIENT

    llm_irrel = MagicMock()
    llm_irrel.invoke.return_value = '{"sufficient": false, "reason": "No MFA info."}'
    assert RetrievalGrader(llm=llm_irrel).grade("Is MFA required?", [irrel]).status is GradeStatus.INSUFFICIENT

    llm_mixed = MagicMock()
    llm_mixed.invoke.return_value = '{"sufficient": true, "reason": "First doc covers MFA."}'
    assert RetrievalGrader(llm=llm_mixed).grade("Is MFA required?", [rel, irrel]).status is GradeStatus.SUFFICIENT


def test_agentic_rag_unknown_grade_is_not_silently_sufficient():
    doc = Document(page_content="Some context.", metadata={"source": "doc.txt"})
    pipeline = MagicMock()
    pipeline.search.return_value = [doc]
    generator = MagicMock()
    generator.generate.return_value = AnswerResult(
        answer="The available sources do not provide enough verified information to answer that question.",
        sources=[{"id": "S1", "source": "doc.txt"}],
        citation_ids=[],
    )
    grader_llm = MagicMock()
    grader_llm.invoke.side_effect = RuntimeError("grader down")
    reformulator_llm = MagicMock()

    service = AgenticRAGService(
        rag_service=RAGService(retrieval_pipeline=pipeline, answer_generator=generator),
        grader=RetrievalGrader(llm=grader_llm),
        reformulator=QueryReformulator(llm=reformulator_llm),
        enabled=True,
        max_retries=2,
    )

    service.ask("What is the rule?")
    trace = service.last_trace
    assert trace is not None
    assert trace.initial_grade_sufficient is None
    assert trace.initial_grade_status == GradeStatus.UNKNOWN.value
    assert trace.final_grade_status == GradeStatus.UNKNOWN.value
    assert trace.retried is False
    assert trace.grader_error is not None
    reformulator_llm.invoke.assert_not_called()


def test_agentic_rag_retry_exhaustion_and_repeated_failure_bounded():
    pipeline = MagicMock()
    pipeline.search.return_value = []
    generator = MagicMock()
    generator.generate.return_value = AnswerResult(
        answer="I don't have enough information in the indexed sources to answer that question."
    )
    grader_llm = MagicMock()
    reformulator_llm = MagicMock()
    reformulator_llm.invoke.side_effect = [
        "retry query one",
        "retry query two",
        "retry query three",
        "retry query four",
    ]

    service = AgenticRAGService(
        rag_service=RAGService(retrieval_pipeline=pipeline, answer_generator=generator),
        grader=RetrievalGrader(llm=grader_llm),
        reformulator=QueryReformulator(llm=reformulator_llm),
        enabled=True,
        max_retries=10,  # Must be hard-capped to HARD_MAX_RETRIES (3).
    )

    service.ask("Missing topic")
    trace = service.last_trace
    assert trace is not None
    assert trace.attempts == 1 + AgenticRAGService.HARD_MAX_RETRIES
    assert trace.retried is True
    assert trace.initial_grade_status == GradeStatus.INSUFFICIENT.value
    assert trace.final_grade_status == GradeStatus.UNKNOWN.value
    assert pipeline.search.call_count == 1 + AgenticRAGService.HARD_MAX_RETRIES
