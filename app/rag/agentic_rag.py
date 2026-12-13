from dataclasses import dataclass, field
from enum import Enum
import json
import logging
import os
from typing import Any

from langchain_core.documents import Document

from app.core.langsmith import traceable
from app.llm.ollama_client import OllamaClient
from app.rag.answer_generator import AnswerResult
from app.rag.rag_service import RAGService


logger = logging.getLogger(__name__)


class GradeStatus(str, Enum):
    """Explicit tri-state retrieval relevance grading outcome."""

    SUFFICIENT = "SUFFICIENT"
    INSUFFICIENT = "INSUFFICIENT"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class GradeResult:
    """Structured result returned by RetrievalGrader."""

    status: GradeStatus
    reason: str = ""
    raw_error: str | None = None

    @property
    def sufficient(self) -> bool | None:
        if self.status is GradeStatus.SUFFICIENT:
            return True
        if self.status is GradeStatus.INSUFFICIENT:
            return False
        return None


def agentic_rag_enabled() -> bool:
    raw = os.getenv("AGENTIC_RAG_ENABLED", "true").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def agentic_rag_max_retries() -> int:
    raw = os.getenv("AGENTIC_RAG_MAX_RETRIES", "1").strip()
    try:
        return max(0, min(3, int(raw)))
    except ValueError:
        return 1


@dataclass
class AgenticTrace:
    """Telemetry for one bounded CRAG-style Agentic RAG execution."""

    enabled: bool
    attempts: int = 1
    retried: bool = False
    queries_tried: list[str] = field(default_factory=list)
    initial_grade_sufficient: bool | None = True
    initial_grade_status: str = GradeStatus.SUFFICIENT.value
    final_grade_status: str = GradeStatus.SUFFICIENT.value
    grade_reason: str = ""
    grader_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "attempts": self.attempts,
            "retried": self.retried,
            "queries_tried": list(self.queries_tried),
            "initial_grade_sufficient": self.initial_grade_sufficient,
            "initial_grade_status": self.initial_grade_status,
            "final_grade_status": self.final_grade_status,
            "grade_reason": self.grade_reason,
            "grader_error": self.grader_error,
        }


class RetrievalGrader:
    """Grade whether retrieved chunks contain enough evidence to answer."""

    def __init__(self, llm: OllamaClient | None = None) -> None:
        self.llm = llm or OllamaClient(response_format="json")

    @traceable(name="retrieval_grader.grade", run_type="chain")
    def grade(
        self,
        query: str,
        documents: list[Document],
    ) -> GradeResult:
        if not documents:
            return GradeResult(
                status=GradeStatus.INSUFFICIENT,
                reason="No documents retrieved.",
            )

        snippets = []
        for idx, doc in enumerate(documents[:4], start=1):
            src = str((doc.metadata or {}).get("source", f"doc_{idx}"))
            text = doc.page_content.strip().replace("\n", " ")[:400]
            snippets.append(f"[{idx}] ({src}): {text}")

        prompt = (
            "You are a strict retrieval relevance grader.\n"
            f"QUESTION: {query}\n\n"
            "RETRIEVED SNIPPETS:\n"
            + "\n".join(snippets)
            + "\n\nDo these snippets contain relevant facts that directly help "
            "answer the QUESTION? Return ONLY JSON: "
            '{"sufficient": true or false, "reason": "<one short sentence>"}'
        )
        try:
            raw = self.llm.invoke(prompt)
        except Exception as exc:
            logger.warning(
                "Retrieval grader failed (%s); returning UNKNOWN.",
                type(exc).__name__,
            )
            return GradeResult(
                status=GradeStatus.UNKNOWN,
                reason="Grader invocation failed; relevance unknown.",
                raw_error=f"{type(exc).__name__}: {exc}",
            )

        if not isinstance(raw, str) or not raw.strip():
            logger.warning("Retrieval grader returned empty/non-text output; returning UNKNOWN.")
            return GradeResult(
                status=GradeStatus.UNKNOWN,
                reason="Grader returned an empty or non-text response.",
                raw_error="empty_or_non_text_response",
            )

        try:
            data = json.loads(raw.strip())
        except json.JSONDecodeError as exc:
            logger.warning("Retrieval grader returned invalid JSON; returning UNKNOWN.")
            return GradeResult(
                status=GradeStatus.UNKNOWN,
                reason="Grader returned invalid JSON; relevance unknown.",
                raw_error=f"JSONDecodeError: {exc}",
            )

        if not isinstance(data, dict):
            logger.warning("Retrieval grader returned non-object JSON; returning UNKNOWN.")
            return GradeResult(
                status=GradeStatus.UNKNOWN,
                reason="Grader JSON payload was not an object.",
                raw_error="non_object_json",
            )

        if "sufficient" not in data or type(data["sufficient"]) is not bool:
            logger.warning(
                "Retrieval grader response missing boolean 'sufficient' field; returning UNKNOWN."
            )
            return GradeResult(
                status=GradeStatus.UNKNOWN,
                reason="Grader response missing valid boolean 'sufficient' field.",
                raw_error="missing_or_invalid_sufficient",
            )

        reason = str(data.get("reason", "")).strip()
        status = GradeStatus.SUFFICIENT if data["sufficient"] else GradeStatus.INSUFFICIENT
        return GradeResult(status=status, reason=reason)


class QueryReformulator:
    """Rewrite an underperforming query into a sharper enterprise search query."""

    def __init__(self, llm: OllamaClient | None = None) -> None:
        self.llm = llm or OllamaClient()

    @traceable(name="query_reformulator.reformulate", run_type="chain")
    def reformulate(
        self,
        original_query: str,
        previous_queries: list[str],
        grade_reason: str = "",
    ) -> str:
        tried = "\n".join(f"- {q}" for q in previous_queries)
        prompt = (
            "Rewrite the user's question into a concise, keyword-rich search "
            "query for enterprise policy, HR, finance, legal, engineering, and "
            "operations documents. Do NOT answer the question. Return ONLY the "
            "rewritten search query on one line.\n\n"
            f"Original question: {original_query}\n"
            f"Previous queries that missed:\n{tried}\n"
            + (f"Why previous retrieval missed: {grade_reason}\n" if grade_reason else "")
            + "Rewritten search query:"
        )
        try:
            rewritten = str(self.llm.invoke(prompt)).strip().strip('"\'')
            first_line = rewritten.splitlines()[0].strip() if rewritten else ""
            if first_line and first_line not in previous_queries:
                return first_line
        except Exception:
            logger.debug("Query reformulation failed; keeping original query.")
        return original_query


class AgenticRAGService:
    """
    Bounded CRAG-style corrective retrieval wrapper around RAGService:
    retrieve -> grade relevance (SUFFICIENT / INSUFFICIENT / UNKNOWN) ->
    reformulate & retry on INSUFFICIENT (up to max_retries) -> generate.

    When the grader returns UNKNOWN (e.g., timeout or malformed JSON), retrieval
    is NOT silently marked SUFFICIENT; the unknown status is recorded explicitly
    in last_trace, empty retrieval abstains via the answer generator, and
    non-empty candidates remain gated by GroundedAnswerGenerator verification.
    """

    HARD_MAX_RETRIES = 3

    def __init__(
        self,
        rag_service: RAGService,
        grader: RetrievalGrader | None = None,
        reformulator: QueryReformulator | None = None,
        enabled: bool | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.rag_service = rag_service
        self.grader = grader or RetrievalGrader()
        self.reformulator = reformulator or QueryReformulator()
        self._enabled_override = enabled
        self._max_retries_override = max_retries
        self.last_trace: AgenticTrace | None = None

    def _is_enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return agentic_rag_enabled()

    def _max_retries(self) -> int:
        if self._max_retries_override is not None:
            return max(0, min(self.HARD_MAX_RETRIES, self._max_retries_override))
        return agentic_rag_max_retries()

    def _search(self, query: str, user_role: str | None) -> list[Document]:
        pipeline = self.rag_service.retrieval_pipeline
        if user_role is None:
            return pipeline.search(query)
        return pipeline.search(query, user_role=user_role)

    @traceable(name="agentic_rag.ask", run_type="chain")
    def ask(
        self,
        query: str,
        user_role: str | None = None,
    ) -> AnswerResult:
        if not query.strip():
            raise ValueError("Query must not be empty.")

        enabled = self._is_enabled()
        max_retries = self._max_retries() if enabled else 0

        current_query = query.strip()
        queries_tried = [current_query]
        documents = self._search(current_query, user_role)

        initial_sufficient: bool | None = None
        initial_status = "NOT_RUN"
        final_status = "NOT_RUN"
        grade_reason = ""
        grader_error: str | None = None
        attempts = 1
        retried = False

        if enabled and max_retries > 0:
            grade_result = self.grader.grade(query, documents)
            initial_sufficient = grade_result.sufficient
            initial_status = grade_result.status.value
            final_status = grade_result.status.value
            grade_reason = grade_result.reason
            grader_error = grade_result.raw_error

            if grade_result.status is GradeStatus.UNKNOWN:
                logger.warning(
                    "Agentic RAG received UNKNOWN grade (%s); not treating "
                    "retrieval as SUFFICIENT.",
                    grade_result.raw_error or grade_result.reason,
                )

            while (
                grade_result.status is GradeStatus.INSUFFICIENT
                and (attempts - 1) < max_retries
            ):
                next_query = self.reformulator.reformulate(
                    query,
                    queries_tried,
                    grade_reason=grade_result.reason,
                )
                if not next_query or next_query in queries_tried:
                    break
                queries_tried.append(next_query)
                attempts += 1
                retried = True
                candidate_docs = self._search(next_query, user_role)
                if candidate_docs:
                    documents = candidate_docs
                if (attempts - 1) < max_retries:
                    grade_result = self.grader.grade(query, documents)
                    final_status = grade_result.status.value
                    grade_reason = grade_result.reason
                    if grade_result.raw_error:
                        grader_error = grade_result.raw_error
                else:
                    final_status = GradeStatus.UNKNOWN.value if not candidate_docs else "RETRY_EXHAUSTED"

        self.last_trace = AgenticTrace(
            enabled=enabled,
            attempts=attempts,
            retried=retried,
            queries_tried=queries_tried,
            initial_grade_sufficient=initial_sufficient,
            initial_grade_status=initial_status,
            final_grade_status=final_status,
            grade_reason=grade_reason,
            grader_error=grader_error,
        )

        return self.rag_service.answer_generator.generate(
            query=query,
            documents=documents,
        )
