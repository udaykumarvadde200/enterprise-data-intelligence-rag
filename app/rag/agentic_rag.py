from dataclasses import dataclass, field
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
    """Telemetry for one Agentic RAG execution."""

    enabled: bool
    attempts: int = 1
    retried: bool = False
    queries_tried: list[str] = field(default_factory=list)
    initial_grade_sufficient: bool = True
    grade_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "attempts": self.attempts,
            "retried": self.retried,
            "queries_tried": list(self.queries_tried),
            "initial_grade_sufficient": self.initial_grade_sufficient,
            "grade_reason": self.grade_reason,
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
    ) -> tuple[bool, str]:
        if not documents:
            return False, "No documents retrieved."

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
            data = json.loads(str(raw).strip())
            sufficient = data.get("sufficient")
            reason = str(data.get("reason", "")).strip()
            if isinstance(sufficient, bool):
                return sufficient, reason
        except Exception:
            logger.debug("Retrieval grader fallback to sufficient=True.")
        return True, "Grader unavailable; proceeding with retrieved evidence."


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
    Bounded CRAG / Self-RAG wrapper around RAGService:
    retrieve -> grade relevance -> reformulate & retry (up to max_retries) -> generate.
    """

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
            return max(0, self._max_retries_override)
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

        initial_sufficient = True
        grade_reason = ""
        attempts = 1
        retried = False

        if enabled and max_retries > 0:
            sufficient, reason = self.grader.grade(query, documents)
            initial_sufficient = sufficient
            grade_reason = reason

            while not sufficient and (attempts - 1) < max_retries:
                next_query = self.reformulator.reformulate(
                    query,
                    queries_tried,
                    grade_reason=reason,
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
                    sufficient, reason = self.grader.grade(query, documents)

        self.last_trace = AgenticTrace(
            enabled=enabled,
            attempts=attempts,
            retried=retried,
            queries_tried=queries_tried,
            initial_grade_sufficient=initial_sufficient,
            grade_reason=grade_reason,
        )

        return self.rag_service.answer_generator.generate(
            query=query,
            documents=documents,
        )
