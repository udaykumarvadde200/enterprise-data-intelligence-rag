
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.graph.workflow import EnterpriseWorkflow
from tests.test_vector_store import FakeEmbeddings


class FakeRAGService:
    def ask(self, query):
        return SimpleNamespace(
            answer=f"Grounded answer for: {query} [S1]",
            sources=[
                {
                    "id": "S1",
                    "source": "policy.txt",
                    "content": "Employees must protect confidential information.",
                }
            ],
            citation_ids=["S1"],
        )


class FakeSQLPipeline:
    def __init__(self):
        self.conversation_state = SimpleNamespace(status="idle")

    def run(self, question):
        return {
            "status": "success",
            "sql": "SELECT COUNT(*) FROM orders",
            "results": [{"count": 5}],
        }


def make_workflow(monkeypatch):
    workflow = EnterpriseWorkflow(rag_service=FakeRAGService())
    fake_sql = FakeSQLPipeline()

    monkeypatch.setattr(
        workflow,
        "_get_sql_pipeline",
        lambda thread_id, user_id="local-user": fake_sql,
    )

    return workflow


def test_rag_question_uses_rag_service(monkeypatch):
    workflow = make_workflow(monkeypatch)

    result = workflow.ask(
        "Summarize the policy document",
        thread_id="rag-test",
    )

    assert result["route"] == "rag"
    assert result["result"]["status"] == "success"
    assert result["result"]["sources"][0]["source"] == "policy.txt"
    assert "[S1]" in result["answer"]


def test_hybrid_question_returns_sql_and_document_results(monkeypatch):
    workflow = make_workflow(monkeypatch)

    result = workflow.ask(
        "According to the document, how many orders are there?",
        thread_id="hybrid-test",
    )

    assert result["route"] == "hybrid"
    assert result["result"]["route"] == "hybrid"
    assert result["result"]["sql"]["status"] == "success"
    assert result["result"]["rag"]["status"] == "success"
    assert "DATABASE RESULTS" in result["answer"]
    assert "DOCUMENT EVIDENCE" in result["answer"]


def test_hybrid_preserves_usable_rag_evidence_when_sql_returns_zero_rows(
    monkeypatch,
):
    from app.rag.answer_generator import AnswerResult

    class EmptySQLPipeline:
        def __init__(self):
            self.conversation_state = SimpleNamespace(status="idle")

        def run(self, question):
            return {
                "status": "success",
                "sql": "SELECT * FROM orders WHERE product = 'ERR-AUTH-719'",
                "results": [],
            }

    class GroundedPolicyRAG:
        def ask(self, query):
            return AnswerResult(
                answer=(
                    "Repeated invalid privilege escalations trigger diagnostic "
                    "code ERR-AUTH-719 and lock the account for 30 minutes [S1]."
                ),
                sources=[
                    {
                        "id": "S1",
                        "source": "sec_access_control.txt",
                        "content": "Repeated invalid privilege escalations trigger ERR-AUTH-719.",
                    }
                ],
                citation_ids=["S1"],
            )

    wf = EnterpriseWorkflow(rag_service=GroundedPolicyRAG())
    monkeypatch.setattr(
        wf,
        "_get_sql_pipeline",
        lambda thread_id, user_id="local-user": EmptySQLPipeline(),
    )

    out = wf.ask(
        "Compare the policy with the database for ERR-AUTH-719",
        thread_id="hybrid-empty-sql-ok-rag",
    )

    assert out["result"]["route"] == "hybrid"
    assert out["result"]["status"] == "success"
    assert out["result"]["sql"]["status"] == "success"
    assert "no records matched" in out["result"]["sql"]["answer"]
    assert out["result"]["rag"]["status"] == "success"
    assert out["result"]["rag"]["citation_ids"] == ["S1"]
    assert "ERR-AUTH-719" in out["answer"]


def test_hybrid_preserves_abstention_when_sql_empty_and_rag_abstains(
    monkeypatch,
):
    from app.rag.answer_generator import AnswerResult, GroundedAnswerGenerator

    class EmptySQLPipeline:
        def __init__(self):
            self.conversation_state = SimpleNamespace(status="idle")

        def run(self, question):
            return {
                "status": "success",
                "sql": "SELECT * FROM orders WHERE product = 'cafeteria'",
                "results": [],
            }

    class AbstainingRAG:
        def ask(self, query):
            return AnswerResult(
                answer=GroundedAnswerGenerator.ABSTENTION,
                sources=[
                    {
                        "id": "S1",
                        "source": "unrelated.txt",
                        "content": "Unrelated text.",
                    }
                ],
                citation_ids=[],
            )

    wf = EnterpriseWorkflow(rag_service=AbstainingRAG())
    monkeypatch.setattr(
        wf,
        "_get_sql_pipeline",
        lambda thread_id, user_id="local-user": EmptySQLPipeline(),
    )

    out = wf.ask(
        "Compare the policy with the database for cafeteria menu",
        thread_id="hybrid-empty-both",
    )

    assert out["result"]["route"] == "hybrid"
    assert out["result"]["sql"]["status"] == "success"
    assert out["result"]["rag"]["status"] == "insufficient_evidence"
    assert GroundedAnswerGenerator.ABSTENTION in out["answer"]


def test_empty_question_returns_validation_message(monkeypatch):
    workflow = make_workflow(monkeypatch)

    result = workflow.ask("   ", thread_id="empty-test")

    assert result["answer"] == "Please enter a question."
    assert result["error"] == "Empty question."


def test_workflow_chroma_sync_handles_updates_deletes_and_failed_scan(tmp_path, monkeypatch):
    class FakeCrossEncoder:
        def rerank(self, query, documents, top_k=5):
            return [
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "rerank_score": 1.0},
                )
                for doc in documents[:top_k]
            ]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "app.rag.vector_store.OllamaEmbeddings",
        lambda **kwargs: FakeEmbeddings(),
    )
    monkeypatch.setattr(
        "app.graph.workflow.CrossEncoderReranker",
        lambda **kwargs: FakeCrossEncoder(),
    )
    monkeypatch.setattr("app.graph.workflow.OllamaClient", lambda **kwargs: object())

    docs_dir = tmp_path / "data" / "documents"
    (docs_dir / "hr").mkdir(parents=True)
    (docs_dir / "policy.txt").write_text("Initial policy text.", encoding="utf-8")
    (docs_dir / "hr" / "leave.txt").write_text("Annual leave is 20 days.", encoding="utf-8")

    workflow = EnterpriseWorkflow()
    first_service = workflow._get_rag_service()
    vector_store = first_service.retrieval_pipeline.hybrid_retriever.vector_store

    stored = vector_store.store.get(include=["metadatas"])
    assert {meta["source"] for meta in stored["metadatas"]} == {
        "policy.txt",
        "hr/leave.txt",
    }

    # Delete policy.txt, leave hr/leave.txt unchanged, add new.txt.
    (docs_dir / "policy.txt").unlink()
    (docs_dir / "new.txt").write_text("New security guidelines.", encoding="utf-8")
    workflow.refresh_documents()

    second_service = workflow._get_rag_service()
    stored_after = second_service.retrieval_pipeline.hybrid_retriever.vector_store.store.get(
        include=["metadatas"]
    )
    assert {meta["source"] for meta in stored_after["metadatas"]} == {
        "hr/leave.txt",
        "new.txt",
    }

    # Failed scan (empty unreadable txt) must not clear existing Chroma vectors.
    (docs_dir / "broken.txt").write_text("", encoding="utf-8")
    workflow.refresh_documents()
    with pytest.raises(ValueError, match="No extractable text"):
        workflow._get_rag_service()

    stored_after_fail = (
        second_service.retrieval_pipeline.hybrid_retriever.vector_store.store.get(
            include=["metadatas"]
        )
    )
    assert {meta["source"] for meta in stored_after_fail["metadatas"]} == {
        "hr/leave.txt",
        "new.txt",
    }

    # Empty directory scan must not clear existing Chroma vectors either.
    for file_path in list(docs_dir.rglob("*.txt")):
        file_path.unlink()
    workflow.refresh_documents()
    with pytest.raises(FileNotFoundError, match="No supported documents"):
        workflow._get_rag_service()

    stored_after_empty = (
        second_service.retrieval_pipeline.hybrid_retriever.vector_store.store.get(
            include=["metadatas"]
        )
    )
    assert {meta["source"] for meta in stored_after_empty["metadatas"]} == {
        "hr/leave.txt",
        "new.txt",
    }
