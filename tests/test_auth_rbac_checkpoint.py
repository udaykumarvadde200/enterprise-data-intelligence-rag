from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langgraph.checkpoint.base import empty_checkpoint
import pytest

from app.api import main as api_main
from app.auth.jwt_auth import create_access_token, verify_access_token
from app.auth.rbac import (
    filter_authorized_documents,
    format_allowed_roles_metadata,
    is_document_authorized,
    parse_allowed_roles_metadata,
    roles_for_document,
)
from app.memory.postgres_checkpointer import PostgresCheckpointSaver
from app.rag.context_filter import ContextFilter
from app.rag.retrieval_pipeline import RetrievalPipeline


def test_jwt_create_and_verify_roundtrip():
    token = create_access_token(
        user_id="alice",
        role="finance",
        secret="unit-test-secret",
        expires_in_seconds=120,
    )
    user = verify_access_token(token, secret="unit-test-secret")
    assert user.user_id == "alice"
    assert user.role == "finance"
    assert user.authenticated is True


def test_jwt_rejects_expired_and_tampered_tokens(monkeypatch):
    monkeypatch.setattr("app.auth.jwt_auth.time.time", lambda: 1000.0)
    expired = create_access_token(
        user_id="alice",
        role="analyst",
        secret="unit-test-secret",
        expires_in_seconds=10,
    )
    monkeypatch.setattr("app.auth.jwt_auth.time.time", lambda: 1020.0)
    with pytest.raises(ValueError, match="expired"):
        verify_access_token(expired, secret="unit-test-secret")

    valid = create_access_token(
        user_id="alice",
        role="analyst",
        secret="unit-test-secret",
        expires_in_seconds=60,
    )
    with pytest.raises(ValueError, match="signature"):
        verify_access_token(valid, secret="wrong-secret")


def test_rbac_document_filtering_and_metadata():
    assert roles_for_document("hr_leave_policy.txt") == ("admin", "hr")
    assert roles_for_document("fin_refund_policy.txt") == ("admin", "finance")
    assert "viewer" in roles_for_document("ops_disaster_recovery.txt")

    serialized = format_allowed_roles_metadata(["hr", "admin"])
    assert parse_allowed_roles_metadata(serialized) == {"admin", "hr"}

    hr_doc = Document(
        page_content="HR policy",
        metadata={"source": "hr_leave_policy.txt", "allowed_roles": "admin,hr"},
    )
    fin_doc = Document(
        page_content="Finance policy",
        metadata={"source": "fin_refund_policy.txt", "allowed_roles": "admin,finance"},
    )
    ops_doc = Document(
        page_content="Ops policy",
        metadata={"source": "ops_runbook.txt"},
    )

    assert is_document_authorized(hr_doc, "hr") is True
    assert is_document_authorized(hr_doc, "finance") is False
    assert is_document_authorized(hr_doc, "admin") is True
    assert is_document_authorized(ops_doc, "viewer") is True

    filtered = filter_authorized_documents([hr_doc, fin_doc, ops_doc], "finance")
    assert [d.metadata["source"] for d in filtered] == [
        "fin_refund_policy.txt",
        "ops_runbook.txt",
    ]


def test_retrieval_pipeline_enforces_user_role_before_context_filter():
    hr_doc = Document(
        page_content="HR confidential",
        metadata={"source": "hr_leave.txt", "allowed_roles": "admin,hr", "rerank_score": 0.9},
    )
    fin_doc = Document(
        page_content="Finance confidential",
        metadata={"source": "fin_refund.txt", "allowed_roles": "admin,finance", "rerank_score": 0.8},
    )

    query_gen = MagicMock()
    query_gen.generate.return_value = ["refund policy"]
    retriever = MagicMock()
    retriever.search.return_value = [hr_doc, fin_doc]
    fusion = MagicMock()
    fusion.fuse.return_value = [hr_doc, fin_doc]
    reranker = MagicMock()
    reranker.rerank.return_value = [hr_doc, fin_doc]

    pipeline = RetrievalPipeline(
        query_generator=query_gen,
        hybrid_retriever=retriever,
        query_fusion=fusion,
        reranker=reranker,
        context_filter=ContextFilter(max_chunks=5, max_characters=5000),
    )

    results = pipeline.search("refund policy", user_role="finance")
    assert [d.metadata["source"] for d in results] == ["fin_refund.txt"]


def test_api_auth_required_and_rbac_documents_filtering(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("JWT_SECRET", "api-test-secret")
    monkeypatch.setenv("ALLOW_DEV_TOKEN_ISSUE", "true")
    monkeypatch.setattr(api_main, "DOCUMENTS_DIR", tmp_path)

    (tmp_path / "hr_benefits.txt").write_text("HR content", encoding="utf-8")
    (tmp_path / "fin_budget.txt").write_text("Finance content", encoding="utf-8")
    (tmp_path / "ops_guide.txt").write_text("Ops content", encoding="utf-8")

    client = TestClient(api_main.app)

    # Health check stays public
    assert client.get("/health").status_code == 200

    # Protected endpoints reject unauthenticated callers when AUTH_REQUIRED=true
    assert client.get("/documents").status_code == 401
    assert client.post("/ask", json={"question": "hello"}).status_code == 401

    # Issue a finance token via /auth/token
    token_resp = client.post(
        "/auth/token",
        json={"user_id": "bob", "role": "finance"},
    )
    assert token_resp.status_code == 200
    token = token_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # /documents filters out hr_benefits.txt for finance role
    docs_resp = client.get("/documents", headers=headers)
    assert docs_resp.status_code == 200
    filenames = [item["filename"] for item in docs_resp.json()["documents"]]
    assert filenames == ["fin_budget.txt", "ops_guide.txt"]

    # /documents/upload rejects finance role (admin/analyst only)
    upload_resp = client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert upload_resp.status_code == 403

    # /ask enforces token user_id & role
    with patch.object(api_main.workflow, "ask", return_value={"answer": "ok", "result": {}}) as mock_ask:
        ask_resp = client.post(
            "/ask",
            headers=headers,
            json={"question": "What is the budget?", "user_id": "spoofed-user"},
        )
        assert ask_resp.status_code == 200
        mock_ask.assert_called_once_with(
            "What is the budget?",
            thread_id="default",
            user_id="bob",
            user_role="finance",
        )


def test_postgres_checkpointer_memory_fallback_and_sql_persistence():
    # Fallback to MemorySaver when pool is None
    mock_db_no_pool = MagicMock()
    mock_db_no_pool._pool = None
    saver = PostgresCheckpointSaver(mock_db_no_pool)

    config = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
    cp = empty_checkpoint()
    saved_cfg = saver.put(config, cp, {"source": "input", "step": 0, "parents": {}}, {})
    loaded = saver.get_tuple(saved_cfg)
    assert loaded is not None
    assert loaded.checkpoint["id"] == cp["id"]

    # PostgreSQL path with mocked cursor/connection
    checkpoints_store: dict[tuple[str, str, str], tuple] = {}
    writes_store: list[tuple] = []

    class FakeCursor:
        def __init__(self):
            self._results = []
            self._one = None

        def execute(self, query, params=()):
            q = " ".join(query.split())
            if "to_regclass" in q:
                self._one = (True,)
            elif q.startswith("INSERT INTO app_internal.langgraph_checkpoints"):
                tid, cns, cid, pid, ctype, cdata, mtype, mdata = params
                checkpoints_store[(tid, cns, cid)] = (cid, pid, ctype, cdata, mtype, mdata)
            elif q.startswith("INSERT INTO app_internal.langgraph_checkpoint_writes"):
                writes_store.append(params)
            elif "FROM app_internal.langgraph_checkpoints" in q and "WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s" in q:
                row = checkpoints_store.get(params)
                self._one = row
            elif "FROM app_internal.langgraph_checkpoint_writes" in q:
                tid, cns, cid = params
                self._results = [
                    (task_id, ch, vt, vd)
                    for (rtid, rcns, rcid, task_id, _idx, ch, vt, vd) in writes_store
                    if (rtid, rcns, rcid) == (tid, cns, cid)
                ]

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._results

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConn:
        def cursor(self):
            return FakeCursor()

        def commit(self):
            return None

    class FakeDB:
        _pool = object()

        @contextmanager
        def connect(self):
            yield FakeConn()

    pg_saver = PostgresCheckpointSaver(FakeDB())
    pg_cfg = pg_saver.put(config, cp, {"source": "input", "step": 1, "parents": {}}, {})
    pg_saver.put_writes(pg_cfg, [("messages", ["hi"])], task_id="task-1")
    pg_tuple = pg_saver.get_tuple(pg_cfg)
    assert pg_tuple is not None
    assert pg_tuple.checkpoint["id"] == cp["id"]
    assert pg_tuple.metadata["step"] == 1
    assert pg_tuple.pending_writes == [("task-1", "messages", ["hi"])]


def test_password_hashing_and_supabase_google_oauth_flow(monkeypatch, tmp_path):
    from app.auth.user_store import hash_password, verify_password

    pw_hash = hash_password("StrongPass123!")
    assert verify_password("StrongPass123!", pw_hash) is True
    assert verify_password("wrong-pass", pw_hash) is False

    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("SUPABASE_URL", "https://demo-proj.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "anon-key-123")
    monkeypatch.setenv("SUPABASE_DEFAULT_ROLE", "analyst")
    monkeypatch.setenv("STREAMLIT_APP_URL", "http://127.0.0.1:8501")
    monkeypatch.setattr(api_main, "DOCUMENTS_DIR", tmp_path)
    (tmp_path / "ops_guide.txt").write_text("Ops", encoding="utf-8")

    client = TestClient(api_main.app)

    cfg = client.get("/auth/config").json()
    assert cfg["supabase_enabled"] is True
    assert "provider=google" in cfg["google_oauth_url"]
    assert "https://demo-proj.supabase.co/auth/v1/authorize" in cfg["google_oauth_url"]

    fake_sb_resp = MagicMock()
    fake_sb_resp.status_code = 200
    fake_sb_resp.json.return_value = {
        "id": "uuid-123",
        "email": "alice@gmail.com",
        "app_metadata": {"role": "finance"},
    }
    with patch("app.auth.supabase_auth.requests.get", return_value=fake_sb_resp):
        sess = client.post(
            "/auth/supabase/session",
            json={"access_token": "sb-google-oauth-token-xyz"},
        )
        assert sess.status_code == 200
        assert sess.json()["user_id"] == "alice@gmail.com"
        assert sess.json()["role"] == "finance"

        docs = client.get(
            "/documents",
            headers={"Authorization": "Bearer sb-google-oauth-token-xyz"},
        )
        assert docs.status_code == 200
        assert docs.json()["count"] == 1

