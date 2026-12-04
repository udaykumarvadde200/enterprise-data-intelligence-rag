
from uuid import uuid4

import pytest

from app.db.connection import DatabaseConnection
from app.db.migrations import MigrationRunner
from app.memory.long_term_memory import LongTermMemory
from tests.conftest import create_test_database, drop_test_database


@pytest.fixture
def postgres_memory(real_postgres_server):
    """Run against a unique isolated test database on the ephemeral server."""
    dbname = create_test_database(real_postgres_server, prefix="rag_mem_")
    db = DatabaseConnection(
        host=real_postgres_server["host"],
        port=real_postgres_server["port"],
        dbname=dbname,
        user=real_postgres_server["admin_user"],
        password=real_postgres_server["admin_password"],
        min_size=1,
        max_size=3,
    )
    try:
        MigrationRunner(db=db).apply_migrations()
        memory = LongTermMemory(db=db)
        memory.initialize()

        user_id = f"pytest-user-{uuid4().hex}"
        memory_key = f"pytest-memory-{uuid4().hex}"

        try:
            yield memory, user_id, memory_key
        finally:
            memory.delete(user_id, memory_key)
    finally:
        db.close()
        drop_test_database(real_postgres_server, dbname)


def test_postgres_memory_fixture_uses_isolated_database(
    postgres_memory, real_postgres_server
):
    memory, _, _ = postgres_memory
    with memory.db.connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database();")
            current_db = cur.fetchone()[0]

    assert current_db.startswith("rag_mem_")
    assert current_db != "enterprise_rag"
    assert memory.db.validate_config().port == real_postgres_server["port"]


def test_postgres_memory_persists_and_updates(postgres_memory):
    memory, user_id, memory_key = postgres_memory
    marker = uuid4().hex

    memory.save(user_id, memory_key, f"{marker} original")

    results = memory.search(user_id, marker)
    matching = [
        item for item in results if item["memory_key"] == memory_key
    ]

    assert len(matching) == 1
    assert matching[0]["memory_value"] == f"{marker} original"

    memory.save(user_id, memory_key, f"{marker} updated")

    results = memory.search(user_id, marker)
    matching = [
        item for item in results if item["memory_key"] == memory_key
    ]

    assert len(matching) == 1
    assert matching[0]["memory_value"] == f"{marker} updated"


def test_postgres_memory_is_isolated_between_users(postgres_memory):
    memory, user_a, memory_key = postgres_memory
    user_b = f"pytest-user-{uuid4().hex}"
    marker = uuid4().hex

    try:
        memory.save(user_a, memory_key, f"{marker} private value")

        user_a_results = memory.search(user_a, marker)
        user_b_results = memory.search(user_b, marker)

        assert any(
            item["memory_key"] == memory_key
            for item in user_a_results
        )
        assert not any(
            item["memory_key"] == memory_key
            for item in user_b_results
        )
    finally:
        memory.delete(user_b, memory_key)


def test_postgres_memory_deletes_record(postgres_memory):
    memory, user_id, memory_key = postgres_memory
    marker = uuid4().hex

    memory.save(user_id, memory_key, f"{marker} temporary value")

    assert memory.delete(user_id, memory_key) is True
    assert not any(
        item["memory_key"] == memory_key
        for item in memory.search(user_id, marker)
    )
