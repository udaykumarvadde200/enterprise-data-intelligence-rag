from collections.abc import Iterator, Sequence
import logging
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.memory import MemorySaver

from app.db.connection import DatabaseConnection


logger = logging.getLogger(__name__)


class PostgresCheckpointSaver(BaseCheckpointSaver[str]):
    """
    Persistent LangGraph checkpointer backed by app_internal.langgraph_checkpoints.

    Falls back to MemorySaver when the PostgreSQL pool has not been initialized
    (e.g., mocked unit tests without a live database).
    """

    def __init__(
        self,
        db: DatabaseConnection,
        *,
        serde: SerializerProtocol | None = None,
        fallback_in_memory: bool = True,
    ) -> None:
        super().__init__(serde=serde)
        self.db = db
        self._fallback = MemorySaver(serde=serde) if fallback_in_memory else None
        self._pg_ready_checked = False
        self._pg_ready = False

    def _use_postgres(self) -> bool:
        pool = getattr(self.db, "_pool", None)
        if pool is None:
            return False
        if not self._pg_ready_checked:
            try:
                with self.db.connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT to_regclass('app_internal.langgraph_checkpoints') IS NOT NULL;"
                        )
                        row = cur.fetchone()
                self._pg_ready = bool(row and row[0])
            except Exception:
                logger.warning(
                    "app_internal.langgraph_checkpoints unavailable; using MemorySaver fallback."
                )
                self._pg_ready = False
            self._pg_ready_checked = True
        return self._pg_ready

    def _load_writes(
        self,
        cursor,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        cursor.execute(
            """
            SELECT task_id, channel, value_type, value_data
            FROM app_internal.langgraph_checkpoint_writes
            WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s
            ORDER BY task_id, idx;
            """,
            (thread_id, checkpoint_ns, checkpoint_id),
        )
        return [
            (task_id, channel, self.serde.loads_typed((val_type, bytes(val_data))))
            for task_id, channel, val_type, val_data in cursor.fetchall()
        ]

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        if not self._use_postgres():
            return self._fallback.get_tuple(config) if self._fallback else None

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        with self.db.connect() as conn:
            with conn.cursor() as cur:
                if checkpoint_id:
                    cur.execute(
                        """
                        SELECT checkpoint_id, parent_checkpoint_id,
                               checkpoint_type, checkpoint_data,
                               metadata_type, metadata_data
                        FROM app_internal.langgraph_checkpoints
                        WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s;
                        """,
                        (thread_id, checkpoint_ns, checkpoint_id),
                    )
                else:
                    cur.execute(
                        """
                        SELECT checkpoint_id, parent_checkpoint_id,
                               checkpoint_type, checkpoint_data,
                               metadata_type, metadata_data
                        FROM app_internal.langgraph_checkpoints
                        WHERE thread_id = %s AND checkpoint_ns = %s
                        ORDER BY checkpoint_id DESC
                        LIMIT 1;
                        """,
                        (thread_id, checkpoint_ns),
                    )
                row = cur.fetchone()
                if not row:
                    return None

                cp_id, parent_id, cp_type, cp_data, meta_type, meta_data = row
                pending_writes = self._load_writes(
                    cur, thread_id, checkpoint_ns, cp_id
                )

        checkpoint = self.serde.loads_typed((cp_type, bytes(cp_data)))
        metadata = self.serde.loads_typed((meta_type, bytes(meta_data)))
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": cp_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            ),
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if not self._use_postgres():
            if self._fallback:
                yield from self._fallback.list(
                    config, filter=filter, before=before, limit=limit
                )
            return

        where_clauses: list[str] = []
        params: list[Any] = []
        if config:
            where_clauses.append("thread_id = %s")
            params.append(str(config["configurable"]["thread_id"]))
            if "checkpoint_ns" in config["configurable"]:
                where_clauses.append("checkpoint_ns = %s")
                params.append(str(config["configurable"]["checkpoint_ns"]))
            if cp_id := get_checkpoint_id(config):
                where_clauses.append("checkpoint_id = %s")
                params.append(cp_id)

        if before and (before_id := get_checkpoint_id(before)):
            where_clauses.append("checkpoint_id < %s")
            params.append(before_id)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        sql = (
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
            "checkpoint_type, checkpoint_data, metadata_type, metadata_data "
            f"FROM app_internal.langgraph_checkpoints {where_sql} "
            "ORDER BY checkpoint_id DESC"
        )
        if limit is not None:
            sql += " LIMIT %s"
            params.append(int(limit))

        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
                for row in rows:
                    (
                        tid,
                        cns,
                        cp_id,
                        parent_id,
                        cp_type,
                        cp_data,
                        meta_type,
                        meta_data,
                    ) = row
                    metadata = self.serde.loads_typed((meta_type, bytes(meta_data)))
                    if filter and not all(
                        metadata.get(k) == v for k, v in filter.items()
                    ):
                        continue
                    pending_writes = self._load_writes(cur, tid, cns, cp_id)
                    yield CheckpointTuple(
                        config={
                            "configurable": {
                                "thread_id": tid,
                                "checkpoint_ns": cns,
                                "checkpoint_id": cp_id,
                            }
                        },
                        checkpoint=self.serde.loads_typed((cp_type, bytes(cp_data))),
                        metadata=metadata,
                        parent_config=(
                            {
                                "configurable": {
                                    "thread_id": tid,
                                    "checkpoint_ns": cns,
                                    "checkpoint_id": parent_id,
                                }
                            }
                            if parent_id
                            else None
                        ),
                        pending_writes=pending_writes,
                    )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        if not self._use_postgres():
            return (
                self._fallback.put(config, checkpoint, metadata, new_versions)
                if self._fallback
                else config
            )

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(checkpoint["id"])
        parent_id = config["configurable"].get("checkpoint_id")

        cp_type, cp_data = self.serde.dumps_typed(checkpoint)
        meta_type, meta_data = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )

        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO app_internal.langgraph_checkpoints (
                        thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                        checkpoint_type, checkpoint_data, metadata_type, metadata_data
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET
                        parent_checkpoint_id = EXCLUDED.parent_checkpoint_id,
                        checkpoint_type = EXCLUDED.checkpoint_type,
                        checkpoint_data = EXCLUDED.checkpoint_data,
                        metadata_type = EXCLUDED.metadata_type,
                        metadata_data = EXCLUDED.metadata_data;
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        str(parent_id) if parent_id else None,
                        cp_type,
                        cp_data,
                        meta_type,
                        meta_data,
                    ),
                )
            conn.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        if not self._use_postgres():
            if self._fallback:
                self._fallback.put_writes(config, writes, task_id, task_path)
            return

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        with self.db.connect() as conn:
            with conn.cursor() as cur:
                for idx, (channel, value) in enumerate(writes):
                    write_idx = WRITES_IDX_MAP.get(channel, idx)
                    val_type, val_data = self.serde.dumps_typed(value)
                    cur.execute(
                        """
                        INSERT INTO app_internal.langgraph_checkpoint_writes (
                            thread_id, checkpoint_ns, checkpoint_id,
                            task_id, idx, channel, value_type, value_data
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                        DO NOTHING;
                        """,
                        (
                            thread_id,
                            checkpoint_ns,
                            checkpoint_id,
                            task_id,
                            write_idx,
                            channel,
                            val_type,
                            val_data,
                        ),
                    )
            conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        if not self._use_postgres():
            if self._fallback:
                self._fallback.delete_thread(thread_id)
            return

        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM app_internal.langgraph_checkpoint_writes WHERE thread_id = %s;",
                    (thread_id,),
                )
                cur.execute(
                    "DELETE FROM app_internal.langgraph_checkpoints WHERE thread_id = %s;",
                    (thread_id,),
                )
            conn.commit()
