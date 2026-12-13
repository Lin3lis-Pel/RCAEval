"""PostgreSQL-backed LangGraph checkpoint saver for durable HITL approvals.

Stores LangGraph state snapshots, channel blobs, and pending task writes in PostgreSQL 16
(`langgraph_checkpoints`, `langgraph_checkpoint_blobs`, `langgraph_checkpoint_writes`) using
LangGraph's native typed serializer so paused `interrupt()` HITL proposals survive full API
restarts without adding an external state store.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import psycopg
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)


class PostgresCheckpointSaver(BaseCheckpointSaver[str]):
    """Synchronous psycopg3 checkpoint saver for LangGraph workflows."""

    def __init__(self, dsn: str, *, connect_timeout: int = 5) -> None:
        super().__init__()
        self._dsn = dsn
        self._connect_timeout = connect_timeout

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self._dsn, connect_timeout=self._connect_timeout)

    def _load_blobs(
        self,
        cur: psycopg.Cursor[Any],
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        if not versions:
            return {}
        channel_values: dict[str, Any] = {}
        cur.execute(
            """
            SELECT channel, version, blob_type, blob_data
            FROM langgraph_checkpoint_blobs
            WHERE thread_id = %s AND checkpoint_ns = %s
            """,
            (thread_id, checkpoint_ns),
        )
        blob_map: dict[tuple[str, str], tuple[str, bytes]] = {
            (str(ch), str(ver)): (str(btype), bytes(bdata))
            for ch, ver, btype, bdata in cur.fetchall()
        }
        for channel, version in versions.items():
            pair = blob_map.get((str(channel), str(version)))
            if pair is not None and pair[0] != "empty":
                channel_values[channel] = self.serde.loads_typed(pair)
        return channel_values

    def _load_writes(
        self,
        cur: psycopg.Cursor[Any],
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        cur.execute(
            """
            SELECT task_id, channel, value_type, value_blob
            FROM langgraph_checkpoint_writes
            WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s
            ORDER BY task_path ASC, task_id ASC, idx ASC
            """,
            (thread_id, checkpoint_ns, checkpoint_id),
        )
        return [
            (str(tid), str(ch), self.serde.loads_typed((str(vtype), bytes(vblob))))
            for tid, ch, vtype, vblob in cur.fetchall()
        ]

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        parent_id = configurable.get("checkpoint_id")
        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]

        cp_type, cp_blob = self.serde.dumps_typed(c)
        md_type, md_blob = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))

        with self._connect() as conn, conn.cursor() as cur:
            for channel, version in new_versions.items():
                btype, bdata = (
                    self.serde.dumps_typed(values[channel]) if channel in values else ("empty", b"")
                )
                cur.execute(
                    """
                    INSERT INTO langgraph_checkpoint_blobs (
                        thread_id, checkpoint_ns, channel, version, blob_type, blob_data
                    ) VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (thread_id, checkpoint_ns, channel, version)
                    DO UPDATE SET blob_type = EXCLUDED.blob_type, blob_data = EXCLUDED.blob_data
                    """,
                    (thread_id, checkpoint_ns, str(channel), str(version), btype, bdata),
                )

            cur.execute(
                """
                INSERT INTO langgraph_checkpoints (
                    thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                    checkpoint_type, checkpoint_blob, metadata_type, metadata_blob
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id)
                DO UPDATE SET
                    parent_checkpoint_id = EXCLUDED.parent_checkpoint_id,
                    checkpoint_type = EXCLUDED.checkpoint_type,
                    checkpoint_blob = EXCLUDED.checkpoint_blob,
                    metadata_type = EXCLUDED.metadata_type,
                    metadata_blob = EXCLUDED.metadata_blob
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    str(checkpoint["id"]),
                    str(parent_id) if parent_id is not None else None,
                    cp_type,
                    cp_blob,
                    md_type,
                    md_blob,
                ),
            )
            conn.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(configurable["checkpoint_id"])

        with self._connect() as conn, conn.cursor() as cur:
            for idx, (channel, value) in enumerate(writes):
                write_idx = WRITES_IDX_MAP.get(channel, idx)
                vtype, vblob = self.serde.dumps_typed(value)
                if write_idx >= 0:
                    cur.execute(
                        """
                        INSERT INTO langgraph_checkpoint_writes (
                            thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                            channel, value_type, value_blob, task_path
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                        DO NOTHING
                        """,
                        (
                            thread_id,
                            checkpoint_ns,
                            checkpoint_id,
                            task_id,
                            write_idx,
                            channel,
                            vtype,
                            vblob,
                            task_path,
                        ),
                    )
                else:
                    cur.execute(
                        """
                        INSERT INTO langgraph_checkpoint_writes (
                            thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                            channel, value_type, value_blob, task_path
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                        DO UPDATE SET
                            channel = EXCLUDED.channel,
                            value_type = EXCLUDED.value_type,
                            value_blob = EXCLUDED.value_blob,
                            task_path = EXCLUDED.task_path
                        """,
                        (
                            thread_id,
                            checkpoint_ns,
                            checkpoint_id,
                            task_id,
                            write_idx,
                            channel,
                            vtype,
                            vblob,
                            task_path,
                        ),
                    )
            conn.commit()

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        requested_id = get_checkpoint_id(config)

        with self._connect() as conn, conn.cursor() as cur:
            if requested_id:
                cur.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, checkpoint_type, checkpoint_blob,
                           metadata_type, metadata_blob
                    FROM langgraph_checkpoints
                    WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s
                    """,
                    (thread_id, checkpoint_ns, requested_id),
                )
            else:
                cur.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, checkpoint_type, checkpoint_blob,
                           metadata_type, metadata_blob
                    FROM langgraph_checkpoints
                    WHERE thread_id = %s AND checkpoint_ns = %s
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                )
            row = cur.fetchone()
            if row is None:
                return None

            cp_id = str(row[0])
            parent_id = str(row[1]) if row[1] is not None else None
            checkpoint_: Checkpoint = self.serde.loads_typed((str(row[2]), bytes(row[3])))
            metadata: CheckpointMetadata = self.serde.loads_typed((str(row[4]), bytes(row[5])))
            channel_values = self._load_blobs(
                cur, thread_id, checkpoint_ns, checkpoint_["channel_versions"]
            )
            pending_writes = self._load_writes(cur, thread_id, checkpoint_ns, cp_id)

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": cp_id,
                }
            },
            checkpoint={**checkpoint_, "channel_values": channel_values},
            metadata=metadata,
            pending_writes=pending_writes,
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
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if config is None:
            return
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        before_id = get_checkpoint_id(before) if before is not None else None

        sql = """
            SELECT checkpoint_id, parent_checkpoint_id, checkpoint_type, checkpoint_blob,
                   metadata_type, metadata_blob
            FROM langgraph_checkpoints
            WHERE thread_id = %s AND checkpoint_ns = %s
              AND (%s::text IS NULL OR checkpoint_id < %s)
            ORDER BY checkpoint_id DESC
        """
        params: list[Any] = [thread_id, checkpoint_ns, before_id, before_id]
        if limit is not None:
            sql += " LIMIT %s"
            params.append(max(1, limit))

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()
            for row in rows:
                cp_id = str(row[0])
                parent_id = str(row[1]) if row[1] is not None else None
                checkpoint_: Checkpoint = self.serde.loads_typed((str(row[2]), bytes(row[3])))
                metadata: CheckpointMetadata = self.serde.loads_typed((str(row[4]), bytes(row[5])))
                if filter and any(metadata.get(k) != v for k, v in filter.items()):
                    continue
                channel_values = self._load_blobs(
                    cur, thread_id, checkpoint_ns, checkpoint_["channel_versions"]
                )
                pending_writes = self._load_writes(cur, thread_id, checkpoint_ns, cp_id)
                yield CheckpointTuple(
                    config={
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": cp_id,
                        }
                    },
                    checkpoint={**checkpoint_, "channel_values": channel_values},
                    metadata=metadata,
                    pending_writes=pending_writes,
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
                )

    def delete_thread(self, thread_id: str) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM langgraph_checkpoint_writes WHERE thread_id = %s", (thread_id,)
            )
            cur.execute("DELETE FROM langgraph_checkpoint_blobs WHERE thread_id = %s", (thread_id,))
            cur.execute("DELETE FROM langgraph_checkpoints WHERE thread_id = %s", (thread_id,))
            conn.commit()
