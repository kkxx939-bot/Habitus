"""以独立 SQLite 状态保存 L2 记忆的实际使用和冷记忆生命周期事实。

插件化交付下这个 SQLite 文件的去向见 ``runtime/assembly.py`` 的 ``TODO(PLUGIN-NO-SQLITE-001)``。
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path

from habitus.foundation.timestamps import format_utc_z, parse_utc_z, require_aware_utc
from habitus.foundation.validation import is_int
from habitus.infrastructure.store.filesystem import ensure_owner_directory, restrict_file_to_owner
from habitus.memory.recall.state import (
    MemoryRecallLifecycleConfig,
    MemoryRecallLifecycleError,
    MemoryRecallRetiredError,
    MemoryRecallState,
    MemoryRecallStorageError,
    MemoryRecallTarget,
)
from habitus.memory.uri import MemoryURI, decode_memory_uri

_TABLE = "memory_recall_lifecycle"
_TABLE_LAYOUT = (
    ("uri", "TEXT", 0, None, 1),
    ("document_revision", "INTEGER", 1, None, 0),
    ("document_created_at", "TEXT", 1, None, 0),
    ("useful_recall_count", "INTEGER", 1, None, 0),
    ("last_useful_recall_at", "TEXT", 0, None, 0),
    ("lifecycle_activity_at", "TEXT", 0, None, 0),
    ("compacted_at", "TEXT", 0, None, 0),
    ("retire_candidate_at", "TEXT", 0, None, 0),
    ("retired_at", "TEXT", 0, None, 0),
    ("version", "INTEGER", 1, None, 0),
)
_Targets = tuple[MemoryRecallTarget, ...]
_Update = Callable[[MemoryRecallState | None, MemoryRecallTarget], MemoryRecallState]


def _row_count(row: sqlite3.Row, name: str) -> int:
    """数据库行里的计数列在构造前确认是整数，文字照抄 ``MemoryRecallState.__post_init__``。"""

    value = row[name]
    if not is_int(value):
        raise ValueError(f"memory recall state {name} must be non-negative")
    return value


class SQLiteMemoryRecallLifecycleStore:
    def __init__(
        self,
        path: str | Path,
        *,
        config: MemoryRecallLifecycleConfig | None = None,
        initialize: bool = True,
    ) -> None:
        self.path = Path(path).expanduser().absolute()
        self.config = config or MemoryRecallLifecycleConfig()
        self._initialized = False
        self._initialization_guard = threading.Lock()
        if initialize:
            self.initialize()

    @property
    def initialized(self) -> bool:
        return self._initialized

    def initialize(self) -> None:
        if self._initialized:
            return
        with self._initialization_guard:
            if self._initialized:
                return
            try:
                ensure_owner_directory(self.path.parent)
                with closing(self._connect()) as connection:
                    connection.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {_TABLE} (
                            uri TEXT PRIMARY KEY,
                            document_revision INTEGER NOT NULL CHECK(document_revision > 0),
                            document_created_at TEXT NOT NULL,
                            useful_recall_count INTEGER NOT NULL CHECK(useful_recall_count >= 0),
                            last_useful_recall_at TEXT,
                            lifecycle_activity_at TEXT,
                            compacted_at TEXT,
                            retire_candidate_at TEXT,
                            retired_at TEXT,
                            version INTEGER NOT NULL CHECK(version > 0),
                            CHECK((useful_recall_count = 0) = (last_useful_recall_at IS NULL)),
                            CHECK(retired_at IS NULL OR retire_candidate_at IS NOT NULL)
                        )
                        """
                    )
                    self._require_schema(connection)
                restrict_file_to_owner(self.path)
            except MemoryRecallLifecycleError:
                raise
            except Exception as exc:
                raise MemoryRecallLifecycleError("failed to initialize memory recall lifecycle store") from exc
            self._initialized = True

    def read_many(self, uris: tuple[MemoryURI, ...]) -> tuple[MemoryRecallState, ...]:
        values = self._uris(uris)
        if not values:
            return ()
        self.initialize()
        placeholders = ",".join("?" for _ in values)
        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    f"SELECT * FROM {_TABLE} WHERE uri IN ({placeholders})",
                    tuple(str(uri) for uri in values),
                ).fetchall()
            states = tuple(self._state(row) for row in rows)
        except Exception as exc:
            raise MemoryRecallLifecycleError("failed to read memory recall lifecycle state") from exc
        by_uri = {state.uri: state for state in states}
        if len(by_uri) != len(states):
            raise MemoryRecallLifecycleError("memory recall lifecycle store returned duplicate identities")
        return tuple(by_uri[uri] for uri in values if uri in by_uri)

    def record_use(
        self,
        targets: tuple[MemoryRecallTarget, ...],
        *,
        used_at: datetime,
    ) -> tuple[MemoryRecallState, ...]:
        values = self._targets(targets)
        if not values:
            return ()
        timestamp = _timestamp(used_at)

        def update(current: MemoryRecallState | None, target: MemoryRecallTarget) -> MemoryRecallState:
            if current is None or not _same_generation(current, target):
                return MemoryRecallState(
                    uri=target.uri,
                    document_revision=target.document_revision,
                    document_created_at=target.document_created_at,
                    useful_recall_count=1,
                    last_useful_recall_at=timestamp,
                    lifecycle_activity_at=None,
                    compacted_at=None,
                    retire_candidate_at=None,
                    retired_at=None,
                    version=1 if current is None else current.version + 1,
                )
            revised = current.document_revision != target.document_revision
            if current.retired_at is not None and not revised:
                raise MemoryRecallRetiredError("cannot record use for a retiring memory")
            return MemoryRecallState(
                uri=target.uri,
                document_revision=target.document_revision,
                document_created_at=target.document_created_at,
                useful_recall_count=max(
                    current.useful_recall_count,
                    min(current.useful_recall_count + 1, self.config.max_useful_recall_count),
                ),
                last_useful_recall_at=max(current.last_useful_recall_at or timestamp, timestamp),
                lifecycle_activity_at=None if revised else current.lifecycle_activity_at,
                compacted_at=None if revised else current.compacted_at,
                retire_candidate_at=None,
                retired_at=None,
                version=current.version + 1,
            )

        return self._update_targets(values, update, "record memory recall use")

    def mark_compacted(
        self,
        target: MemoryRecallTarget,
        *,
        lifecycle_activity_at: datetime,
        compacted_at: datetime,
        expected_version: int,
    ) -> MemoryRecallState:
        activity = _timestamp(lifecycle_activity_at)
        timestamp = _timestamp(compacted_at)
        if activity > timestamp:
            raise ValueError("memory lifecycle activity cannot follow compaction")

        def update(current: MemoryRecallState | None, value: MemoryRecallTarget) -> MemoryRecallState:
            current_version = 0 if current is None else current.version
            if current_version != expected_version:
                raise MemoryRecallLifecycleError("memory lifecycle version changed before compaction")
            preserve = current is not None and current.document_created_at == value.document_created_at
            useful_recall_count = 0
            last_useful_recall_at = None
            if preserve and current is not None:
                useful_recall_count = current.useful_recall_count
                last_useful_recall_at = current.last_useful_recall_at
            return MemoryRecallState(
                uri=value.uri,
                document_revision=value.document_revision,
                document_created_at=value.document_created_at,
                useful_recall_count=useful_recall_count,
                last_useful_recall_at=last_useful_recall_at,
                lifecycle_activity_at=activity,
                compacted_at=timestamp,
                retire_candidate_at=None,
                retired_at=None,
                version=1 if current is None else current.version + 1,
            )

        return self._update_targets((target,), update, "mark memory compacted")[0]

    def mark_retired(
        self,
        target: MemoryRecallTarget,
        *,
        retired_at: datetime,
        expected_version: int,
    ) -> MemoryRecallState:
        timestamp = _timestamp(retired_at)

        def update(current: MemoryRecallState | None, value: MemoryRecallTarget) -> MemoryRecallState:
            if current is None or not _same_document(current, value):
                raise MemoryRecallLifecycleError("cannot retire an unknown or stale memory lifecycle target")
            if current.version != expected_version:
                raise MemoryRecallLifecycleError("memory lifecycle version changed before retirement")
            if current.retire_candidate_at is None:
                raise MemoryRecallLifecycleError("cannot retire memory before candidate grace")
            return MemoryRecallState(
                uri=value.uri,
                document_revision=value.document_revision,
                document_created_at=value.document_created_at,
                useful_recall_count=current.useful_recall_count,
                last_useful_recall_at=current.last_useful_recall_at,
                lifecycle_activity_at=current.lifecycle_activity_at,
                compacted_at=current.compacted_at,
                retire_candidate_at=current.retire_candidate_at,
                retired_at=max(current.retired_at or timestamp, timestamp),
                version=current.version + 1,
            )

        return self._update_targets((target,), update, "mark memory retired")[0]

    def mark_retire_candidate(
        self,
        target: MemoryRecallTarget,
        *,
        marked_at: datetime,
        expected_version: int,
    ) -> MemoryRecallState:
        timestamp = _timestamp(marked_at)

        def update(current: MemoryRecallState | None, value: MemoryRecallTarget) -> MemoryRecallState:
            current_version = 0 if current is None else current.version
            if current_version != expected_version:
                raise MemoryRecallLifecycleError("memory lifecycle version changed before candidate marking")
            if current is not None and _same_document(current, value):
                if current.retired_at is not None:
                    raise MemoryRecallLifecycleError("memory retirement candidate state is invalid")
                base = current
            else:
                # 从没写过状态（没被用到、没压缩过），或内容已推进到新 revision：与 rank 看到的一致，
                # 同一内容代沿用使用计数，活动时刻回落到文档的内容更新时刻。
                same_generation = current is not None and _same_generation(current, value)
                base = MemoryRecallState(
                    uri=value.uri,
                    document_revision=value.document_revision,
                    document_created_at=value.document_created_at,
                    useful_recall_count=current.useful_recall_count if current and same_generation else 0,
                    last_useful_recall_at=current.last_useful_recall_at if current and same_generation else None,
                    lifecycle_activity_at=None,
                    compacted_at=None,
                    retire_candidate_at=None,
                    retired_at=None,
                    version=current_version,
                )
            return MemoryRecallState(
                uri=value.uri,
                document_revision=value.document_revision,
                document_created_at=value.document_created_at,
                useful_recall_count=base.useful_recall_count,
                last_useful_recall_at=base.last_useful_recall_at,
                lifecycle_activity_at=base.lifecycle_activity_at,
                compacted_at=base.compacted_at,
                retire_candidate_at=base.retire_candidate_at or timestamp,
                retired_at=None,
                version=current_version + 1,
            )

        return self._update_targets((target,), update, "mark memory retirement candidate")[0]

    def rebind_relation_revision(
        self, uri: MemoryURI | str, *, created_at: datetime, from_revision: int, to_revision: int
    ) -> MemoryRecallState | None:
        return _rebind_relation_revision(
            self, uri, created_at=created_at, from_revision=from_revision, to_revision=to_revision
        )

    def delete_many(self, uris: tuple[MemoryURI, ...]) -> int:
        values = self._uris(uris)
        if not values:
            return 0
        self.initialize()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            placeholders = ",".join("?" for _ in values)
            cursor = connection.execute(
                f"DELETE FROM {_TABLE} WHERE uri IN ({placeholders})",
                tuple(str(uri) for uri in values),
            )
            deleted = cursor.rowcount
            connection.commit()
            return deleted
        except Exception as exc:
            _rollback(connection)
            raise MemoryRecallLifecycleError("failed to delete memory recall lifecycle state") from exc
        finally:
            connection.close()

    def _update_targets(self, targets: _Targets, update: _Update, operation: str) -> tuple[MemoryRecallState, ...]:
        self.initialize()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            result: list[MemoryRecallState] = []
            for target in targets:
                row = connection.execute(
                    f"SELECT * FROM {_TABLE} WHERE uri = ?",
                    (str(target.uri),),
                ).fetchone()
                current = None if row is None else self._state(row)
                if current is not None and _is_stale(current, target):
                    result.append(current)
                    continue
                state = update(current, target)
                self._write(connection, state)
                result.append(state)
            connection.commit()
            return tuple(result)
        except MemoryRecallLifecycleError:
            _rollback(connection)
            raise
        except (sqlite3.Error, OSError) as exc:
            _rollback(connection)
            raise MemoryRecallStorageError(f"failed to {operation}") from exc
        except Exception as exc:
            _rollback(connection)
            raise MemoryRecallLifecycleError(f"failed to {operation}") from exc
        finally:
            connection.close()

    @classmethod
    def _write(cls, connection: sqlite3.Connection, state: MemoryRecallState) -> None:
        connection.execute(
            f"""
            INSERT INTO {_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(uri) DO UPDATE SET
                document_revision = excluded.document_revision,
                document_created_at = excluded.document_created_at,
                useful_recall_count = excluded.useful_recall_count,
                last_useful_recall_at = excluded.last_useful_recall_at,
                lifecycle_activity_at = excluded.lifecycle_activity_at,
                compacted_at = excluded.compacted_at,
                retire_candidate_at = excluded.retire_candidate_at,
                retired_at = excluded.retired_at,
                version = excluded.version
            """,
            (
                str(state.uri),
                state.document_revision,
                _format_timestamp(state.document_created_at),
                state.useful_recall_count,
                _optional_timestamp(state.last_useful_recall_at),
                _optional_timestamp(state.lifecycle_activity_at),
                _optional_timestamp(state.compacted_at),
                _optional_timestamp(state.retire_candidate_at),
                _optional_timestamp(state.retired_at),
                state.version,
            ),
        )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path,
            timeout=self.config.sqlite_timeout_seconds,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout = {int(self.config.sqlite_timeout_seconds * 1_000)}")
        return connection

    def _require_schema(self, connection: sqlite3.Connection) -> None:
        rows = connection.execute(f"PRAGMA table_info({_TABLE})").fetchall()
        layout = tuple(
            (
                str(row["name"]),
                str(row["type"]).upper(),
                int(row["notnull"]),
                row["dflt_value"],
                int(row["pk"]),
            )
            for row in rows
        )
        if layout != _TABLE_LAYOUT:
            raise MemoryRecallLifecycleError(f"memory recall lifecycle store schema is incompatible: {self.path}")

    def _uris(self, values: tuple[MemoryURI, ...]) -> tuple[MemoryURI, ...]:
        if len(values) > self.config.max_batch_size:
            raise ValueError("memory recall lifecycle URIs exceed max_batch_size")
        parsed = tuple(MemoryURI.parse(value) for value in values)
        if len(set(parsed)) != len(parsed):
            raise ValueError("memory recall lifecycle URIs must be unique")
        for uri in parsed:
            uri.to_address()
        return parsed

    def _targets(self, values: tuple[MemoryRecallTarget, ...]) -> tuple[MemoryRecallTarget, ...]:
        if len(values) > self.config.max_batch_size:
            raise ValueError("memory recall lifecycle targets exceed max_batch_size")
        by_uri: dict[MemoryURI, MemoryRecallTarget] = {}
        for value in values:
            previous = by_uri.get(value.uri)
            if previous is not None and previous != value:
                raise ValueError("memory recall lifecycle target revisions conflict")
            by_uri[value.uri] = value
        return tuple(sorted(by_uri.values(), key=lambda value: str(value.uri)))

    @classmethod
    def _state(cls, row: sqlite3.Row) -> MemoryRecallState:
        return MemoryRecallState(
            uri=decode_memory_uri(row["uri"]),
            document_revision=_row_count(row, "document_revision"),
            document_created_at=_parse_timestamp(row["document_created_at"]),
            useful_recall_count=_row_count(row, "useful_recall_count"),
            last_useful_recall_at=_parse_optional_timestamp(row["last_useful_recall_at"]),
            lifecycle_activity_at=_parse_optional_timestamp(row["lifecycle_activity_at"]),
            compacted_at=_parse_optional_timestamp(row["compacted_at"]),
            retire_candidate_at=_parse_optional_timestamp(row["retire_candidate_at"]),
            retired_at=_parse_optional_timestamp(row["retired_at"]),
            version=_row_count(row, "version"),
        )


def _rebind_relation_revision(
    store: SQLiteMemoryRecallLifecycleStore,
    uri: MemoryURI | str,
    *,
    created_at: datetime,
    from_revision: int,
    to_revision: int,
) -> MemoryRecallState | None:
    """只改关联推进文档修订号时，原子重绑已有冷热行的 ``document_revision``，严格保留其余生命周期字段。"""

    parsed = MemoryURI.parse(uri)
    parsed.to_address()
    if from_revision <= 0 or to_revision <= 0:
        raise ValueError("memory recall lifecycle revision must be positive")
    created = _timestamp(created_at)
    if to_revision <= from_revision or (not store.initialized and not store.path.exists()):
        return None
    connection = store._connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        has_table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (_TABLE,)
        ).fetchone()
        if has_table is None:
            connection.rollback()
            return None
        row = connection.execute(f"SELECT * FROM {_TABLE} WHERE uri = ?", (str(parsed),)).fetchone()
        if row is None:
            connection.rollback()
            return None
        current = store._state(row)
        if current.document_created_at != created or current.document_revision != from_revision:
            connection.rollback()
            return None
        rebound = MemoryRecallState(
            uri=current.uri,
            document_revision=to_revision,
            document_created_at=current.document_created_at,
            useful_recall_count=current.useful_recall_count,
            last_useful_recall_at=current.last_useful_recall_at,
            lifecycle_activity_at=current.lifecycle_activity_at,
            compacted_at=current.compacted_at,
            retire_candidate_at=current.retire_candidate_at,
            retired_at=current.retired_at,
            version=current.version + 1,
        )
        store._write(connection, rebound)
        connection.commit()
        return rebound
    except MemoryRecallLifecycleError:
        if connection.in_transaction:
            connection.rollback()
        raise
    except Exception as exc:
        if connection.in_transaction:
            connection.rollback()
        raise MemoryRecallLifecycleError("failed to rebind memory recall lifecycle relation revision") from exc
    finally:
        connection.close()


def _same_generation(state: MemoryRecallState, target: MemoryRecallTarget) -> bool:
    return state.document_created_at == target.document_created_at


def _same_document(state: MemoryRecallState, target: MemoryRecallTarget) -> bool:
    return (
        state.document_created_at == target.document_created_at and state.document_revision == target.document_revision
    )


def _is_stale(state: MemoryRecallState, target: MemoryRecallTarget) -> bool:
    return state.document_created_at > target.document_created_at or (
        state.document_created_at == target.document_created_at and state.document_revision > target.document_revision
    )


def _rollback(connection: sqlite3.Connection) -> None:
    if connection.in_transaction:
        connection.rollback()


def _timestamp(value: datetime) -> datetime:
    return require_aware_utc(value, "memory recall lifecycle timestamp must include a timezone")


def _optional_timestamp(value: datetime | None) -> str | None:
    return None if value is None else _format_timestamp(value)


def _format_timestamp(value: datetime) -> str:
    return format_utc_z(value)


def _parse_optional_timestamp(value: object) -> datetime | None:
    return None if value is None else _parse_timestamp(value)


def _parse_timestamp(value: object) -> datetime:
    return parse_utc_z(
        value,
        invalid="memory recall lifecycle stored timestamp is invalid",
        naive="memory recall lifecycle stored timestamp lacks timezone",
    )


__all__ = ["SQLiteMemoryRecallLifecycleStore"]
