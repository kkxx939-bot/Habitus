"""跨会话同任务线程的存储（``CrossSessionThreads`` 的实现；裁定 132 修订 ④）。

- 已生效的线程事件：``<behavior_root>/session/d2_threads/<本地日子>.jsonl``（``habitus.d2_thread/v1``；建线程、同会话推进、
  跨会话挂上），``O_APPEND`` 一次一行；
- 按轮暂存：``d2_threads/staged/<轮的摘要>.json``，原子写；这一轮记成后提交（追加到那一天的事件、删暂存，重复提交找不到暂存
  就什么都不做），没记成就删暂存。进程在记成与回执之间断了，续写时照样找得到暂存；
- 审计：``<behavior_root>/session/d2_shadow/<本地日子>.jsonl``（``habitus.d2_audit/v1``）。

读的时候现回放这一轮开口那一天往前 ``recent_days`` 天的事件，只认开口早于这一轮、做完不晚于这一轮开口的（因果）；同一轮的
事件只算一次，晚到的旧轮不倒拨\"上次做完\"，创始字段建了就不变。小文件按 ``recent_days`` 随写随删。读不出、写不成只写日志并
计数；提交写不成照样抛（暂存留着，下一次提交再试）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

from habitus.behavior.kinds.pick.cross_session import CrossSessionAudit, ThreadCandidate, ThreadMutation
from habitus.infrastructure.store.filesystem import (
    atomic_replace_bytes,
    durable_unlink,
    ensure_real_directory,
    read_regular_bytes,
    require_safe_artifact_path,
)
from habitus.runtime.dated_files import prune_dated

logger = logging.getLogger("habitus.d2_threads")

THREAD_SCHEMA = "habitus.d2_thread/v1"
STAGED_SCHEMA = "habitus.d2_staged/v1"
AUDIT_SCHEMA = "habitus.d2_audit/v1"
THREAD_DIRECTORY = "d2_threads"
STAGED_DIRECTORY = "staged"
AUDIT_DIRECTORY = "d2_shadow"
_SUFFIX = ".jsonl"
_STAGED_MAX_BYTES = 64 * 1024
_MAX_CANDIDATES = 5
_KINDS = frozenset({"create", "advance", "attach"})
_TEXT_FIELDS = ("turn_id", "conversation", "kind", "thread_id", "word_token", "first_excerpt", "latest_excerpt")


@dataclass
class _Thread:
    """回放出来的一条线程：创始字段只在建线程时写；推进只动最近推进、上次做完与轮数。"""

    thread_id: str
    founding_turn_id: str
    founding_conversation: str
    founding_at: datetime
    founding_completed_at: datetime | None
    word_token: str
    workspace: str | None
    first_excerpt: str
    latest_excerpt: str
    last_completed_at: datetime
    seen_turn_ids: set[str] = field(default_factory=set)
    bound_sessions: set[str] = field(default_factory=set)

    def candidate(self) -> ThreadCandidate:
        assert self.workspace is not None
        return ThreadCandidate(
            self.thread_id, self.founding_turn_id, self.founding_conversation, self.founding_at,
            self.founding_completed_at, self.word_token, self.workspace, self.first_excerpt, self.latest_excerpt,
            self.last_completed_at, len(self.seen_turn_ids), frozenset(self.bound_sessions),
        )  # fmt: skip


def _encode_mutation(mutation: ThreadMutation) -> dict[str, Any]:
    row = asdict(mutation)
    row["at"] = mutation.at.isoformat()
    row["completed_at"] = None if mutation.completed_at is None else mutation.completed_at.isoformat()
    return row


def _moment(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        value = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return value if value.utcoffset() is not None else None


def _decode_mutation(payload: object) -> ThreadMutation | None:
    """一条线程事件；形状不对给 None（读者跳过并计数）。"""

    if not isinstance(payload, Mapping):
        return None
    if any(not isinstance(payload.get(name), str) for name in _TEXT_FIELDS) or payload.get("kind") not in _KINDS:
        return None
    at, workspace, raw_completed = _moment(payload.get("at")), payload.get("workspace"), payload.get("completed_at")
    completed = None if raw_completed is None else _moment(raw_completed)
    if at is None or (raw_completed is not None and completed is None):
        return None
    if workspace is not None and not isinstance(workspace, str):
        return None
    text = {name: str(payload[name]) for name in _TEXT_FIELDS}
    kind: Any = text["kind"]
    return ThreadMutation(
        text["turn_id"], text["conversation"], at, completed, kind, text["thread_id"], text["word_token"],
        workspace, text["first_excerpt"], text["latest_excerpt"],
    )  # fmt: skip


class D2ThreadStore:
    """会话一支的跨会话线程存储（``root`` 是 ``<behavior_root>/session``）。"""

    def __init__(self, root: str | Path, *, zone: tzinfo, recent_days: int) -> None:
        self.root = Path(root)
        self.directory = self.root / THREAD_DIRECTORY
        self.staged_directory = self.directory / STAGED_DIRECTORY
        self.audit_directory = self.root / AUDIT_DIRECTORY
        self.zone = zone
        self.recent_days = recent_days
        #: 读不出的天数与行数、写不成的审计行数、删旧文件失败的次数（只计数、写日志）。
        self.unreadable_days = 0
        self.unreadable_lines = 0
        self.failed_audits = 0
        self.failed_prunes = 0

    # ── 暂存与提交 ──

    def _staged_path(self, turn_id: str) -> Path:
        name = hashlib.sha256(turn_id.encode("utf-8")).hexdigest()[:32]
        return self.staged_directory / f"{name}.json"

    def stage_mutation(self, mutation: ThreadMutation) -> None:
        """按轮暂存（同一轮重做整份盖掉）。"""

        payload = {"schema": STAGED_SCHEMA, "mutation": _encode_mutation(mutation)}
        self._ensure(self.staged_directory)
        data = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        atomic_replace_bytes(self._staged_path(mutation.turn_id), data, artifact_root=self.root)

    def _read_staged(self, turn_id: str) -> ThreadMutation | None:
        try:
            raw = read_regular_bytes(self._staged_path(turn_id), artifact_root=self.root, max_bytes=_STAGED_MAX_BYTES)
        except FileNotFoundError:
            return None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError:
            payload = None
        found = _decode_mutation(payload.get("mutation")) if isinstance(payload, Mapping) else None
        if found is None or found.turn_id != turn_id:
            logger.warning("staged cross-session mutation for a turn is unreadable; dropped")
        return found if found is not None and found.turn_id == turn_id else None

    def commit_mutation(self, turn_id: str) -> None:
        """这一轮记成：暂存追加到那一天的事件、再删暂存（中途断了再提交会多一行，回放按轮只算一次）。"""

        mutation = self._read_staged(turn_id)
        if mutation is not None:
            day = mutation.at.astimezone(self.zone).date()
            row = {"schema": THREAD_SCHEMA, **_encode_mutation(mutation)}
            self._append(self.directory, day, row)
            self._prune(self.directory, day)
        self.discard_mutation(turn_id)

    def discard_mutation(self, turn_id: str) -> None:
        durable_unlink(self._staged_path(turn_id), artifact_root=self.root)

    def record_audit(self, audit: CrossSessionAudit) -> None:
        """审计行；写不成只写日志、计数。"""

        row = {"schema": AUDIT_SCHEMA, **asdict(audit), "at": audit.at.isoformat()}
        day = audit.at.astimezone(self.zone).date()
        try:
            self._append(self.audit_directory, day, row)
            self._prune(self.audit_directory, day)
        except Exception:
            self.failed_audits += 1
            logger.warning("cross-session audit line was not written (%d so far)", self.failed_audits, exc_info=True)

    def _ensure(self, directory: Path) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if directory == self.staged_directory:
            ensure_real_directory(self.directory, artifact_root=self.root)
        ensure_real_directory(directory, artifact_root=self.root)

    def _append(self, directory: Path, day: date, row: Mapping[str, object]) -> None:
        self._ensure(directory)
        path = require_safe_artifact_path(self.root, directory / f"{day.isoformat()}{_SUFFIX}", label="d2 lines")
        data = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            while data:
                data = data[os.write(descriptor, data) :]
        finally:
            os.close(descriptor)

    def _prune(self, directory: Path, day: date) -> None:
        try:
            prune_dated(directory, self.root, day - timedelta(days=self.recent_days), suffix=_SUFFIX)
        except Exception:
            self.failed_prunes += 1
            logger.warning("old cross-session files were not removed (%d so far)", self.failed_prunes, exc_info=True)

    # ── 回放 ──

    def _events(self, at: datetime) -> Iterator[ThreadMutation]:
        today = at.astimezone(self.zone).date()
        for back in reversed(range(self.recent_days)):
            path = self.directory / f"{(today - timedelta(days=back)).isoformat()}{_SUFFIX}"
            try:
                if not stat.S_ISREG(path.lstat().st_mode):
                    raise OSError(f"cross-session thread file is not a regular file: {path}")
                data = path.read_bytes()
            except FileNotFoundError:
                continue
            except OSError:
                self.unreadable_days += 1
                logger.warning(
                    "cross-session thread file %s was not readable (%d so far)", path.name, self.unreadable_days
                )
                continue
            for raw in data.split(b"\n"):
                if raw.strip():
                    yield from self._line(raw)

    def _line(self, raw: bytes) -> Iterator[ThreadMutation]:
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError:
            payload = None
        found = (
            _decode_mutation(payload)
            if isinstance(payload, Mapping) and payload.get("schema") == THREAD_SCHEMA
            else None
        )
        if found is None:
            self.unreadable_lines += 1
            return
        yield found

    def threads(self, at: datetime, *, exclude_turn_id: str | None = None) -> dict[str, _Thread]:
        """``at`` 这一刻已生效的线程：开口早于 ``at``、做完不晚于 ``at`` 的事件，按开口先后回放。"""

        return _replay(self._events(at), at.timestamp(), exclude_turn_id=exclude_turn_id)

    def bound_thread_ids(
        self, conversation: str, *, at: datetime, exclude_turn_id: str | None = None
    ) -> frozenset[str]:
        found = self.threads(at, exclude_turn_id=exclude_turn_id)
        return frozenset(thread_id for thread_id, thread in found.items() if conversation in thread.bound_sessions)

    def candidates(
        self,
        *,
        conversation: str,
        at: datetime,
        workspace: str,
        word_token: str,
        window_minutes: int,
        resolve_token: Callable[[str], str],
        recorded_starts: frozenset[tuple[str, datetime]],
    ) -> tuple[tuple[ThreadCandidate, ...], int]:
        """同一本地日、同一工作区、上次做完早于 ``at`` 且在时间窗里、当前无在途推进、创始轮确实记成、别的会话（也没挂上
        这场对话）的线程：词换算后相同的按上次做完从新到旧最多 5 条，词不同的只数个数。"""

        today, cutoff, word = at.astimezone(self.zone).date(), at.timestamp(), resolve_token(word_token)
        events = tuple(self._events(at))
        in_flight = {
            event.thread_id
            for event in events
            if event.at.timestamp() < cutoff
            and event.completed_at is not None
            and event.completed_at.timestamp() > cutoff
        }
        same: list[_Thread] = []
        others = 0
        for thread in _replay(events, cutoff).values():
            gap = cutoff - thread.last_completed_at.timestamp()
            if (
                thread.thread_id in in_flight
                or thread.workspace != workspace
                or thread.founding_at.astimezone(self.zone).date() != today
                or not 0 < gap <= window_minutes * 60
                or conversation == thread.founding_conversation
                or conversation in thread.bound_sessions
                or (thread.founding_conversation, thread.founding_at.astimezone(UTC)) not in recorded_starts
            ):
                continue
            if resolve_token(thread.word_token) == word:
                same.append(thread)
            else:
                others += 1
        same.sort(key=lambda thread: thread.last_completed_at.timestamp(), reverse=True)
        return tuple(thread.candidate() for thread in same[:_MAX_CANDIDATES]), others


def _replay(
    events: Iterator[ThreadMutation] | tuple[ThreadMutation, ...], cutoff: float, *, exclude_turn_id: str | None = None
) -> dict[str, _Thread]:
    visible = [
        event
        for event in events
        if event.at.timestamp() < cutoff
        and (event.completed_at is None or event.completed_at.timestamp() <= cutoff)
        and event.turn_id != exclude_turn_id
    ]
    built: dict[str, _Thread] = {}
    for event in sorted(visible, key=lambda item: (item.at.timestamp(), item.kind != "create")):
        _apply(built, event)
    return built


def _apply(built: dict[str, _Thread], event: ThreadMutation) -> None:
    """回放一条事件：建线程只认第一次；推进与挂上要线程已经可见，同一轮只算一次，\"上次做完\"只往后走。"""

    completed = event.completed_at or event.at
    thread = built.get(event.thread_id)
    if event.kind == "create":
        if thread is None:
            built[event.thread_id] = _Thread(
                event.thread_id, event.turn_id, event.conversation, event.at, event.completed_at, event.word_token,
                event.workspace, event.first_excerpt, event.latest_excerpt, completed, {event.turn_id},
            )  # fmt: skip
        return
    if thread is None or event.turn_id in thread.seen_turn_ids:
        return
    thread.seen_turn_ids.add(event.turn_id)
    if event.kind == "attach":
        thread.bound_sessions.add(event.conversation)
    if completed.timestamp() > thread.last_completed_at.timestamp():
        thread.last_completed_at = completed
        thread.latest_excerpt = event.latest_excerpt


__all__ = [
    "AUDIT_DIRECTORY",
    "AUDIT_SCHEMA",
    "STAGED_DIRECTORY",
    "THREAD_DIRECTORY",
    "THREAD_SCHEMA",
    "D2ThreadStore",
]
