"""会话一支选词时【最近的记录】与【之前的几轮】冷读的读口与写口（裁定 132 及 2026-12-23 部分修订；选词器只认
``behavior.kinds.pick.picker`` 里的 Protocol）。

- 写口 ``PickTurnLog``：行为这边、会话一支的小文件 ``<behavior_root>/session/pick_turns/<本地日子>.jsonl``
  （``habitus.pick_turn/v2``，向后兼容读 ``v1``），每一轮选词时加一行：开口时刻带本地偏移、是哪场对话、脱敏去噪后的摘录
  （截到 ``said_stored_chars`` 个字）、可选 ``turn_id``、``completed_at`` 以及预留 ``workspace`` / ``thread_id``。
  ``O_APPEND`` 一次写一行、不加跨进程锁、不 fsync（照白天判的记录文件）。每写一行删一次：日子早于"这一进程写过的最晚的日子 −
  ``recent_days``"的整份删（比清单往回看的范围多留一天）。写不成、删不成都只写日志并计数，不抛。
- 读口 ``TreeRecentRecords``：
  - ``recent(at)``：这一轮开口那一天往前共 ``recent_days`` 天，先读还没落树的判断、再一天一天读树（``read_days``，
    不走缓存，词不换算），用树上这几天全部事件的 ``chain_digest`` 去掉没落树那一路里已经在树上的；按开口时刻对上小文件
    （记录与条目两侧都按开口时刻分组：两侧各恰一条时，条目带 ``completed_at`` 须等于 ``last_observed_at`` 才配、缺省的旧
    ``v1`` 行直接配；任一侧多于一条时只配 ``completed_at == last_observed_at`` 在两侧都唯一的，其余跳过，绝不串会话）。正赶上归约在删判断时
    整组重读一次，再不行只列树上的；树上某一天、小文件某一天读不出的跳过这一天，都写日志并计数。
  - ``earlier(conversation, at, limit)``：冷读同一场对话早于 ``at`` 且已完成（``completed_at <= at`` 或缺省）的最近若干轮
    脱敏摘录（实现 ``EarlierTurns``；``cleaned`` 标明是已去噪的 ``v2`` 行），供重启或热队列淘汰后冷水化【这场对话里之前的几轮】。

这份小文件不是预测层"说了"的流水（``<foresight_root>/<lane>/said/``）。
"""

from __future__ import annotations

import json
import logging
import os
import stat
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from habitus.behavior.kinds.ids import Lane
from habitus.behavior.kinds.pick.picker import PastRecord, PastTurn
from habitus.behavior.tree import BehaviorTree
from habitus.config import HabitusConfig
from habitus.infrastructure.store.filesystem import ensure_real_directory, require_safe_artifact_path
from habitus.runtime.d2_threads import D2ThreadStore
from habitus.runtime.dated_files import prune_dated
from habitus.series.model import SeriesRecord
from habitus.series.reader import SeriesReader, unsealed_records

if TYPE_CHECKING:
    from habitus.runtime.behavior import BehaviorDomainConfigs

logger = logging.getLogger("habitus.pick_records")

PICK_TURN_SCHEMA_V1 = "habitus.pick_turn/v1"
PICK_TURN_SCHEMA = "habitus.pick_turn/v2"
PICK_TURN_DIRECTORY = "pick_turns"
_SUFFIX = ".jsonl"
_KEYS_V1 = frozenset({"schema", "at", "conversation", "said"})
_KEYS_V2 = frozenset({"schema", "at", "conversation", "said", "turn_id", "completed_at", "workspace", "thread_id"})


@dataclass(frozen=True)
class PickTurnEntry:
    """小文件里读回的一条轮次记录（兼容 ``v1`` 与 ``v2``；``v2`` 标明 ``said`` 已在写盘前去噪摘录）。"""

    at: datetime
    conversation: str
    said: str
    turn_id: str | None = None
    completed_at: datetime | None = None
    workspace: str | None = None
    thread_id: str | None = None
    v2: bool = True


@dataclass(frozen=True)
class PickTurnDay:
    """读回的一天：开口时刻（UTC）→ （是哪场对话, 他说的那一段）（兼容旧读法），读不出的行数，以及按统一身份折叠后的条目。"""

    turns: Mapping[datetime, tuple[str, str]]
    unreadable: int
    entries: tuple[PickTurnEntry, ...] = ()


def _same_turn(first: PickTurnEntry, second: PickTurnEntry) -> bool:
    """统一身份匹配：两边都有 ``turn_id`` 时比 ``turn_id``，任一边缺时退回比 ``(conversation, at_utc)``。"""

    if first.turn_id is not None and second.turn_id is not None:
        return first.turn_id == second.turn_id
    return first.conversation == second.conversation and first.at.astimezone(UTC) == second.at.astimezone(UTC)


def _fold_entries(entries: Iterable[PickTurnEntry]) -> tuple[PickTurnEntry, ...]:
    """按文件出现先后折叠重复轮（同轮后来原地替换前者，兼容 ``v1`` 重试升级为 ``v2`` 不留双条）。"""

    folded: list[PickTurnEntry] = []
    by_id: dict[str, int] = {}
    by_key: dict[tuple[str, datetime], list[int]] = {}
    for entry in entries:
        key = (entry.conversation, entry.at.astimezone(UTC))
        candidates: list[int] = []
        if entry.turn_id is not None and entry.turn_id in by_id:
            candidates.append(by_id[entry.turn_id])
        candidates.extend(by_key.get(key, ()))
        match = next((idx for idx in candidates if _same_turn(folded[idx], entry)), None)
        if match is None:
            idx = len(folded)
            folded.append(entry)
            if entry.turn_id is not None:
                by_id[entry.turn_id] = idx
            by_key.setdefault(key, []).append(idx)
            continue
        old = folded[match]
        if old.turn_id is not None and old.turn_id != entry.turn_id:
            by_id.pop(old.turn_id, None)
        old_key = (old.conversation, old.at.astimezone(UTC))
        if old_key != key:
            by_key[old_key].remove(match)
            by_key.setdefault(key, []).append(match)
        folded[match] = entry
        if entry.turn_id is not None:
            by_id[entry.turn_id] = match
    return tuple(folded)


class PickTurnLog:
    """会话一支的小文件（``root`` 是 ``<behavior_root>/session``）。"""

    def __init__(self, root: str | Path, *, zone: tzinfo, recent_days: int) -> None:
        self.root = Path(root)
        self.directory = self.root / PICK_TURN_DIRECTORY
        self.zone = zone
        self.recent_days = recent_days
        #: 写不成的行数、删旧文件失败的次数（只计数、写日志）。
        self.failed_notes = 0
        self.failed_prunes = 0
        self._latest: date | None = None

    def path(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}{_SUFFIX}"

    def note(
        self,
        *,
        at: datetime,
        conversation: str,
        said: str,
        turn_id: str | None = None,
        completed_at: datetime | None = None,
        workspace: str | None = None,
        thread_id: str | None = None,
    ) -> None:
        day = at.astimezone(self.zone).date()
        row = {
            "schema": PICK_TURN_SCHEMA,
            "at": at.isoformat(),
            "conversation": conversation,
            "said": said,
            "turn_id": turn_id,
            "completed_at": None if completed_at is None else completed_at.isoformat(),
            "workspace": workspace,
            "thread_id": thread_id,
        }
        try:
            self._append(day, (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        except Exception:
            self.failed_notes += 1
            logger.warning("pick turn line for %s was not written (%d so far)", day, self.failed_notes, exc_info=True)
            return
        self._latest = day if self._latest is None or day > self._latest else self._latest
        self._prune(self._latest)

    def _append(self, day: date, data: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        ensure_real_directory(self.directory, artifact_root=self.root)
        path = require_safe_artifact_path(self.root, self.path(day), label="pick turn lines")
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        try:
            while data:  # 一次没写完的接着写，不留半行给下一行接上
                data = data[os.write(descriptor, data) :]
        finally:
            os.close(descriptor)

    def _prune(self, day: date) -> None:
        """每写一行删一次：早于"这一进程写过的最晚的日子 − ``recent_days``"的整份删（晚到的一轮写回的旧日子当场删掉）。"""

        try:
            prune_dated(self.directory, self.root, day - timedelta(days=self.recent_days), suffix=_SUFFIX)
        except Exception:
            self.failed_prunes += 1
            logger.warning("old pick turn files were not removed (%d so far)", self.failed_prunes, exc_info=True)

    def read(self, day: date) -> PickTurnDay:
        """那一天的各行（按统一身份折叠去重；同时保留 ``turns`` 按 UTC 开口时刻映射兼容旧读者）；没有文件是空的。
        不是普通文件、读不出（不是"没有"）原样抛出，由读口按天隔离。按 ``\n`` 切行、每行严格按 UTF-8 解，坏字节的行算读不出。"""

        path = self.path(day)
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                raise OSError(f"pick turn file is not a regular file: {path}")
            data = path.read_bytes()
        except FileNotFoundError:
            return PickTurnDay({}, 0, ())
        raw_entries: list[PickTurnEntry] = []
        unreadable = 0
        for raw in data.split(b"\n"):
            if not raw.strip():
                continue
            decoded = _decode(raw)
            if decoded is None or decoded.at.astimezone(self.zone).date() != day:
                unreadable += 1
                continue
            raw_entries.append(decoded)
        entries = _fold_entries(raw_entries)
        turns = {entry.at.astimezone(UTC): (entry.conversation, entry.said) for entry in entries}
        return PickTurnDay(turns, unreadable, entries)


def _decode(raw: bytes) -> PickTurnEntry | None:
    try:
        payload: Any = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    schema = payload.get("schema")
    if schema == PICK_TURN_SCHEMA_V1:
        if set(payload) != _KEYS_V1:
            return None
        v2 = False
    elif schema == PICK_TURN_SCHEMA:
        if set(payload) != _KEYS_V2:
            return None
        v2 = True
    else:
        return None
    at, conversation, said = payload["at"], payload["conversation"], payload["said"]
    if not all(isinstance(value, str) for value in (at, conversation, said)):
        return None
    try:
        moment = datetime.fromisoformat(at)
    except ValueError:
        return None
    if moment.utcoffset() is None:
        return None
    if not v2:
        return PickTurnEntry(at=moment, conversation=conversation, said=said, v2=False)
    turn_id = payload["turn_id"]
    if turn_id is not None and (not isinstance(turn_id, str) or not turn_id):
        return None
    workspace, thread_id = payload["workspace"], payload["thread_id"]
    if (workspace is not None and not isinstance(workspace, str)) or (
        thread_id is not None and not isinstance(thread_id, str)
    ):
        return None
    raw_completed = payload["completed_at"]
    completed_at: datetime | None = None
    if raw_completed is not None:
        if not isinstance(raw_completed, str):
            return None
        try:
            completed_at = datetime.fromisoformat(raw_completed)
        except ValueError:
            return None
        if completed_at.utcoffset() is None or completed_at.timestamp() < moment.timestamp():
            return None
    return PickTurnEntry(
        at=moment,
        conversation=conversation,
        said=said,
        turn_id=turn_id,
        completed_at=completed_at,
        workspace=workspace,
        thread_id=thread_id,
        v2=True,
    )


def _pair(records: Sequence[SeriesRecord], entries: Iterable[PickTurnEntry]) -> dict[int, PickTurnEntry]:
    """记录与小文件条目按开口时刻对上（键是 ``id(record)``）：同一开口时刻两侧都恰有一条时，条目带 ``completed_at`` 就须与
    ``last_observed_at`` 相同才配（缺省的旧 ``v1`` 行直接配）；任一侧多于一条时只配完成时刻在两侧都唯一的，其余跳过——
    一侧漏写时不把别人的话挂到这条记录上。"""

    by_start: dict[datetime, tuple[list[SeriesRecord], list[PickTurnEntry]]] = {}
    for record in records:
        by_start.setdefault(record.started_at.astimezone(UTC), ([], []))[0].append(record)
    for entry in entries:
        group = by_start.get(entry.at.astimezone(UTC))
        if group is not None:
            group[1].append(entry)
    paired: dict[int, PickTurnEntry] = {}
    for recs, ents in by_start.values():
        if len(recs) == 1 and len(ents) == 1:
            completed = ents[0].completed_at
            if completed is None or completed.astimezone(UTC) == recs[0].last_observed_at.astimezone(UTC):
                paired[id(recs[0])] = ents[0]
            continue
        by_end: dict[datetime, tuple[list[SeriesRecord], list[PickTurnEntry]]] = {}
        for record in recs:
            by_end.setdefault(record.last_observed_at.astimezone(UTC), ([], []))[0].append(record)
        for entry in ents:
            if entry.completed_at is not None and (group := by_end.get(entry.completed_at.astimezone(UTC))):
                group[1].append(entry)
        for end_recs, end_ents in by_end.values():
            if len(end_recs) == 1 and len(end_ents) == 1:
                paired[id(end_recs[0])] = end_ents[0]
    return paired


class WordedJudgements(Protocol):
    """还没落树、带着词的判断从哪读（``runtime.unsealed.WordedFromJudgements``）。"""

    def worded(self) -> tuple[dict[str, object], ...]: ...


class TreeRecentRecords:
    """读口：没落树的判断 + 树上的事件（这一支），对上小文件；同时提供同会话之前几轮的冷读（``EarlierTurns``）。
    ``reader`` 不带换算口：词原样交给选词器，显示与换算只用它那一次的词表。"""

    def __init__(
        self,
        *,
        unsealed: WordedJudgements,
        reader: SeriesReader,
        log: PickTurnLog,
        zone: tzinfo,
        recent_days: int,
    ) -> None:
        self.unsealed, self.reader, self.log = unsealed, reader, log
        self.zone, self.recent_days = zone, recent_days
        #: 读不出而跳过的：没落树的判断（重读一次仍不行）、树上的日子、小文件的日子、小文件里的行（只计数、写日志）。
        self.unreadable_unsealed = 0
        self.unreadable_tree_days = 0
        self.unreadable_note_days = 0
        self.unreadable_note_lines = 0

    def _window_days(self, at: datetime) -> tuple[date, ...]:
        today = at.astimezone(self.zone).date()
        return tuple(today - timedelta(days=back) for back in reversed(range(self.recent_days)))

    def recent(self, at: datetime) -> Sequence[PastRecord]:
        days = self._window_days(at)
        try:
            records = self._records(days, self.unsealed.worded)
        except Exception:
            # 正赶上归约在删判断（列目录时判断消失、账本条目消失）：先读没落树的、再读树，整组重来一次
            try:
                records = self._records(days, self.unsealed.worded)
            except Exception:
                self.unreadable_unsealed += 1
                logger.warning(
                    "recent records: unreduced judgements were not readable twice, listing the tree only (%d so far)",
                    self.unreadable_unsealed, exc_info=True,
                )  # fmt: skip
                records = self._records(days, tuple)
        paired = _pair(records, self._entries(days, count_unreadable=True))
        found: list[PastRecord] = []
        for record in records:
            entry = paired.get(id(record))
            if entry is None:
                continue
            found.append(
                PastRecord(
                    record.started_at.astimezone(self.zone),
                    entry.conversation,
                    entry.said,
                    record.kind_token,
                    cleaned=entry.v2,
                    thread_id=entry.thread_id,
                )
            )
        return tuple(found)

    def earlier(self, *, conversation: str, at: datetime, limit: int) -> Sequence[PastTurn]:
        """冷读同一场对话里早于 ``at`` 且已完成的最近 ``limit`` 轮（不重复污染 ``recent()`` 的不可读计数）。"""

        if limit <= 0:
            return ()
        cutoff = at.timestamp()
        matched = [
            entry
            for entry in self._entries(self._window_days(at), count_unreadable=False)
            if entry.conversation == conversation
            and entry.at.timestamp() < cutoff
            and (entry.completed_at is None or entry.completed_at.timestamp() <= cutoff)
        ]
        ordered = sorted(
            matched,
            key=lambda entry: (entry.at.timestamp(), (entry.completed_at or entry.at).timestamp()),
        )
        return tuple(
            PastTurn(
                at=entry.at.astimezone(self.zone),
                conversation=entry.conversation,
                said=entry.said,
                turn_id=entry.turn_id,
                completed_at=None if entry.completed_at is None else entry.completed_at.astimezone(self.zone),
                cleaned=entry.v2,
            )
            for entry in ordered[-limit:]
        )

    def _records(
        self, days: tuple[date, ...], worded: Callable[[], Sequence[Mapping[str, object]]]
    ) -> list[SeriesRecord]:
        rows = worded()
        found: list[SeriesRecord] = []
        chains: set[str] = set()
        for day in days:
            try:
                series, day_chains = self.reader.read_days((day,))
            except Exception:
                self.unreadable_tree_days += 1
                logger.warning(
                    "recent records: tree day %s was not readable (%d so far)", day, self.unreadable_tree_days,
                    exc_info=True,
                )  # fmt: skip
                continue
            found.extend(series.records)
            chains |= day_chains
        fresh = [row for row in rows if row.get("chain_digest") not in chains]
        found.extend(record for record in unsealed_records(fresh, resolve=None) if record.day in days)
        return found

    def _entries(self, days: tuple[date, ...], *, count_unreadable: bool) -> tuple[PickTurnEntry, ...]:
        collected: list[PickTurnEntry] = []
        for day in days:
            try:
                read = self.log.read(day)
            except Exception:
                if count_unreadable:
                    self.unreadable_note_days += 1
                    logger.warning(
                        "recent records: pick turn file for %s was not readable (%d so far)", day,
                        self.unreadable_note_days, exc_info=True,
                    )  # fmt: skip
                else:
                    logger.warning("earlier turns: pick turn file for %s was not readable", day, exc_info=True)
                continue
            if count_unreadable and read.unreadable:
                self.unreadable_note_lines += read.unreadable
                logger.warning("recent records: %d unreadable pick turn lines on %s", read.unreadable, day)
            collected.extend(read.entries)
        return _fold_entries(collected)


def session_pick_ports(
    lane: Lane,
    root: Path,
    unsealed: WordedJudgements,
    tree: BehaviorTree,
    config: HabitusConfig,
    domain: BehaviorDomainConfigs,
) -> tuple[TreeRecentRecords, PickTurnLog, D2ThreadStore | None] | None:
    """选词器【最近的记录】的读口与写口，加跨会话线程的存储（``kinds.cross_session_mode`` 是 ``off`` 时没有）：只有会话一支有
    （``root`` 是这一支在树外的根 ``<behavior_root>/session``），物理一支是 None。构造不碰盘。"""

    if lane is not Lane.SESSION:
        return None
    zone, kinds = config.locale.zone(), domain.kinds
    log = PickTurnLog(root, zone=zone, recent_days=kinds.recent_days)
    reader = SeriesReader(tree, (), name="pick")
    records = TreeRecentRecords(unsealed=unsealed, reader=reader, log=log, zone=zone, recent_days=kinds.recent_days)
    off = kinds.cross_session_mode == "off"
    return records, log, None if off else D2ThreadStore(root, zone=zone, recent_days=kinds.recent_days)


__all__ = [
    "PICK_TURN_DIRECTORY",
    "PICK_TURN_SCHEMA",
    "PICK_TURN_SCHEMA_V1",
    "PickTurnDay",
    "PickTurnEntry",
    "PickTurnLog",
    "TreeRecentRecords",
    "WordedJudgements",
    "session_pick_ports",
]
