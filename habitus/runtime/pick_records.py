"""会话一支选词时【最近的记录】的读口与写口（裁定 132；选词器只认 ``behavior.kinds.pick.picker`` 里的两个 Protocol）。

- 写口 ``PickTurnLog``：行为这边、会话一支的小文件 ``<behavior_root>/session/pick_turns/<本地日子>.jsonl``，每一轮选词时
  加一行（开口时刻带本地偏移、是哪场对话、他说的那一段——材料里已脱敏的那一份，截到 ``said_stored_chars`` 个字），``O_APPEND``
  一次写一行、不加跨进程锁、不 fsync（照白天判的记录文件）。每写一行删一次：日子早于"这一进程写过的最晚的日子 − ``recent_days``"
  的整份删（比清单往回看的范围多留一天）。写不成、删不成都只写日志并计数，不抛。
- 读口 ``TreeRecentRecords``：这一轮开口那一天往前共 ``recent_days`` 天，先读还没落树的判断、再一天一天读树（``read_days``，
  不走缓存，词不换算），用树上这几天全部事件的 ``chain_digest`` 去掉没落树那一路里已经在树上的；按开口时刻到小文件里取是哪场
  对话和原话，取不到的不交。正赶上归约在删判断时整组重读一次，再不行只列树上的；树上某一天、小文件某一天读不出的跳过这一天，
  都写日志并计数。

这份小文件不是预测层"说了"的流水（``<foresight_root>/<lane>/said/``）。
"""

from __future__ import annotations

import json
import logging
import os
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from habitus.behavior.kinds.ids import Lane
from habitus.behavior.kinds.pick.picker import PastRecord
from habitus.behavior.tree import BehaviorTree
from habitus.config import HabitusConfig
from habitus.infrastructure.store.filesystem import ensure_real_directory, require_safe_artifact_path
from habitus.runtime.dated_files import prune_dated
from habitus.series.model import SeriesRecord
from habitus.series.reader import SeriesReader, unsealed_records

if TYPE_CHECKING:
    from habitus.runtime.behavior import BehaviorDomainConfigs

logger = logging.getLogger("habitus.pick_records")

PICK_TURN_SCHEMA = "habitus.pick_turn/v1"
PICK_TURN_DIRECTORY = "pick_turns"
_SUFFIX = ".jsonl"
_KEYS = frozenset({"schema", "at", "conversation", "said"})


@dataclass(frozen=True)
class PickTurnDay:
    """读回的一天：开口时刻（UTC）→ （是哪场对话, 他说的那一段）（同一时刻写了多行的取最后一行），读不出的行数。"""

    turns: Mapping[datetime, tuple[str, str]]
    unreadable: int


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

    def note(self, *, at: datetime, conversation: str, said: str) -> None:
        day = at.astimezone(self.zone).date()
        row = {"schema": PICK_TURN_SCHEMA, "at": at.isoformat(), "conversation": conversation, "said": said}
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
        """那一天的各行（开口时刻按 UTC 作键）；没有文件是空的。不是普通文件、读不出（不是"没有"）原样抛出，由读口按天隔离。
        按 ``\n`` 切行、每行严格按 UTF-8 解，坏字节的行算读不出。"""

        path = self.path(day)
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                raise OSError(f"pick turn file is not a regular file: {path}")
            data = path.read_bytes()
        except FileNotFoundError:
            return PickTurnDay({}, 0)
        turns: dict[datetime, tuple[str, str]] = {}
        unreadable = 0
        for raw in data.split(b"\n"):
            if not raw.strip():
                continue
            decoded = _decode(raw)
            if decoded is None or decoded[0].astimezone(self.zone).date() != day:
                unreadable += 1
                continue
            turns[decoded[0].astimezone(UTC)] = decoded[1:]  # 同一个开口时刻写了多行的，后面的盖掉前面的
        return PickTurnDay(turns, unreadable)


def _decode(raw: bytes) -> tuple[datetime, str, str] | None:
    try:
        payload: Any = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(payload, dict) or set(payload) != _KEYS or payload["schema"] != PICK_TURN_SCHEMA:
        return None
    at, conversation, said = payload["at"], payload["conversation"], payload["said"]
    if not all(isinstance(value, str) for value in (at, conversation, said)):
        return None
    try:
        moment = datetime.fromisoformat(at)
    except ValueError:
        return None
    return None if moment.utcoffset() is None else (moment, conversation, said)


class WordedJudgements(Protocol):
    """还没落树、带着词的判断从哪读（``runtime.unsealed.WordedFromJudgements``）。"""

    def worded(self) -> tuple[dict[str, object], ...]: ...


class TreeRecentRecords:
    """读口：没落树的判断 + 树上的事件（这一支），对上小文件。``reader`` 不带换算口：词原样交给选词器，显示与换算只用它那一次的
    词表。"""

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

    def recent(self, at: datetime) -> Sequence[PastRecord]:
        today = at.astimezone(self.zone).date()
        days = tuple(today - timedelta(days=back) for back in reversed(range(self.recent_days)))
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
        turns = self._turns(days)
        found = ((record, record.started_at.astimezone(UTC)) for record in records)
        return tuple(
            PastRecord(record.started_at.astimezone(self.zone), *turns[moment], record.kind_token)
            for record, moment in found
            if moment in turns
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

    def _turns(self, days: tuple[date, ...]) -> dict[datetime, tuple[str, str]]:
        turns: dict[datetime, tuple[str, str]] = {}
        for day in days:
            try:
                read = self.log.read(day)
            except Exception:
                self.unreadable_note_days += 1
                logger.warning(
                    "recent records: pick turn file for %s was not readable (%d so far)", day,
                    self.unreadable_note_days, exc_info=True,
                )  # fmt: skip
                continue
            if read.unreadable:
                self.unreadable_note_lines += read.unreadable
                logger.warning("recent records: %d unreadable pick turn lines on %s", read.unreadable, day)
            turns.update(read.turns)
        return turns


def session_pick_ports(
    lane: Lane,
    root: Path,
    unsealed: WordedJudgements,
    tree: BehaviorTree,
    config: HabitusConfig,
    domain: BehaviorDomainConfigs,
) -> tuple[TreeRecentRecords, PickTurnLog] | None:
    """选词器【最近的记录】的读口与写口：只有会话一支有（``root`` 是这一支在树外的根 ``<behavior_root>/session``），物理一支
    是 None。构造不碰盘。"""

    if lane is not Lane.SESSION:
        return None
    zone, kinds = config.locale.zone(), domain.kinds
    log = PickTurnLog(root, zone=zone, recent_days=kinds.recent_days)
    reader = SeriesReader(tree, (), name="pick")
    return TreeRecentRecords(unsealed=unsealed, reader=reader, log=log, zone=zone, recent_days=kinds.recent_days), log


__all__ = [
    "PICK_TURN_DIRECTORY",
    "PICK_TURN_SCHEMA",
    "PickTurnDay",
    "PickTurnLog",
    "TreeRecentRecords",
    "WordedJudgements",
    "session_pick_ports",
]
