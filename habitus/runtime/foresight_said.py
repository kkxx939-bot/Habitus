"""提醒"说了"的流水（裁定 129、133）：``<foresight_root>/<lane>/said/<那一天>.jsonl``，转写里实证 agent 用宿主的提问工具把提醒摆到
他面前以后由出口加一行（哪条请求、哪件事、哪一天、到线的时刻、问出口的时刻），换代的"算权重表""提醒表"两步只读它
（``runtime.said_days``，裁定 130）。

一行一条 JSON（键排序、带版本号），``O_APPEND`` 一次写一行，不加跨进程锁、不 fsync（照白天判的文件）；只往后加，第二天
不改写。读回时读不出的行（形状、版本、时刻、``day`` 和文件名不一致、写了半行）另数、不算失败；没有文件是"没有"。不按天数清
（权重表每晚用全部历史，被提醒才做的标记也要全部历史的，裁定 130）。``claimed_at`` 是宿主那台机器的时刻（晚上拿它和那一段的
结束比）。
"""

from __future__ import annotations

import json
import os
import stat
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from habitus.config import HabitusConfig
from habitus.foresight.errors import ForesightError
from habitus.infrastructure.store.filesystem import (
    DurablePathIntegrityError,
    append_regular_bytes,
    require_safe_artifact_path,
)

SAID_SCHEMA = "habitus.said/v1"
SAID_DIRECTORY = "said"
_SUFFIX = ".jsonl"
_KEYS = frozenset({"schema", "request_id", "word", "day", "reached_at", "claimed_at"})


@dataclass(frozen=True)
class SaidLine:
    """一条"说了"：出口里哪条请求（``request_id``）、哪件事（词的编号）、哪一天，到线的时刻（请求的 ``formed_at``）和被宿主
    取走的时刻（宿主的钟）。"""

    request_id: str
    word: str
    day: date
    reached_at: datetime
    claimed_at: datetime

    def __post_init__(self) -> None:
        for label in ("request_id", "word"):
            if not getattr(self, label):
                raise ForesightError(f"said line {label} must be non-empty text")
        for label in ("reached_at", "claimed_at"):
            if getattr(self, label).utcoffset() is None:
                raise ForesightError(f"said line {label} must be a timezone-aware datetime")


@dataclass(frozen=True)
class SaidRead:
    """读回的一天：读得出的各行（文件里的先后）、读不出的行数、有没有这个文件。"""

    lines: tuple[SaidLine, ...]
    unreadable: int
    found: bool


class SaidLog:
    """一支的"说了"流水（``root`` 是 ``<foresight_root>/<lane>``）。"""

    def __init__(self, root: str | Path, *, lane: str) -> None:
        self.root = Path(root)
        self.lane = lane
        self.directory = self.root / SAID_DIRECTORY

    def path(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}{_SUFFIX}"

    def append(self, line: SaidLine) -> None:
        data = (json.dumps(_encode(line), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        append_line(self.root, self.path(line.day), data, label="said lines")

    def heal_tail(self, day: date) -> None:
        """在锁内调用：若当日流水尾残留未换行半行，先补一个换行符隔离残行，再由后续 ``append`` 独立成行。"""

        path = self.path(day)
        if _needs_leading_newline(self.root, path, label="said lines"):
            append_regular_bytes(path, b"\n", artifact_root=self.root, retry_short_writes=False, label="said lines")

    def read(self, day: date) -> SaidRead:
        """同一天里同一个 ``request_id`` 只留第一次出现的那一行（重复的行不算读不出）。"""

        path = self.path(day)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            if os.path.lexists(path) or (os.path.lexists(self.directory) and not self.directory.is_dir()):
                raise  # 那一天的文件项或 said 目录项在、却指向不存在的地方：读不了，不是"没有"
            return SaidRead((), 0, False)
        lines: list[SaidLine] = []
        seen: set[str] = set()
        unreadable = 0
        for raw in text.splitlines():
            if not raw.strip():
                continue
            line = _decode(raw)
            if line is None or line.day != day:
                unreadable += 1
            elif line.request_id not in seen:
                seen.add(line.request_id)
                lines.append(line)
        return SaidRead(tuple(lines), unreadable, True)


def _needs_leading_newline(root: Path, path: Path, *, label: str) -> bool:
    """若目标常规文件已存在、非空且末尾缺换行（上次短写/崩盘残行），补前置换行以隔离残行（不跟随软链/联接，兼容 Windows 长路径）。"""

    try:
        safe = require_safe_artifact_path(root, path, label=label)
        target: str | Path = safe
        if sys.platform == "win32":
            from habitus.infrastructure.store.filesystem import windows_api

            target = windows_api.extended_path(os.path.abspath(safe))
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except (OSError, DurablePathIntegrityError):
        return False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode) or os.lseek(fd, 0, os.SEEK_END) <= 0:
            return False
        os.lseek(fd, -1, os.SEEK_END)
        return os.read(fd, 1) != b"\n"
    except OSError:
        return False
    finally:
        os.close(fd)


def append_line(root: Path, path: Path, data: bytes, *, label: str, heal_tail: bool = False) -> None:
    """往 ``root`` 下的一个只追加文件里一次写一行（不 fsync）；只写进半行时抛 ``OSError``；
    在锁内调用且 ``heal_tail=True`` 时，若文件尾残留未换行残行则前置 ``\\n`` 隔离。"""

    payload = b"\n" + data if heal_tail and _needs_leading_newline(root, path, label=label) else data
    append_regular_bytes(path, payload, artifact_root=root, retry_short_writes=False, label=label)


def said_log_of(config: HabitusConfig, lane: str) -> SaidLog:
    """一支的"说了"流水，住这一支的预测根下。"""

    return SaidLog(config.foresight_root / lane, lane=lane)


def _encode(line: SaidLine) -> dict[str, object]:
    return {
        "schema": SAID_SCHEMA,
        "request_id": line.request_id,
        "word": line.word,
        "day": line.day.isoformat(),
        "reached_at": line.reached_at.isoformat(),
        "claimed_at": line.claimed_at.isoformat(),
    }


def _decode(raw: str) -> SaidLine | None:
    """一行读回成一条；形状、版本、时刻任何一样不对是 None。"""

    try:
        payload: Any = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(payload, dict) or set(payload) != _KEYS or payload["schema"] != SAID_SCHEMA:
        return None
    if not all(isinstance(payload[key], str) for key in _KEYS):
        return None
    try:
        return SaidLine(
            request_id=payload["request_id"],
            word=payload["word"],
            day=date.fromisoformat(payload["day"]),
            reached_at=datetime.fromisoformat(payload["reached_at"]),
            claimed_at=datetime.fromisoformat(payload["claimed_at"]),
        )
    except (ValueError, ForesightError):
        return None


__all__ = ["SAID_DIRECTORY", "SAID_SCHEMA", "SaidLine", "SaidLog", "SaidRead", "append_line", "said_log_of"]
