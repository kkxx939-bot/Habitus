"""提醒"说了"的流水（裁定 129）：``<foresight_root>/<lane>/said/<那一天>.jsonl``，提醒被宿主取走时由出口加一行（哪条请求、哪件事、
哪一天、到线的时刻、取走的时刻），换代的"提醒表"一步只读它。

一行一条 JSON（键排序、带版本号），``O_APPEND`` 一次写一行，不加跨进程锁、不 fsync（照白天记到线的文件）；只往后加，第二天
不改写。读回时读不出的行（形状、版本、时刻、``day`` 和文件名不一致、写了半行）另数、不算失败；没有文件是"没有"。换代写成以后按
``scene.generation_kept_days`` 清（``LaneGate.prune``）。``claimed_at`` 是宿主那台机器的时刻（晚上拿它和那一段的结束比）。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from habitus.config import HabitusConfig
from habitus.foresight.errors import ForesightError
from habitus.infrastructure.store.filesystem import ensure_real_directory, require_safe_artifact_path
from habitus.runtime.dated_files import prune_dated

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
        self.root.mkdir(parents=True, exist_ok=True)
        ensure_real_directory(self.directory, artifact_root=self.root)
        path = require_safe_artifact_path(self.root, self.path(line.day), label="said lines")
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        try:
            os.write(descriptor, data)
        finally:
            os.close(descriptor)

    def read(self, day: date) -> SaidRead:
        try:
            text = self.path(day).read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return SaidRead((), 0, False)
        lines: list[SaidLine] = []
        unreadable = 0
        for raw in text.splitlines():
            if not raw.strip():
                continue
            line = _decode(raw)
            if line is None or line.day != day:
                unreadable += 1
            else:
                lines.append(line)
        return SaidRead(tuple(lines), unreadable, True)

    def prune(self, newest: date, kept_days: int) -> int:
        """删掉早于 ``newest − kept_days`` 的日子，返回删了几份。"""

        if not self.directory.is_dir():
            return 0
        return prune_dated(self.directory, self.root, newest - timedelta(days=kept_days), suffix=_SUFFIX)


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


__all__ = ["SAID_DIRECTORY", "SAID_SCHEMA", "SaidLine", "SaidLog", "SaidRead", "said_log_of"]
