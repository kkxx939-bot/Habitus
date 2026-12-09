"""白天判的记录文件（裁定 119、128、129）：``<foresight_root>/<lane>/gate/<那一天>.jsonl``，一行一条 JSON（键排序、带版本号），
``O_APPEND`` 一次写一行，不加跨进程锁、不 fsync（照模型队列流水）；口那一天第一次真的去看时就建出来（一条都没记也有一个空
文件），没有文件的日子对账都是 0。读回时读不出的行另数、不算失败；换代写成以后按 ``scene.generation_kept_days`` 清
（``LaneGate.prune``）。白天的文件只往后加，第二天不改写。一行的值对象与对账在 ``scene.weights.daytime``。版本
``habitus.daytime_gate/v2``：一行带这一段第一次被看到此刻在线上那一轮的判定 ``verdict``（"说""第1关""第2关""第4关""第3关"，中文原样）；
v1 的旧行读成"读不出"，不迁移。
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from habitus.config import HabitusConfig
from habitus.infrastructure.store.filesystem import ensure_real_directory, require_safe_artifact_path
from habitus.runtime.dated_files import prune_dated
from habitus.scene.weights.daytime import DaytimeLine
from habitus.scene.weights.gate_model import Verdict

DAYTIME_SCHEMA = "habitus.daytime_gate/v2"
DAYTIME_DIRECTORY = "gate"
_SUFFIX = ".jsonl"
#: 一行里每个键和它的 JSON 类型（``float`` 也收整数，``int`` 不收布尔）。
_SHAPE: Mapping[str, type] = {
    "schema": str,
    "seen_at": str,
    "key": str,
    "judgement_id": str,
    "word": str,
    "day": str,
    "segment": int,
    "reached_at": str,
    "confidence": float,
    "verdict": str,
    "table_through": str,
    "gate_day": str,
}
#: 许 ``null`` 的键（用的是起步表时没有提醒表记录的日子）。
_NULLABLE = frozenset({"gate_day"})


@dataclass(frozen=True)
class DaytimeRead:
    """读回的一天：读得出的各行、读不出的行数、有没有这个文件。"""

    lines: tuple[DaytimeLine, ...]
    unreadable: int
    found: bool


class DaytimeLog:
    """一支白天判的文件（``root`` 是 ``<foresight_root>/<lane>``）。"""

    def __init__(self, root: str | Path, *, lane: str) -> None:
        self.root = Path(root)
        self.lane = lane
        self.directory = self.root / DAYTIME_DIRECTORY

    def path(self, day: date) -> Path:
        return self.directory / f"{day.isoformat()}{_SUFFIX}"

    def start(self, day: date) -> None:
        """那一天的文件不存在就建一个空的（已有的一个字节都不动）。"""

        self._write(day, b"")

    def append(self, line: DaytimeLine) -> None:
        text = json.dumps(_encode(line), ensure_ascii=False, sort_keys=True) + "\n"
        self._write(line.day, text.encode("utf-8"))

    def _write(self, day: date, data: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        ensure_real_directory(self.directory, artifact_root=self.root)
        path = require_safe_artifact_path(self.root, self.path(day), label="daytime gate lines")
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        try:
            if data:
                os.write(descriptor, data)
        finally:
            os.close(descriptor)

    def read(self, day: date) -> DaytimeRead:
        try:
            text = self.path(day).read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return DaytimeRead((), 0, False)
        lines: list[DaytimeLine] = []
        unreadable = 0
        for raw in text.splitlines():
            if not raw.strip():
                continue
            line = _decode(raw)
            if line is None or line.day != day:
                unreadable += 1
            else:
                lines.append(line)
        return DaytimeRead(tuple(lines), unreadable, True)

    def prune(self, newest: date, kept_days: int) -> int:
        """删掉早于 ``newest − kept_days`` 的日子，返回删了几份。"""

        if not self.directory.is_dir():
            return 0
        return prune_dated(self.directory, self.root, newest - timedelta(days=kept_days), suffix=_SUFFIX)


def daytime_log_of(config: HabitusConfig, lane: str) -> DaytimeLog:
    """一支白天判的文件，住这一支的预测根下。"""

    return DaytimeLog(config.foresight_root / lane, lane=lane)


def _encode(line: DaytimeLine) -> dict[str, object]:
    return {
        "schema": DAYTIME_SCHEMA,
        "seen_at": line.seen_at.isoformat(),
        "key": line.key,
        "judgement_id": line.judgement_id,
        "word": line.word,
        "day": line.day.isoformat(),
        "segment": line.segment,
        "reached_at": line.reached_at.isoformat(),
        "confidence": line.confidence,
        "verdict": line.verdict.value,
        "table_through": line.table_through.isoformat(),
        "gate_day": None if line.gate_day is None else line.gate_day.isoformat(),
    }


def _shaped(payload: object) -> bool:
    if not isinstance(payload, dict) or set(payload) != set(_SHAPE) or payload["schema"] != DAYTIME_SCHEMA:
        return False
    for key, kind in _SHAPE.items():
        value = payload[key]
        if value is None and key in _NULLABLE:
            continue
        if isinstance(value, bool) and kind is not bool:
            return False
        if not isinstance(value, (int, float) if kind is float else kind):
            return False
    return True


def _decode(raw: str) -> DaytimeLine | None:
    """一行读回成一条；形状、版本、时刻任何一样不对是 None。"""

    try:
        payload: Any = json.loads(raw)
    except ValueError:
        return None
    if not _shaped(payload):
        return None
    try:
        seen_at, reached_at = datetime.fromisoformat(payload["seen_at"]), datetime.fromisoformat(payload["reached_at"])
        line = DaytimeLine(
            seen_at=seen_at,
            key=payload["key"],
            judgement_id=payload["judgement_id"],
            word=payload["word"],
            day=date.fromisoformat(payload["day"]),
            segment=payload["segment"],
            reached_at=reached_at,
            confidence=float(payload["confidence"]),
            verdict=Verdict(payload["verdict"]),
            table_through=date.fromisoformat(payload["table_through"]),
            gate_day=None if payload["gate_day"] is None else date.fromisoformat(payload["gate_day"]),
        )
    except ValueError:
        return None
    return line if seen_at.utcoffset() is not None and reached_at.utcoffset() is not None else None


__all__ = ["DAYTIME_SCHEMA", "DaytimeLog", "DaytimeRead", "daytime_log_of"]
