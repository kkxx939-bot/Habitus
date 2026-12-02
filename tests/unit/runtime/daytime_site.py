"""白天记到线的现场（裁定 128）：真实组合根（预测层、语义树都开着）、手工造的权重表和提醒表记录、按脚本选词的模型替身，轮经
正常的路记下。

例子里的钟点都是那一天的本地时刻（东八区）；w、A、B、C、V 是词。
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from habitus.behavior.fusion.lanes.session import SessionMessage, SessionMessageRole, split_turns
from habitus.runtime.generation_weights import scene_branch_root
from habitus.scene.weights import WeightTable, WordEntry
from habitus.scene.weights.gate_day import GateDay
from habitus.scene.weights.gate_model import GateTable
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.store import WeightStore
from tests.unit.word_pick.site import CST, MISSING, NONE, Router, Site, Word, description

DAY = date(2026, 3, 2)
YESTERDAY = DAY - timedelta(days=1)
W, A, B, C, V = "s-k0005", "s-k0002", "s-k0004", "s-k0006", "s-k0003"
TODAY_DID = "今天做过"


def at(clock: str, day: date = DAY) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=CST)


def entry(word: str, *, bias: float = 0.0, weights: dict[tuple[str, ...], float] | None = None) -> WordEntry:
    return WordEntry(word, bias, dict(weights or {}), {}, 20, 1.0, YESTERDAY, (YESTERDAY,), YESTERDAY - timedelta(30))


def _foresight_on(raw: dict[str, Any]) -> None:
    raw["foresight"] = {"enabled": True}


class DaytimeSite:
    """一份装好的运行时；``record`` 让一轮经会话 lane 正常记下（选词按 ``pick`` 答）。"""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.site = Site(tmp_path, edit=_foresight_on)
        self.runtime, self.router = self.site.runtime, self.site.router
        self.session = self.site.session
        self.lane = self.site.branches.session_lane
        self.config = self.runtime.config
        self._sequences: dict[str, int] = {}

    @property
    def hook(self) -> Any:
        return self.lane.turn_recorded

    def table(self, *entries: WordEntry, through: date = YESTERDAY) -> WeightTable:
        table = WeightTable("session", through, 0.1, 10, {item.word: item for item in entries}, None)
        WeightStore(
            scene_branch_root(self.config, "session"),
            lane="session",
            fallback_generations=self.config.lifecycle.fallback_generations,
        ).write(table)
        return table

    def gate(self, day: date, line: float) -> GateDay:
        """手工放一份第 ``day`` 天的提醒表记录（空账），当晚算完的线是 ``line``。"""

        record = GateDay("session", day, day - timedelta(days=1), None, 0.55, (), GateTable(0.2, line))
        GateStore(scene_branch_root(self.config, "session"), lane="session").write(record)
        return record

    def turn(self, conversation: str, start: datetime, end: datetime, said: str = "帮我办一件事") -> Any:
        sequence = self._sequences.get(conversation, 0)
        messages = (
            SessionMessage(sequence, start, SessionMessageRole.PROMPT, said),
            SessionMessage(sequence + 1, end, SessionMessageRole.COMPLETION, "办好了。"),
        )
        self._sequences[conversation] = sequence + 2
        (built,) = split_turns(conversation, messages)
        return built

    def script(self, pick: object) -> None:
        self.router.describes.append(description("办事"))
        self.router.picks.append(Word(pick) if isinstance(pick, str) else pick)

    def record(self, start: datetime, end: datetime, pick: object = None, *, conversation: str = "conv-a") -> Any:
        """一轮经正常的路记下；``pick`` 是词的编号，或替身的一种答法（不给是「表外」，``NONE`` 是「非事件」）。"""

        self.script(MISSING if pick is None else pick)
        turn = self.turn(conversation, start, end)
        if hasattr(self.hook, "clock"):
            # 真实的轮结束以后才到：白天"看到的时刻"取这一轮结束后 30 秒（运行时默认是墙上的钟）
            self.hook.clock = lambda: end + timedelta(seconds=30)
        (outcome,) = asyncio.run(self.lane.consume((turn,)))
        return turn, outcome

    def reduce(self) -> Any:
        return asyncio.run(self.session.reduction_runner.run_once())

    def path(self, day: date = DAY) -> Path:
        return Path(self.config.foresight_root) / "session" / "gate" / f"{day.isoformat()}.jsonl"

    def lines(self, day: date = DAY) -> list[dict[str, Any]]:
        path = self.path(day)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def of(self, word: str, day: date = DAY) -> list[dict[str, Any]]:
        return [line for line in self.lines(day) if line["word"] == word]

    def close(self) -> None:
        asyncio.run(self.runtime.close())


__all__ = [
    "A",
    "B",
    "C",
    "DAY",
    "MISSING",
    "NONE",
    "TODAY_DID",
    "V",
    "W",
    "YESTERDAY",
    "DaytimeSite",
    "Router",
    "at",
    "entry",
]
