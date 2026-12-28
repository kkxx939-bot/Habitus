"""白天判的现场（裁定 128、129）：真实组合根（预测层、语义树都开着）、手工造的权重表和提醒表记录、按脚本选词的模型替身，轮经
正常的路记下；出口就是组合根造的那一个，取的时候给它拨服务端的钟。

例子里的钟点都是那一天的本地时刻（东八区）；w、A、B、C、V 是词。
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from habitus.behavior.fusion.lanes.session import SessionMessage, SessionMessageRole, split_turns
from habitus.conversation.source import ConversationSourceEnvelope, conversation_source_request_digest
from habitus.foundation.integrity import canonical_digest
from habitus.pre.conversation import ConversationAdapterContext, ConversationAdapterRegistry
from habitus.runtime.foresight_outlet import OPTIONS
from habitus.runtime.generation_weights import scene_branch_root
from habitus.scene.weights import WeightTable, WordEntry
from habitus.scene.weights.gate_day import GateDay
from habitus.scene.weights.gate_model import GateTable, WordGate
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


HOST = "claude-code"


class DaytimeSite:
    """一份装好的运行时；``record`` 让一轮经会话 lane 正常记下（选词按 ``pick`` 答）。``gate`` 是 ``scene.gate`` 的覆盖项，
    ``weights`` 是 ``scene.weights`` 的覆盖项；``foresight`` 是预测层开不开（默认开）。"""

    def __init__(
        self,
        tmp_path: Path,
        *,
        gate: dict[str, Any] | None = None,
        weights: dict[str, Any] | None = None,
        foresight: bool = True,
    ) -> None:
        def edit(raw: dict[str, Any]) -> None:
            raw["foresight"] = {"enabled": foresight}
            if gate is not None:
                raw["scene"]["gate"] = dict(gate)
            if weights is not None:
                raw["scene"]["weights"] = {**raw["scene"].get("weights", {}), **weights}

        self.tmp_path = tmp_path
        self.site = Site(tmp_path, edit=edit)
        self.runtime, self.router = self.site.runtime, self.site.router
        self.session = self.site.session
        self.lane = self.site.branches.session_lane
        self.config = self.runtime.config
        self._sequences: dict[str, int] = {}

    @property
    def hook(self) -> Any:
        return self.lane.turn_recorded

    def table(self, *entries: WordEntry, through: date = YESTERDAY) -> WeightTable:
        table = WeightTable("session", through, 4.0, 0.25, 0.93, 30, 6, 0.6, {item.word: item for item in entries})
        WeightStore(
            scene_branch_root(self.config, "session"),
            lane="session",
            fallback_generations=self.config.lifecycle.fallback_generations,
        ).write(table)
        return table

    def gate(self, day: date, line: float, words: dict[str, WordGate] | None = None) -> GateDay:
        """手工放一份第 ``day`` 天的提醒表记录（空账），当晚算完的基准线是 ``line``、每件事的状态是 ``words``。"""

        target = round(0.90 - line, 10)
        record = GateDay("session", day, day - timedelta(days=1), None, 0.70, (), GateTable(target, line, words or {}))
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

    def record(
        self,
        start: datetime,
        end: datetime,
        pick: object = None,
        *,
        conversation: str = "conv-a",
        seen_at: datetime | None = None,
        said: str = "帮我办一件事",
    ) -> Any:
        """一轮经正常的路记下；``pick`` 是词的编号，或替身的一种答法（不给是「表外」，``NONE`` 是「非事件」）。``seen_at`` 是口的
        钟（不给是这一轮结束后 30 秒）。"""

        self.script(MISSING if pick is None else pick)
        turn = self.turn(conversation, start, end, said=said)
        if hasattr(self.hook, "clock"):
            # 真实的轮结束以后才到：白天"看到的时刻"取这一轮结束后 30 秒（运行时默认是墙上的钟）
            seen = seen_at if seen_at is not None else end + timedelta(seconds=30)
            self.hook.clock = lambda: seen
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

    # ── 出口、流水 ──

    @property
    def outlet(self) -> Any:
        return self.runtime.components.outlet

    def open_path(self) -> Path:
        return Path(self.config.foresight_root) / "session" / "outlet" / "open.json"

    def rows(self) -> list[dict[str, Any]]:
        """会话一支此刻的可取清单（``open.json`` 的行）。"""

        return list(self.outlet.store.of("session").read_open())

    def claim(self, session: str, at: datetime, *, server: datetime | None = None) -> Any:
        """宿主在 ``at``（宿主的钟）来取；服务端的钟拨到 ``server``（不给是同一刻）。"""

        moment = server if server is not None else at
        self.outlet.clock = lambda: moment
        return self.outlet.claim(HOST, session, at, 3)

    def ask(
        self,
        session: str,
        text: str,
        asked_at: datetime,
        *,
        answer: str = "知道了",
        call_id: str | None = None,
        server: datetime | None = None,
    ) -> int:
        """按真实 ``claude_code`` 转写走一遍 ``observe_envelope``，实证 agent 用提问工具摆出提醒（裁定 133）。"""

        call = call_id or f"ask-{int(asked_at.timestamp())}"
        answered_at = asked_at + timedelta(seconds=1)
        records = [
            {
                "type": "user",
                "timestamp": (asked_at - timedelta(seconds=1)).isoformat(),
                "message": {"role": "user", "content": "帮我看看"},
            },
            {
                "type": "assistant",
                "timestamp": asked_at.isoformat(),
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": call,
                            "name": "AskUserQuestion",
                            "input": {
                                "questions": [
                                    {
                                        "question": text,
                                        "options": [{"label": option} for option in OPTIONS],
                                    }
                                ]
                            },
                        }
                    ],
                },
            },
            {
                "type": "user",
                "timestamp": answered_at.isoformat(),
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": call,
                            "content": f'Your questions have been answered: "{text}"="{answer}"',
                        }
                    ],
                },
            },
            {
                "type": "assistant",
                "timestamp": (answered_at + timedelta(seconds=1)).isoformat(),
                "message": {"role": "assistant", "content": [{"type": "text", "text": "好的。"}]},
            },
        ]
        registry = ConversationAdapterRegistry.with_builtins()
        adapted = registry.adapt(
            "claude_code", {"records": records}, ConversationAdapterContext(session, 0, asked_at)
        )
        started_on = asked_at.date()
        digest = conversation_source_request_digest(
            conversation_id=session,
            started_on=started_on,
            protocol="claude_code",
            batch=adapted.batch,
            after_turn=adapted.after_turn,
            omit_tool_call_ids=frozenset(),
        )
        envelope = ConversationSourceEnvelope.create(
            conversation_id=session,
            started_on=started_on,
            protocol="claude_code",
            batch=adapted.batch,
            after_turn=adapted.after_turn,
            omit_tool_call_ids=frozenset(),
            delivery_id=canonical_digest(f"{session}:{call}:{asked_at.isoformat()}"),
            request_digest=digest,
            recorded_at=answered_at,
        )
        moment = server if server is not None else answered_at
        self.outlet.clock = lambda: moment
        return int(self.outlet.observe_envelope(envelope, registry=registry))

    def claimed(self) -> dict[str, dict[str, Any]]:
        return dict(self.outlet.store.claims())

    def said(self, day: date = DAY) -> list[dict[str, Any]]:
        path = Path(self.config.foresight_root) / "session" / "said" / f"{day.isoformat()}.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def close(self) -> None:
        asyncio.run(self.runtime.close())


__all__ = [
    "A",
    "B",
    "C",
    "DAY",
    "HOST",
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
