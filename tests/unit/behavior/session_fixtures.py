"""会话 lane 测试共用的夹具：造消息与轮、真实的行为侧存储、照脚本回答的模型。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from habitus.behavior.fusion import BehaviorFusionReceiptStore, BehaviorJudgementStore
from habitus.behavior.fusion.coverage import BehaviorCoverageIndex
from habitus.behavior.fusion.lanes.session import (
    SessionLane,
    SessionLaneConfig,
    SessionMessage,
    SessionMessageRole,
    SessionTurnDescriber,
    SessionTurnRecorder,
    TurnPick,
)
from habitus.behavior.observation import BehaviorObservationStore
from habitus.behavior.retry import RetryBacklogStore
from habitus.model_client import ChatClient, ChatModelConfig, ProviderConfig, StructuredChatClient
from tests.lock_store import ProcessLocalLockStore
from tests.unit.behavior.scripted_provider import ScriptedProvider

ZONE = ZoneInfo("Asia/Shanghai")
START = datetime(2026, 7, 26, 9, 58, tzinfo=UTC)  # 本地 17:58
SUBJECT = "家庭成员A"


def at(minutes: float) -> datetime:
    return START + timedelta(minutes=minutes)


def prompt(
    sequence: int,
    text: str,
    *,
    minutes: float = 0.0,
    mid_turn: bool = False,
    answers: tuple[tuple[str, str], ...] = (),
) -> SessionMessage:
    return SessionMessage(sequence, at(minutes), SessionMessageRole.PROMPT, text, mid_turn=mid_turn, answers=answers)


def reply(sequence: int, text: str, *, minutes: float = 1.0) -> SessionMessage:
    return SessionMessage(sequence, at(minutes), SessionMessageRole.COMPLETION, text)


def call(sequence: int, name: str, arguments: str, *, call_id: str, minutes: float = 0.5) -> SessionMessage:
    return SessionMessage(
        sequence, at(minutes), SessionMessageRole.TOOL_CALL, arguments, tool_name=name, tool_call_id=call_id
    )


def result(
    sequence: int,
    text: str,
    *,
    call_id: str,
    failed: bool = False,
    minutes: float = 0.6,
    name: str | None = None,
) -> SessionMessage:
    return SessionMessage(
        sequence, at(minutes), SessionMessageRole.TOOL_RESULT, text, tool_name=name, tool_call_id=call_id, failed=failed
    )


def description(name: str = "统计本地项目代码行数", **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "name": name,
        "summary": "他问项目有多少行代码；助手重新统计后给出行数与文件数。",
        "goal": "了解项目当前的代码规模",
        "steps": ["统计各目录的代码行数", "汇总并与上次对比"],
    }
    body.update(overrides)
    return body


class Stores:
    """一套真实的行为侧存储（观测、判断、回执、覆盖索引），落在临时目录里。"""

    def __init__(self, root: Path) -> None:
        self.observations = BehaviorObservationStore(root)
        self.judgements = BehaviorJudgementStore(root)
        self.receipts = BehaviorFusionReceiptStore(root, lock_store=ProcessLocalLockStore())
        self.coverage = BehaviorCoverageIndex(root)
        self.now = at(130)
        self.backlog = RetryBacklogStore(root, max_items=100)

    def recorder(self) -> SessionTurnRecorder:
        return SessionTurnRecorder(
            observations=self.observations,
            judgements=self.judgements,
            receipts=self.receipts,
            coverage=self.coverage,
            primary_subject=SUBJECT,
            zone=ZONE,
            clock=lambda: self.now,
        )


def client(
    bodies: list[dict[str, Any]], *, validation_retries: int = 1
) -> tuple[StructuredChatClient, ScriptedProvider]:
    provider = ScriptedProvider(bodies)
    config = ChatModelConfig(
        route=ProviderConfig(
            provider="fake",
            adapter="openai_compatible_chat",
            model="fake-1",
            base_url="https://example.invalid",
            credential_ref="FAKE_KEY",
        ),
        context_window_tokens=128_000,
        max_output_tokens=8_000,
        structured_output_mode="json_schema",
    )
    return StructuredChatClient(ChatClient(config, provider), validation_retries=validation_retries), provider


class FixedPicker:
    """会话 lane 的选词口替身：每轮都选同一个词，记下调了几次（这些测试管的是"描述这一轮"，选词另有测试）。"""

    def __init__(self, token: str = "s-k0001", *, continued_token: str | None = None) -> None:
        self.token = token
        self.continued_token = continued_token
        self.calls = 0

    async def pick_turn(
        self,
        *,
        conversation: str,
        at: datetime,
        material: str,
        instruction: str | None = None,
        turn_id: str | None = None,
        completed_at: datetime | None = None,
        workspace: str | None = None,
        is_opener: bool | None = None,
        stage_thread: bool = False,
    ) -> str | TurnPick:
        self.calls += 1
        if self.continued_token is not None:
            return TurnPick(self.token, self.continued_token)
        return self.token


def lane(
    stores: Stores,
    bodies: list[dict[str, Any]],
    *,
    config: SessionLaneConfig | None = None,
    turn_recorded: Any = None,
    picker: Any = None,
) -> tuple[SessionLane, ScriptedProvider]:
    chat, provider = client(bodies)
    describer = SessionTurnDescriber(chat, zone=ZONE, config=config)
    built = SessionLane(
        describer,
        stores.recorder(),
        picker=FixedPicker() if picker is None else picker,
        backlog=stores.backlog,
        turn_recorded=turn_recorded,
    )
    return built, provider
