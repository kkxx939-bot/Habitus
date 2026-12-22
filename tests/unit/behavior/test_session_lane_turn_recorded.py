"""会话 lane 的"这一轮记下来了"的口（片 4b）：只有正常描述、选词、记成的那一轮调它，交出的只有普通值；调用在 ``_consume`` 的
``try/except`` 外面——口漏出的异常不会被当成描述失败、把刚记下的判断改写成「错误」。重试成功、接着写完、写完了的、通知轮、
放弃、落「错误」、补救都不调。"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.fusion.lanes.session import split_turns
from habitus.behavior.fusion.lanes.session.lane import NoTurnRecorded, SessionLane, TurnDisposition
from habitus.foundation.lifecycle import DeterministicFailure
from tests.unit.behavior.session_fixtures import FixedPicker, Stores, at, description, lane, prompt, reply

CONVERSATION = "conv-hook"


class Spy:
    """记下每一次调用交出来的值；``error`` 给了就在记下以后抛它。"""

    def __init__(self, error: BaseException | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error = error

    async def recorded(self, **facts: Any) -> None:
        self.calls.append(facts)
        if self.error is not None:
            raise self.error


def one_turn(*messages: Any) -> Any:
    (turn,) = split_turns(CONVERSATION, messages)
    return turn


def test_a_described_turn_hands_over_plain_facts_once(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    spy = Spy()
    session, _provider = lane(stores, [description()], turn_recorded=spy)
    turn = one_turn(prompt(0, "统计一下代码行数"), reply(1, "一共一万行。", minutes=3))

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.RECORDED
    assert outcome.kind_token == "s-k0001"
    assert outcome.continued_token is None
    assert spy.calls == [
        {
            "key": turn.key,
            "conversation": turn.identity,
            "kind_token": "s-k0001",
            "instructed_at": turn.instructed_at,
            "completed_at": turn.completed_at,
            "judgement_id": outcome.judgement_id,
        }
    ]  # 普通轮不传 continued_token
    assert spy.calls[0]["completed_at"] == at(3)  # 这一轮最后一条消息的时刻，不是他最后一次开口
    for value in spy.calls[0].values():
        assert value is None or isinstance(value, str | datetime)


def test_a_continued_turn_passes_its_transient_target_without_persisting_it(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    spy = Spy()
    session, _provider = lane(
        stores, [description()], turn_recorded=spy, picker=FixedPicker("s-续话", continued_token="s-k0005")
    )
    turn = one_turn(prompt(0, "接着刚才那份报告改"), reply(1, "改好了。", minutes=2))

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.RECORDED
    assert (outcome.kind_token, outcome.continued_token) == ("s-续话", "s-k0005")
    assert spy.calls[0]["kind_token"] == "s-续话"
    assert spy.calls[0]["continued_token"] == "s-k0005"
    (stored,) = stores.judgements.list()
    assert stored["kind_token"] == "s-续话"
    assert "continued_token" not in stored


class SixArgumentHook:
    """没有 ``continued_token`` 参数的旧实现。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def recorded(
        self,
        *,
        key: str,
        conversation: str,
        kind_token: str,
        instructed_at: datetime,
        completed_at: datetime,
        judgement_id: str,
    ) -> None:
        self.calls.append({"key": key, "kind_token": kind_token, "judgement_id": judgement_id})


def test_an_old_six_argument_hook_still_works_on_an_ordinary_turn(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    hook = SixArgumentHook()
    session, _provider = lane(stores, [description()], turn_recorded=hook)
    turn = one_turn(prompt(0, "统计一下代码行数"), reply(1, "一共一万行。"))

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.RECORDED
    assert hook.calls == [{"key": turn.key, "kind_token": "s-k0001", "judgement_id": outcome.judgement_id}]


def test_a_continued_turn_hands_the_target_to_the_hook_as_a_keyword(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    spy = Spy()
    session, _provider = lane(
        stores, [description()], turn_recorded=spy, picker=FixedPicker("s-续话", continued_token="s-k0003")
    )
    turn = one_turn(prompt(0, "接着刚才那份总结写"), reply(1, "写好了。"))

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert spy.calls == [{**_facts(turn, "s-续话", str(outcome.judgement_id)), "continued_token": "s-k0003"}]


def test_without_a_hook_the_lane_runs_on_the_do_nothing_default(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, _provider = lane(stores, [description()])
    turn = one_turn(prompt(0, "统计一下代码行数"), reply(1, "一共一万行。"))

    assert isinstance(session.turn_recorded, NoTurnRecorded)
    (outcome,) = asyncio.run(session.consume((turn,)))
    assert outcome.disposition is TurnDisposition.RECORDED
    assert asyncio.run(NoTurnRecorded().recorded(**_facts(turn, "s-k0001", "j"), continued_token="s-k0002")) is None


def _facts(turn: Any, token: str, judgement_id: str) -> dict[str, Any]:
    return {
        "key": turn.key,
        "conversation": turn.identity,
        "kind_token": token,
        "instructed_at": turn.instructed_at,
        "completed_at": turn.completed_at,
        "judgement_id": judgement_id,
    }


def test_a_turn_already_written_does_not_call_the_hook_again(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    spy = Spy()
    session, _provider = lane(stores, [description()], turn_recorded=spy)
    turn = one_turn(prompt(0, "统计一下代码行数"), reply(1, "一共一万行。"))

    asyncio.run(session.consume((turn,)))
    (again,) = asyncio.run(session.consume((turn,)))

    assert again.disposition is TurnDisposition.ALREADY_RECORDED
    assert len(spy.calls) == 1


def test_a_notice_turn_does_not_call_the_hook(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    spy = Spy()
    session, provider = lane(stores, [description()], turn_recorded=spy)
    turn = one_turn(prompt(0, "<task-notification>done</task-notification>"), reply(1, "回归全过。"))

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.RECORDED  # 「非事件」照样记成
    assert provider.calls == 0
    assert spy.calls == []


def test_an_error_turn_and_its_successful_retry_do_not_call_the_hook(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    bad = description(name="..")
    spy = Spy()
    session, _provider = lane(stores, [bad, bad, description()], turn_recorded=spy)
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))

    (outcome,) = asyncio.run(session.consume((turn,)))
    assert outcome.disposition is TurnDisposition.ERROR
    retried = asyncio.run(session.retry(turn))

    assert retried.disposition is TurnDisposition.RECORDED
    assert spy.calls == []


def test_a_given_up_source_does_not_call_the_hook(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    spy = Spy()
    session, provider = lane(stores, [description()], turn_recorded=spy)
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))

    (outcome,) = asyncio.run(session.abandon((turn,), reason="gave up"))

    assert outcome.disposition is TurnDisposition.ERROR
    assert provider.calls == 0
    assert spy.calls == []


def test_a_turn_finished_after_an_interruption_does_not_call_the_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = Stores(tmp_path)
    spy = Spy()
    session, _provider = lane(stores, [description("第一次的说法"), description("第二次的说法")], turn_recorded=spy)
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))

    def crash(*_: object, **__: object) -> None:
        raise RuntimeError("进程崩溃")

    with monkeypatch.context() as patched:
        patched.setattr(stores.receipts, "put", crash)
        with pytest.raises(RuntimeError):
            asyncio.run(session.consume((turn,)))
    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.ALREADY_RECORDED
    assert spy.calls == []


def test_salvage_does_not_call_the_hook(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    spy = Spy()
    session, provider = lane(stores, [description()], turn_recorded=spy)
    turn = one_turn(prompt(0, "继续"), reply(1, "拆完了。"))

    (outcome,) = session.salvage((turn,))

    assert outcome.disposition is TurnDisposition.ERROR
    assert provider.calls == 0
    assert spy.calls == []


@pytest.mark.parametrize(
    "error", [DeterministicFailure("口里没料到的错"), RuntimeError("口里没料到的错")], ids=["deterministic", "runtime"]
)
def test_an_error_leaking_from_the_hook_never_rewrites_the_turn_as_an_error(tmp_path: Path, error: Exception) -> None:
    """口漏出来的异常不在 ``_consume`` 的 try 里：这一轮照常记成、判断还在、不是「错误」，也不进重试堆；异常往上走（这份源之后
    重做时这一轮已经写完，不会再调口）。"""

    stores = Stores(tmp_path)
    spy = Spy(error)
    session, _provider = lane(stores, [description()], turn_recorded=spy)
    turn = one_turn(prompt(0, "统计一下代码行数"), reply(1, "一共一万行。"))

    with pytest.raises(type(error)):
        asyncio.run(session.consume((turn,)))

    assert len(spy.calls) == 1
    (stored,) = stores.judgements.list()
    assert stored["behavior"] == "统计本地项目代码行数" and stored["status_basis"] != "error"
    assert session.recorder.is_recorded(turn)
    assert stores.backlog.snapshot().items == ()
    (again,) = asyncio.run(session.consume((turn,)))
    assert again.disposition is TurnDisposition.ALREADY_RECORDED
    assert len(spy.calls) == 1


def test_the_hook_is_given_at_construction_and_cannot_be_attached_later(tmp_path: Path) -> None:
    """口只从构造器进来（不用延迟 setter 注入）：没有事后接上的方法。"""

    spy = Spy()
    session, _provider = lane(Stores(tmp_path), [description()], turn_recorded=spy)

    assert session.turn_recorded is spy
    assert not hasattr(SessionLane, "attach_turn_recorded")
