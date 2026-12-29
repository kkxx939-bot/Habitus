from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.fusion.lanes.session import TurnHandler, split_turns
from habitus.behavior.fusion.lanes.session.model import encode_turn
from habitus.behavior.retry import (
    Admission,
    Attempt,
    Reduction,
    RetryBacklogStore,
    RetryBatch,
    RetryBranch,
    RetryCause,
    RetryItem,
    RetryKind,
    RetryReport,
    RetryStage,
    retry_id,
)
from habitus.behavior.retry import stage as retry_stage_module
from habitus.model_client import ModelQuotaError, ModelStructuredOutputError
from tests.unit.behavior.session_fixtures import Stores, description, lane, prompt, reply

DAY = date(2026, 10, 20)
AT = datetime(2026, 10, 21, 3, 0, tzinfo=UTC)


def _turn(text: str, start: int):  # type: ignore[no-untyped-def]
    (turn,) = split_turns(f"c-{text}", (prompt(start, text), reply(start + 1, "好的", minutes=start + 2)))
    return turn


def _turn_item(turn, day: date = DAY) -> RetryItem:  # type: ignore[no-untyped-def]
    return RetryItem(
        retry_id(RetryKind.TURN, turn.key), RetryKind.TURN, RetryCause.GIVEN_UP, day, AT, encode_turn(turn)
    )


def _chain_item(name: str, day: date = DAY, cause: RetryCause = RetryCause.UNAVAILABLE) -> RetryItem:
    return RetryItem(
        retry_id(RetryKind.CHAIN, name),
        RetryKind.CHAIN,
        cause,
        day,
        AT,
        {"records": [{"name": name}]},
    )


class _Chains:
    def __init__(self, good: frozenset[str] = frozenset()) -> None:
        self.good = good
        self.abandoned: list[str] = []
        self.attempted: list[str] = []

    async def attempt(self, item: RetryItem) -> Attempt:
        self.attempted.append(item.payload["records"][0]["name"])
        return Attempt.RESTORED

    def recovered(self, item: RetryItem) -> bool:
        return item.payload["records"][0]["name"] in self.good

    def abandon(self, item: RetryItem) -> None:
        self.abandoned.append(item.payload["records"][0]["name"])


class _Reduce:
    def __init__(self, *outcomes: Reduction) -> None:
        self.runs = 0
        self.outcomes = list(outcomes)

    async def __call__(self) -> Reduction:
        self.runs += 1
        return self.outcomes.pop(0) if self.outcomes else Reduction.DONE


def _stage(stores: Stores, session, chains: _Chains | None = None, reduce: _Reduce | None = None):  # type: ignore[no-untyped-def]
    handlers: dict[RetryKind, Any] = {RetryKind.CHAIN: chains or _Chains()}
    if session is not None:
        handlers[RetryKind.TURN] = TurnHandler(session)
    return RetryStage([RetryBranch("session", stores.backlog, handlers, reduce or _Reduce())])


def test_a_turn_is_recovered_and_its_day_is_closed_to_new_items(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    turn = _turn("统计一下行数", 0)
    stores.backlog.put(_turn_item(turn))
    reduce = _Reduce()

    stage = _stage(stores, session, reduce=reduce)
    report = asyncio.run(stage.run_once(through=DAY))

    assert report == RetryReport(taken=1, recovered=1)
    assert provider.calls == 1 and reduce.runs == 1 and stores.backlog.count() == 0
    assert stores.backlog.through() is None
    assert stage.close(through=DAY) == RetryReport(taken=1, recovered=1)
    assert stores.backlog.through() == DAY and provider.calls == 1 and reduce.runs == 1
    assert stores.backlog.put(_turn_item(_turn("晚到的一轮", 30))) is Admission.LATE
    assert stores.backlog.refused() == {"full": 0, "late": 1}


def test_items_of_today_wait_for_todays_generation(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [])
    today = _turn_item(_turn("零点之后的一轮", 0), day=DAY + timedelta(days=1))
    stores.backlog.put(today)

    report = asyncio.run(_stage(stores, session).run_once(through=DAY))

    assert report.taken == 0 and provider.calls == 0
    assert [item.item_id for item in stores.backlog.snapshot().items] == [today.item_id]


def test_the_first_unavailable_turn_stops_the_step(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, _provider = lane(stores, [])

    async def quota(_turn, _reminders=()):  # type: ignore[no-untyped-def]
        raise ModelQuotaError("quota exhausted")

    session.describer.describe = quota  # type: ignore[method-assign]
    chains = _Chains(good=frozenset({"链"}))
    stores.backlog.put(_chain_item("链"))
    stores.backlog.put(_turn_item(_turn("统计一下行数", 0)))
    stores.backlog.put(_turn_item(_turn("再查一下", 10)))

    report = asyncio.run(_stage(stores, session, chains).run_once(through=DAY))

    assert report.unreachable and report == RetryReport(taken=3, unavailable=1)
    assert chains.attempted == [] and stores.backlog.count() == 3
    assert stores.backlog.through() is None


def test_a_step_killed_midway_leaves_no_item_to_be_tried_twice(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description(), description()])
    first, second = _turn("第一轮", 0), _turn("第二轮", 10)
    stores.backlog.put(_turn_item(first))
    stores.backlog.put(_turn_item(second))
    handler = TurnHandler(session)
    calls = {"n": 0}
    real = handler.attempt

    async def killed_on_the_second(item: RetryItem) -> Attempt:
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("process killed")
        return await real(item)

    handler.attempt = killed_on_the_second  # type: ignore[method-assign]
    stage = RetryStage([RetryBranch("session", stores.backlog, {RetryKind.TURN: handler}, _Reduce())])
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(stage.run_once(through=DAY))
    left = {item.item_id for item in stores.backlog.snapshot().items}
    assert left == {_turn_item(first).item_id, _turn_item(second).item_id} and provider.calls == 1

    withdrawn: list[str] = []
    handler.abandon = lambda item: withdrawn.append(item.item_id)  # type: ignore[method-assign]
    report = stage.close(through=DAY)
    assert report == RetryReport(taken=2, unavailable=2) and set(withdrawn) == left and provider.calls == 1
    assert stores.backlog.count() == 0 and stores.backlog.through() == DAY

    stores.backlog.put(_turn_item(_turn("又一轮", 20), day=DAY + timedelta(days=2)))
    stores.backlog.advance(DAY + timedelta(days=2))
    assert stage.clean_leftovers() == 1 and stores.backlog.count() == 0


def test_a_restored_chain_counts_as_recovered_only_if_the_reduction_consumed_it(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    chains = _Chains(good=frozenset({"洗手"}))
    stores.backlog.put(_chain_item("洗手"))
    stores.backlog.put(_chain_item("坏名字"))
    reduce = _Reduce()

    report = asyncio.run(_stage(stores, None, chains, reduce).run_once(through=DAY))

    assert report == RetryReport(taken=2, recovered=1, deterministic=1) and reduce.runs == 1


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("ModelStructuredOutputError", RetryReport(taken=3, recovered=2, invalid=1)),
        ("ModelResponseError", RetryReport(taken=3, unavailable=1)),
        ("ModelConfigurationError", RetryReport(taken=3, unavailable=1)),
    ],
)
def test_other_model_errors_on_a_turn_are_counted_or_stop_the_step(
    tmp_path: Path, error: str, expected: RetryReport
) -> None:
    import habitus.model_client as model_client

    stores = Stores(tmp_path)
    session, provider = lane(stores, [description(), description()])
    real = session.describer.describe
    calls = {"n": 0}

    async def first_fails(turn, reminders=()):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise getattr(model_client, error)("scripted")
        return await real(turn, reminders)

    session.describer.describe = first_fails  # type: ignore[method-assign]
    for index, text in enumerate(("第一轮", "第二轮", "第三轮")):
        stores.backlog.put(_turn_item(_turn(text, index * 10)))

    report = asyncio.run(_stage(stores, session).run_once(through=DAY))

    assert report == expected
    assert stores.backlog.count() == (3 if report.unreachable else 0)


def test_a_branch_whose_backlog_is_empty_is_not_reduced(tmp_path: Path) -> None:
    from habitus.behavior.retry import RetryBacklogStore

    stores = Stores(tmp_path / "session")
    session, _provider = lane(stores, [description()])
    stores.backlog.put(_turn_item(_turn("统计一下行数", 0)))
    session_reduce, physical_reduce = _Reduce(), _Reduce()
    physical_backlog = RetryBacklogStore(tmp_path / "physical", max_items=100)
    stage = RetryStage(
        [
            RetryBranch("session", stores.backlog, {RetryKind.TURN: TurnHandler(session)}, session_reduce),
            RetryBranch("physical", physical_backlog, {RetryKind.CHAIN: _Chains()}, physical_reduce),
        ]
    )

    report = asyncio.run(stage.run_once(through=DAY))

    assert report == RetryReport(taken=1, recovered=1)
    assert (session_reduce.runs, physical_reduce.runs) == (1, 0)


def test_after_the_first_unavailable_turn_the_rest_never_reach_the_model(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, _provider = lane(stores, [])
    calls = {"n": 0}

    async def quota(_turn, _reminders=()):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        raise ModelQuotaError("quota exhausted")

    session.describer.describe = quota  # type: ignore[method-assign]
    for index in range(3):
        stores.backlog.put(_turn_item(_turn(f"第{index}轮", 10 * index)))

    report = asyncio.run(_stage(stores, session).run_once(through=DAY))
    assert report.unreachable and calls["n"] == 1


def test_a_deterministic_failure_on_retry_is_counted_as_deterministic(tmp_path: Path) -> None:
    from habitus.foundation.lifecycle import DeterministicFailure

    stores = Stores(tmp_path)
    session, _provider = lane(stores, [])

    async def broken(_turn, _reminders=()):  # type: ignore[no-untyped-def]
        raise DeterministicFailure("input exceeds the limit")

    session.describer.describe = broken  # type: ignore[method-assign]
    stores.backlog.put(_turn_item(_turn("超长的一轮", 0)))

    report = asyncio.run(_stage(stores, session).run_once(through=DAY))

    assert report == RetryReport(taken=1, deterministic=1)


def test_cleaning_the_last_generations_leftovers_withdraws_what_they_half_wrote_first(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, _provider = lane(stores, [])
    handler = TurnHandler(session)
    withdrawn: list[str] = []
    handler.abandon = lambda item: withdrawn.append(item.item_id)  # type: ignore[method-assign]
    item = _turn_item(_turn("剩下的一轮", 0))
    stores.backlog.put(item)
    stores.backlog.advance(DAY)
    stage = RetryStage([RetryBranch("session", stores.backlog, {RetryKind.TURN: handler}, _Reduce())])

    assert stage.clean_leftovers() == 1
    assert withdrawn == [item.item_id]


def test_errors_we_cannot_process_or_refused_by_content_safety_are_not_tried_again(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    chains = _Chains(good=frozenset({"归类调不通"}))
    stores.backlog.put(_chain_item("物化失败", cause=RetryCause.DETERMINISTIC))
    stores.backlog.put(_chain_item("归类调不通"))
    refused = _turn("被内容安全拦下", 0)
    stores.backlog.put(
        RetryItem(
            retry_id(RetryKind.TURN, refused.key), RetryKind.TURN, RetryCause.REFUSED, DAY, AT, encode_turn(refused)
        )
    )

    stage = _stage(stores, session, chains)
    report = asyncio.run(stage.run_once(through=DAY))

    assert report == RetryReport(taken=1, recovered=1)
    assert chains.attempted == ["归类调不通"] and provider.calls == 0 and stores.backlog.count() == 2
    assert stage.close(through=DAY) == RetryReport(taken=3, recovered=1, deterministic=1, refused=1)
    assert chains.attempted == ["归类调不通"] and provider.calls == 0 and stores.backlog.count() == 0


def test_a_bug_on_one_item_is_held_to_that_item_and_the_written_ones_are_reduced_in_this_step(tmp_path: Path) -> None:
    stores = Stores(tmp_path)

    class _Buggy(_Chains):
        async def attempt(self, item: RetryItem) -> Attempt:
            if item.payload["records"][0]["name"] == "坏的":
                raise KeyError("records")
            return await super().attempt(item)

    chains = _Buggy(good=frozenset({"先放回", "后放回"}))
    for name in ("先放回", "坏的", "后放回"):
        stores.backlog.put(_chain_item(name))
    reduce = _Reduce()

    report = asyncio.run(_stage(stores, None, chains, reduce).run_once(through=DAY))

    assert report == RetryReport(taken=3, recovered=2, deterministic=1)
    assert set(chains.attempted) == {"先放回", "后放回"} and reduce.runs == 1 and stores.backlog.count() == 0


def test_a_lock_held_by_another_process_is_not_ready_and_the_next_look_tries_that_item_again(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description(), description()])
    real = session.describer.describe
    calls = {"n": 0}

    async def first_busy(turn, reminders=()):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("lock busy")
        return await real(turn, reminders)

    session.describer.describe = first_busy  # type: ignore[method-assign]
    for index, text in enumerate(("第一轮", "第二轮")):
        stores.backlog.put(_turn_item(_turn(text, index * 10)))
    stage = _stage(stores, session)

    report = asyncio.run(stage.run_once(through=DAY))

    assert report == RetryReport(taken=2, recovered=1, waiting=("session",))
    assert not report.ready and not report.unreachable
    assert provider.calls == 1 and stores.backlog.count() == 1

    again = asyncio.run(stage.run_once(through=DAY))
    assert again == RetryReport(taken=1, recovered=1) and again.ready
    assert provider.calls == 2 and stores.backlog.count() == 0
    assert stage.close(through=DAY) == RetryReport(taken=2, recovered=2)


def test_a_busy_reduction_keeps_the_written_items_and_resumes_without_asking_the_model_again(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    turn = _turn("统计一下行数", 0)
    stores.backlog.put(_turn_item(turn))
    reduce = _Reduce(Reduction.BUSY)
    stage = _stage(stores, session, reduce=reduce)

    first = asyncio.run(stage.run_once(through=DAY))

    assert first == RetryReport(taken=1, waiting=("session",)) and not first.ready
    assert stores.backlog.count() == 1 and provider.calls == 1 and reduce.runs == 1
    assert session.retried(turn)

    second = asyncio.run(stage.run_once(through=DAY))

    assert second == RetryReport(recovered=1) and second.ready
    assert provider.calls == 1 and reduce.runs == 2 and stores.backlog.count() == 0


def test_a_reduction_that_finds_the_model_unusable_stops_the_step_and_keeps_this_steps_counts(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    chains = _Chains()
    for name in ("放回一", "放回二"):
        stores.backlog.put(_chain_item(name))

    report = asyncio.run(_stage(stores, None, chains, _Reduce(Reduction.UNREACHABLE)).run_once(through=DAY))

    assert report == RetryReport(taken=2, unavailable=2, reduction_unreachable=True) and report.unreachable
    assert stores.backlog.count() == 2


def test_a_reduction_bug_stops_the_step_and_the_written_items_are_reduced_first_next_time(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    turn = _turn("统计一下行数", 0)
    stores.backlog.put(_turn_item(turn))
    calls = {"n": 0}

    async def broken_once() -> Reduction:
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyError("verdicts")
        return Reduction.DONE

    stage = RetryStage([RetryBranch("session", stores.backlog, {RetryKind.TURN: TurnHandler(session)}, broken_once)])
    with pytest.raises(KeyError):
        asyncio.run(stage.run_once(through=DAY))
    assert stores.backlog.count() == 1 and session.retried(turn)

    report = asyncio.run(stage.run_once(through=DAY + timedelta(days=1)))
    assert report == RetryReport(recovered=1) and provider.calls == 1 and stores.backlog.count() == 0


def test_a_write_bug_on_retry_is_counted_as_ours_not_as_a_bad_model_answer(tmp_path: Path) -> None:
    from habitus.behavior.fusion.errors import BehaviorFusionError

    for error in (ValueError("bad write"), BehaviorFusionError("bad payload")):
        stores = Stores(tmp_path / type(error).__name__)
        session, _provider = lane(stores, [description()])

        def broken(*_args, _error=error, **_kwargs):  # type: ignore[no-untyped-def]
            raise _error

        session.recorder.record = broken  # type: ignore[method-assign]
        stores.backlog.put(_turn_item(_turn("统计一下行数", 0)))

        report = asyncio.run(_stage(stores, session).run_once(through=DAY))

        assert report == RetryReport(taken=1, deterministic=1), type(error).__name__


def test_closing_a_day_never_tries_and_withdraws_what_was_half_written(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    chains = _Chains()
    stores.backlog.put(_chain_item("没轮到的链"))
    stores.backlog.put(_chain_item("格式不合的链", cause=RetryCause.INVALID))
    tomorrow = _chain_item("明天的链", day=DAY + timedelta(days=1))
    stores.backlog.put(tomorrow)
    reduce = _Reduce()

    report = _stage(stores, session, chains, reduce).close(through=DAY)

    assert report == RetryReport(taken=2, unavailable=1, invalid=1) and not report.waiting
    assert chains.attempted == [] and provider.calls == 0 and reduce.runs == 0
    assert set(chains.abandoned) == {"没轮到的链", "格式不合的链"}
    assert [item.item_id for item in stores.backlog.snapshot().items] == [tomorrow.item_id]
    assert stores.backlog.put(_chain_item("晚到的链")) is Admission.LATE


def test_an_item_whose_day_closes_while_it_is_being_tried_is_withdrawn(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    reduce = _Reduce()
    stage_holder: list[RetryStage] = []

    class _ClosedMeanwhile(_Chains):
        async def attempt(self, item: RetryItem) -> Attempt:
            stage_holder[0].close(through=DAY)
            return await super().attempt(item)

    chains = _ClosedMeanwhile(good=frozenset({"链"}))
    stores.backlog.put(_chain_item("链"))
    stage_holder.append(_stage(stores, None, chains, reduce))

    report = asyncio.run(stage_holder[0].run_once(through=DAY))

    assert report == RetryReport(taken=1) and reduce.runs == 0 and stores.backlog.count() == 0
    assert chains.abandoned == ["链", "链"]


def test_closing_waits_while_a_written_item_of_that_day_is_still_to_be_reduced(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    turn = _turn("统计一下行数", 0)
    stores.backlog.put(_turn_item(turn))
    reduce = _Reduce(Reduction.BUSY)
    stage = _stage(stores, session, reduce=reduce)
    assert not asyncio.run(stage.run_once(through=DAY)).ready and session.retried(turn)

    held = stage.close(through=DAY)

    assert held == RetryReport(waiting=("session",)) and not held.ready
    assert stores.backlog.through() is None and stores.backlog.count() == 1 and session.retried(turn)
    assert asyncio.run(stage.run_once(through=DAY)) == RetryReport(recovered=1)
    assert stage.close(through=DAY) == RetryReport(taken=1, recovered=1) and stores.backlog.through() == DAY


def test_an_item_stuck_on_an_unavailable_model_is_kept_and_tried_again_next_pass(tmp_path: Path) -> None:
    from habitus.model_client import ModelTransportError

    stores = Stores(tmp_path)
    session, provider = lane(stores, [description(), description()])
    real = session.describer.describe
    slow = _turn("一直超时的一轮", 0)
    down = [True]

    async def describe(turn: Any, reminders: Any = ()) -> Any:
        if turn.key == slow.key and down[0]:
            raise ModelTransportError("read timed out")
        return await real(turn, reminders)

    session.describer.describe = describe  # type: ignore[method-assign]
    stuck = _turn_item(slow)
    stores.backlog.put(stuck)
    stores.backlog.put(_turn_item(_turn("好的一轮", 10)))
    stage = _stage(stores, session)

    first = asyncio.run(stage.run_once(through=DAY))
    assert first.unreachable and first.unavailable == 1
    assert stuck.item_id in [item.item_id for item in stores.backlog.snapshot().items]
    down[0] = False
    second = asyncio.run(stage.run_once(through=DAY))
    assert not second.unreachable and first.recovered + second.recovered == 2


def test_tried_counts_survive_restarts_without_duplication_and_clear_on_close(tmp_path: Path) -> None:
    next_day = DAY + timedelta(days=1)
    stores = Stores(tmp_path / "session")
    session, _provider = lane(stores, [description(), description(), description()])
    real_describe = session.describer.describe
    bad_turn = _turn("格式不合的一轮", 10)

    async def describe(turn: Any, reminders: Any = ()) -> Any:
        if turn.key == bad_turn.key:
            raise ModelStructuredOutputError("schema mismatch")
        return await real_describe(turn, reminders)

    session.describer.describe = describe  # type: ignore[method-assign]
    stores.backlog.put(_turn_item(_turn("重启前补回", 0)))
    stores.backlog.put(_turn_item(bad_turn))
    stores.backlog.put(_turn_item(_turn("次日提前补回", 20), day=next_day))
    unreadable_id = "a" * 32
    (stores.backlog.directory / f"{unreadable_id}.json").write_text("{broken", encoding="utf-8")

    physical_backlog = RetryBacklogStore(tmp_path / "physical", max_items=10)
    physical_backlog.put(_chain_item("确定性失败链"))

    def make_stage() -> RetryStage:
        return RetryStage(
            [
                RetryBranch(
                    "session",
                    stores.backlog,
                    {RetryKind.TURN: TurnHandler(session), RetryKind.CHAIN: _Chains()},
                    _Reduce(),
                ),
                RetryBranch("physical", physical_backlog, {RetryKind.CHAIN: _Chains()}, _Reduce()),
            ]
        )

    stage1 = make_stage()
    first = asyncio.run(stage1.run_once(through=DAY))
    assert first == RetryReport(taken=4, recovered=1, invalid=1, deterministic=2)
    second = asyncio.run(stage1.run_once(through=next_day))
    assert second == RetryReport(taken=1, recovered=1)
    session_tried = stores.backlog.directory / "_tried.json"
    physical_tried = physical_backlog.directory / "_tried.json"
    assert session_tried.is_file() and physical_tried.is_file()

    _stage2 = make_stage()
    stage3 = make_stage()
    stores.backlog.put(_turn_item(_turn("重启后再补回", 30)))
    assert asyncio.run(stage3.run_once(through=DAY)) == RetryReport(taken=1, recovered=1)

    stage4 = make_stage()
    closed = stage4.close(through=DAY)
    assert closed == RetryReport(taken=5, recovered=2, invalid=1, deterministic=2)
    assert not physical_tried.exists()
    assert json.loads(session_tried.read_text(encoding="utf-8")) == {
        "days": {next_day.isoformat(): {"deterministic": 0, "invalid": 0, "recovered": 1, "taken": 1}}
    }

    stage5 = make_stage()
    assert stage5.close(through=DAY) == RetryReport()
    assert stage5.close(through=next_day) == RetryReport(taken=1, recovered=1)
    assert not session_tried.exists()
    assert make_stage().close(through=next_day) == RetryReport()


def test_corrupt_tried_state_file_degrades_safely_without_crashing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stores1 = Stores(tmp_path / "broken")
    stores1.backlog.directory.mkdir(parents=True, exist_ok=True)
    (stores1.backlog.directory / "_tried.json").write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="habitus.behavior.retry"):
        stage1 = _stage(stores1, None)
    assert stage1.close(through=DAY) == RetryReport()
    assert any("unreadable retry tried state" in rec.getMessage() for rec in caplog.records)

    caplog.clear()
    stores2 = Stores(tmp_path / "malformed")
    stores2.backlog.directory.mkdir(parents=True, exist_ok=True)
    (stores2.backlog.directory / "_tried.json").write_text('{"days": []}', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="habitus.behavior.retry"):
        stage2 = _stage(stores2, None)
    assert stage2.close(through=DAY) == RetryReport()
    assert any("malformed retry tried state" in rec.getMessage() for rec in caplog.records)

    caplog.clear()
    stores3 = Stores(tmp_path / "partial")
    stores3.backlog.directory.mkdir(parents=True, exist_ok=True)
    (stores3.backlog.directory / "_tried.json").write_text(
        json.dumps(
            {
                "days": {
                    DAY.isoformat(): {"taken": 2, "recovered": 2, "invalid": 0, "deterministic": 0},
                    "bad-date": {"taken": 1, "recovered": 1, "invalid": 0, "deterministic": 0},
                    (DAY + timedelta(days=1)).isoformat(): {
                        "taken": True,
                        "recovered": 0,
                        "invalid": 0,
                        "deterministic": 0,
                    },
                    (DAY + timedelta(days=2)).isoformat(): {
                        "taken": -1,
                        "recovered": 0,
                        "invalid": 0,
                        "deterministic": 0,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="habitus.behavior.retry"):
        stage3 = _stage(stores3, None)
    assert stage3.close(through=DAY + timedelta(days=2)) == RetryReport(taken=2, recovered=2)
    assert len([rec for rec in caplog.records if "malformed retry tried entry" in rec.getMessage()]) == 3


def test_in_memory_backlog_double_without_disk_path_still_works() -> None:
    class _MemoryBacklog:
        def __init__(self) -> None:
            self._items: dict[str, RetryItem] = {}
            self._claimed: set[str] = set()
            self._through: date | None = None

        def put(self, item: RetryItem) -> None:
            self._items[item.item_id] = item

        def through(self) -> date | None:
            return self._through

        def advance(self, through: date) -> None:
            if self._through is None or through > self._through:
                self._through = through

        def snapshot(self, *, through: date | None = None) -> RetryBatch:
            items = tuple(item for item in self._items.values() if through is None or item.day <= through)
            return RetryBatch(items, ())

        def claim(self, identity: str) -> bool:
            if identity in self._claimed:
                return False
            self._claimed.add(identity)
            return True

        def release(self, identity: str) -> None:
            self._claimed.discard(identity)

        def discard(self, ids: Any) -> int:
            removed = 0
            for identity in ids:
                if self._items.pop(identity, None) is not None:
                    removed += 1
            return removed

    backlog = _MemoryBacklog()
    backlog.put(_chain_item("内存链"))
    stage = RetryStage(
        [RetryBranch("memory", backlog, {RetryKind.CHAIN: _Chains(good=frozenset({"内存链"}))}, _Reduce())]  # type: ignore[arg-type]
    )

    assert asyncio.run(stage.run_once(through=DAY)) == RetryReport(taken=1, recovered=1)
    assert stage.close(through=DAY) == RetryReport(taken=1, recovered=1)


def test_tried_save_failure_degrades_to_memory_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    stores = Stores(tmp_path)
    chains = _Chains(good=frozenset({"链"}))
    stores.backlog.put(_chain_item("链"))
    stage = _stage(stores, None, chains)

    def broken_replace(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(retry_stage_module, "atomic_replace_bytes", broken_replace)
    with caplog.at_level(logging.WARNING, logger="habitus.behavior.retry"):
        assert asyncio.run(stage.run_once(through=DAY)) == RetryReport(taken=1, recovered=1)
    assert stores.backlog.count() == 0
    assert stage.close(through=DAY) == RetryReport(taken=1, recovered=1)
    assert any("was not saved" in rec.getMessage() for rec in caplog.records)
