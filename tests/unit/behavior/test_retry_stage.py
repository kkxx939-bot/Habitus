"""重试堆的两段编排（裁定 67、68）——就近试（``run_once``）：补回、每项试完就删、探活只停会话轮；重试收尾（``close``）：
按天收、不试、丢弃并撤回、按类计数；重启时就清。

实时化阶段 2（A1）起出错重试就近：``run_once`` 由模型队列调、试还没封口的日子的项、不再推"重试到哪一天"；推日子、丢弃、
撤回、不白试的那几类的计数挪到换代调的 ``close``。原来守着"夜里一次做完"的那几条按新行为改了（各条里写了改了什么）。"""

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
    """一条链：默认是归类时模型调不通放一边的（夜里放回、再归约一次，裁定 94 第 3 条）。"""

    return RetryItem(
        retry_id(RetryKind.CHAIN, name),
        RetryKind.CHAIN,
        cause,
        day,
        AT,
        {"records": [{"name": name}]},
    )


class _Chains:
    """链处理器的替身：放回、按名字答成没成、记撤回了谁。"""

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
    """一支的归约替身：按 ``outcomes`` 依次答（用完了就是做成了）。"""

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
    # A1：就近试不推"重试到哪一天"（那一天还没封口，再来的项照收）；封口由换代的重试收尾做，报告并上就近试出的计数
    assert stores.backlog.through() is None
    assert stage.close(through=DAY) == RetryReport(taken=1, recovered=1)
    assert stores.backlog.through() == DAY and provider.calls == 1 and reduce.runs == 1
    # 当天重试、当天废弃：那一天跑过之后再来属于它的不收（裁定 68 第 3 条）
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
    """模型整个调不通不重试（裁定 94 第 4 条）：第一条会话轮就额度满——记一项 ``unavailable``（模型队列据它整体退避），剩下的
    不逐条等、链也不再放回；堆里的都留着（A1：模型用不了的那一次不算试过，日子也没推），恢复后再试。"""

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
    """被杀在第二项上：第一项写回了、还没归约（等归约之后才删），第二项没试——那一天封口时（A1：换代的重试收尾，不试）两项
    都丢弃、撤回（第一项写回的判断也撤回，不让它之后在白天落进已经结算的日子），计成到封口还没补回；重启时就清
    （裁定 68 第 3 条）。"""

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

    # 重启时就清：不等下一晚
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
        # 答得不合格（校验用尽）：这一项内容不合格，后面的照常补回
        ("ModelStructuredOutputError", RetryReport(taken=3, recovered=2, invalid=1)),
        # 服务端答坏了（failover_eligible）、模型配置用不了：模型整个调不通，记 unavailable、不再试别的（线据此停下）
        ("ModelResponseError", RetryReport(taken=3, unavailable=1)),
        ("ModelConfigurationError", RetryReport(taken=3, unavailable=1)),
    ],
)
def test_other_model_errors_on_a_turn_are_counted_or_stop_the_step(
    tmp_path: Path, error: str, expected: RetryReport
) -> None:
    """E2：第一项让模型抛 ``ModelClientError`` 的其他子类——格式不合按"内容不合格"计数、堆清空；模型用不了 / 没配好不重试，
    记 ``unavailable``、剩下的留在堆里（裁定 94 错误分类）。"""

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
    """E15：计数按支——会话一支补回了，物理一支的堆是空的：只跑会话一支的归约（两支互不影响，裁定 35、42）。"""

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


# ── 变异测试补的探针（段 4 E19）──────────────────────────────────────────────────────


def test_after_the_first_unavailable_turn_the_rest_never_reach_the_model(tmp_path: Path) -> None:
    """R39：第一条会话轮就"模型用不了"，这一晚停下、剩下的轮不再调模型（额度用完不白烧调用）。"""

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
    """R42：重试时描述器确定性失败，计成"确定性失败"，不计成"内容不合格"（健康面按类分开数，裁定 67 第 12 条）。"""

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
    """R43：重启时清上一晚剩下的项，先撤回它写到一半的东西再删（不留没归约的判断钉住封口）。"""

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
    """裁定 94 错误分类：内容安全拦下的、我们自己处理不了的（链无可读名 / 物化失败、写不成）不白试——处理器一次也不调；
    能重试的照常试。A1：就近试时它们留在堆里，那一天封口时（重试收尾）才删、按类计数（健康面列出）。"""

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
    """裁定 94 第 8 条：重试堆里一项的处理器抛了（代码 bug）——只拦这一项、记成我们自己处理不了的，后面的项照试，这一支已经
    放回的照常在这一晚归约（不留到白天落进已经结算的日子）。"""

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
    """裁定 94 第 9 条：一项的锁被另一进程拿着（``TimeoutError``）不是错误、更不是模型调不通，是还没准备好——这一项不删，
    这一支记成在等；后面的照试、写回的照常归约。下一次只再试那一项（A1：一趟的报告只数这一趟的，按天的计数在重试收尾里合）。"""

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
    """review-94b 中 1：重试段里这一支的归约碰到锁被另一进程拿着——是还没准备好，不是吞掉：写回的那一项不删、这一支记成在等
    （线不往下结算，写回的判断不会在白天落进已经结算的日子）；下一眼直接归约它、不再重新描述（不再问一次模型），归约成了才删。
    撤回这一处改动（归约锁被占时照删、照往下走）这里就红。"""

    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    turn = _turn("统计一下行数", 0)
    stores.backlog.put(_turn_item(turn))
    reduce = _Reduce(Reduction.BUSY)
    stage = _stage(stores, session, reduce=reduce)

    first = asyncio.run(stage.run_once(through=DAY))

    assert first == RetryReport(taken=1, waiting=("session",)) and not first.ready
    assert stores.backlog.count() == 1 and provider.calls == 1 and reduce.runs == 1
    assert session.retried(turn)  # 写回的判断还在等归约

    second = asyncio.run(stage.run_once(through=DAY))

    assert second == RetryReport(recovered=1) and second.ready  # 这一趟没有新取出的项，只归约上一趟写回的
    assert provider.calls == 1 and reduce.runs == 2 and stores.backlog.count() == 0


def test_a_reduction_that_finds_the_model_unusable_stops_the_step_and_keeps_this_steps_counts(tmp_path: Path) -> None:
    """review-94b 低 7：重试段里这一支的归约碰到模型整个用不了——报告照样带着这一趟的计数（取出几项、哪几项没补回），并标
    ``unreachable``（模型队列据它整体退避）；不是抛出去丢掉整份计数。A1：模型用不了的那一次不算试过，没补回的项留在堆里。"""

    stores = Stores(tmp_path)
    chains = _Chains()
    for name in ("放回一", "放回二"):
        stores.backlog.put(_chain_item(name))

    report = asyncio.run(_stage(stores, None, chains, _Reduce(Reduction.UNREACHABLE)).run_once(through=DAY))

    assert report == RetryReport(taken=2, unavailable=2, reduction_unreachable=True) and report.unreachable
    assert stores.backlog.count() == 2


def test_a_reduction_bug_stops_the_step_and_the_written_items_are_reduced_first_next_time(tmp_path: Path) -> None:
    """裁定 94 第 9 条：重试段里归约抛了是 bug——原样抛给线（停下这一晚、报出），不吞成一句没人读的原因；写回的那一项留在堆里，
    下一次先归约它（不当上一晚剩下的撤回，也不再问一次模型）。"""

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
    """review-94b 低 7：重试一轮时我们自己写入出错（``ValueError`` / ``BehaviorFusionError`` 这类校验不过）是 bug——按"我们自己
    处理不了"计数、只拦这一项，不再报成"格式不合"（那是模型答了但结构化校验用尽）。撤回 ``RETRY_INVALID`` 的改动这里就红。"""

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


# ── 实时化阶段 2（A1）：就近试与重试收尾 ─────────────────────────────────────────────


def test_closing_a_day_never_tries_and_withdraws_what_was_half_written(tmp_path: Path) -> None:
    """重试收尾不试、不跑归约：推日子，那一天及以前还在堆里的全部丢弃——能重试的撤回它写到一半的、记到封口还没补回
    （原来就是格式不合的记 ``invalid``）；之后属于这些天的项不再收。"""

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
    """试的时候那一天封口了（换代的重试收尾先到）：这一次写下的撤回，不交归约——写回的判断不落进已经做过重试收尾的那一天
    （裁定 68 第 3 条）。"""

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
    assert chains.abandoned == ["链", "链"]  # 重试收尾撤一次，试完发现封口了再撤一次


def test_closing_waits_while_a_written_item_of_that_day_is_still_to_be_reduced(tmp_path: Path) -> None:
    """修复轮 G6（裁定 68 第 3 条）：就近试写回了判断、这一支的归约还没做成（正做到一半、或它的锁被占）——这时做重试收尾并
    结算，写回的判断可能落进已经结算的日子。所以重试收尾什么都不动、报告记下在等的支（换代据此把这一代的结算留到下次）；
    归约做成之后再收尾。"""

    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    turn = _turn("统计一下行数", 0)
    stores.backlog.put(_turn_item(turn))
    reduce = _Reduce(Reduction.BUSY)
    stage = _stage(stores, session, reduce=reduce)
    assert not asyncio.run(stage.run_once(through=DAY)).ready and session.retried(turn)

    held = stage.close(through=DAY)

    assert held == RetryReport(waiting=("session",)) and not held.ready
    assert stores.backlog.through() is None and stores.backlog.count() == 1 and session.retried(turn)  # 什么都没动
    assert asyncio.run(stage.run_once(through=DAY)) == RetryReport(recovered=1)
    assert stage.close(through=DAY) == RetryReport(taken=1, recovered=1) and stores.backlog.through() == DAY


def test_an_item_stuck_on_an_unavailable_model_is_kept_and_tried_again_next_pass(tmp_path: Path) -> None:
    """就近试因"模型用不了"停下来时（不分起因）：这一次不算试过、项留着、报告 ``unreachable``；下一遍（模型好了）照试。
    模型队列不再按项在进程里退避（裁定 108：整体的等待并进了熔断）。"""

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


# ── BUG-25③：_tried 按日持久化、重启水化幂等与坏文件/纯内存容错 ──────────────────────────


def test_tried_counts_survive_restarts_without_duplication_and_clear_on_close(tmp_path: Path) -> None:
    """就近试出的计数落盘到各支堆目录 ``_tried.json``：多次重启水化幂等不重复累加，跨重启续试正常累加，
    ``close(through=...)`` 完整汇入并只清理已收尾日期（更晚日期保留至其收尾后删文件）。"""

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

    # 连续两次重启但不调用 close：幂等水化，不会重复累加
    _stage2 = make_stage()
    stage3 = make_stage()
    # 重启后再就近补回一条 DAY 的项，应累加到已水化的计数里
    stores.backlog.put(_turn_item(_turn("重启后再补回", 30)))
    assert asyncio.run(stage3.run_once(through=DAY)) == RetryReport(taken=1, recovered=1)

    # 再次重启后由新进程调用 close(through=DAY)：完整汇报重启前后全部计数，且不吞掉 next_day
    stage4 = make_stage()
    closed = stage4.close(through=DAY)
    assert closed == RetryReport(taken=5, recovered=2, invalid=1, deterministic=2)
    assert not physical_tried.exists()
    assert json.loads(session_tried.read_text(encoding="utf-8")) == {
        "days": {next_day.isoformat(): {"deterministic": 0, "invalid": 0, "recovered": 1, "taken": 1}}
    }

    # 收尾后再重启：已收尾的 DAY 不会重复汇报，next_day 仍在并在其收尾后清理文件
    stage5 = make_stage()
    assert stage5.close(through=DAY) == RetryReport()
    assert stage5.close(through=next_day) == RetryReport(taken=1, recovered=1)
    assert not session_tried.exists()
    assert make_stage().close(through=next_day) == RetryReport()


def test_corrupt_tried_state_file_degrades_safely_without_crashing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``_tried.json`` 损坏、结构错误或混有非法条目时记录 warning 并安全降级，绝不崩盘。"""

    # 1. 完全损坏的 JSON
    stores1 = Stores(tmp_path / "broken")
    stores1.backlog.directory.mkdir(parents=True, exist_ok=True)
    (stores1.backlog.directory / "_tried.json").write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="habitus.behavior.retry"):
        stage1 = _stage(stores1, None)
    assert stage1.close(through=DAY) == RetryReport()
    assert any("unreadable retry tried state" in rec.getMessage() for rec in caplog.records)

    # 2. 顶层结构不对
    caplog.clear()
    stores2 = Stores(tmp_path / "malformed")
    stores2.backlog.directory.mkdir(parents=True, exist_ok=True)
    (stores2.backlog.directory / "_tried.json").write_text('{"days": []}', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="habitus.behavior.retry"):
        stage2 = _stage(stores2, None)
    assert stage2.close(through=DAY) == RetryReport()
    assert any("malformed retry tried state" in rec.getMessage() for rec in caplog.records)

    # 3. 混有合法日与非法日（坏日期、布尔值、负数）：跳过坏条目，保留合法条目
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
    """无 ``root``/``directory`` 属性的纯内存重试堆替身优雅降级仅内存，100% 兼容。"""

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
    """``_tried.json`` 写盘失败时只写 warning，不中断就近重试与内存计数。"""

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
