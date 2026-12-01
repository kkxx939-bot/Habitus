"""第二步丙二：物理一支走通（场景 C8–C17；共享说明 3.3）。

物理一支自己的换代、语义树、机会表、日子预期、递送、结算；没带词的判断只在归约封口时选一次词（裁定 120：那一拍与模型队列
不再提前选）；上游送来的"没在看"落「未观测」。提醒出口只有一个（``runtime.claim_reminders``），两支的预期都从它说。预期、
递送、回话、结算按目录读写这一支的账本（``<foresight_root>/physical/``）。改动前物理一支没有下游，这几条在"物理一支做了"那一处失败。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

from tests.unit.physical_downstream.site import (
    MEDICINE,
    Named,
    World,
    at,
    day_delivery,
    delivery,
)

D13 = date(2026, 4, 13)
MORNING = [("吃药", 8, 0, 10)]


def _session(world: World) -> None:
    world.router.pick_default = Named("写周报")


def test_c8_a_physical_word_picked_on_two_days_is_in_use_next_generation_with_a_concept(tmp_path: Path) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        world.physical_days(D13, [MORNING, MORNING, []])
        assert MEDICINE in world.in_use("physical")
        assert (world.scene("physical") / "concepts" / f"{MEDICINE}.md").is_file()
    finally:
        world.close()


def _due(world: World, lane: str, identity: str, kind: str, day: date) -> None:
    """这一支一条今天 09:00–09:30 的日子预期，账到提醒档、在用。"""

    world.use(lane, kind)
    world.earn(lane, kind, at(day, 0))
    world.expect(lane, identity, kind, window=(at(day, 9), at(day, 9, 30)), deadline=at(day, 23, 59))


def _spoken_pill(world: World, day: date) -> None:
    world.use("physical", MEDICINE)
    item = world.expect("physical", "pill", MEDICINE, window=(at(day, 7, 30), at(day, 8)), deadline=at(day, 10))
    world.spoken("physical", item, at(day, 8))


def _unsealed_today(world: World) -> date:
    """两天物理记录、两代之后，今天 10:00–10:10 一条还没封口的物理判断（10:15 送到）。返回今天。"""

    world.physical_days(D13, [MORNING, MORNING])
    today = D13 + timedelta(days=2)
    assert today.isoformat() in world.marks("physical"), "the physical branch has no generation today"
    world.deliver(
        delivery("late", [("吃药", at(today, 10), at(today, 10, 10))],
                 [(at(today, 0), at(today, 10, 15), "observing")], sent_at=at(today, 10, 15)),
        now=at(today, 10, 15),
    )  # fmt: skip
    return today


def _unsealed_before_generation(world: World) -> date:
    """今天这一代还没做、触发条件里除完成标记之外都满足的那一刻（今天 01:00 归约刚把昨天定了稿、换代那一眼还没看），
    一条今天 00:40–00:50 还没封口的物理判断（01:00 送到）。返回今天。原来模型队列在这一刻替它提前选词（裁定 120 删了）。"""

    world.physical_days(D13, [MORNING])
    yesterday = D13 + timedelta(days=1)
    today = yesterday + timedelta(days=1)
    world.deliver(day_delivery(yesterday, MORNING), now=at(today, 0, 5))
    world.slots_between(at(today, 0), at(today, 0, 45))
    world.set_clock(at(today, 1))
    world.deliver(
        delivery("late", [("吃药", at(today, 0, 40), at(today, 0, 50))],
                 [(at(today, 0), at(today, 1), "observing")], sent_at=at(today, 1)),
    )  # fmt: skip
    world.reduce()
    pipeline = world.runtime.components.pipeline("physical")
    assert pipeline is not None
    assert pipeline.generation.generation.sealed_day() == today, pipeline.generation.generation.ready()
    assert today.isoformat() not in world.marks("physical")
    return today


def _until_sealed(world: World, start: datetime, end: datetime) -> None:
    """从 ``start`` 到 ``end`` 每 15 分钟：两支的归约循环各一轮（归约、换代那一眼）、模型队列一次（生产里两样都在跑）。"""

    moment = start
    while moment <= end:
        world.slot(moment)
        world.drain(moment)
        moment += timedelta(minutes=15)


def test_c15_after_todays_generation_an_unsealed_physical_judgement_is_asked_once_when_it_is_sealed(
    tmp_path: Path,
) -> None:
    """裁定 120：今天这一代之后送到的物理判断，那一拍不再提前问模型选词；只在归约封口时问一次，落树的词照旧。

    撤回即失败（片 5a 时）：那一拍放回提前选词，封口之前这几拍就问了一次、总共两次。那一拍裁定 121 删了。"""

    world = World(tmp_path, start=at(D13, 0))
    try:
        today = _unsealed_today(world)
        before = len(world.router.physical_calls())
        world.drain(at(today, 10, 20))
        world.slots_between(at(today, 10, 30), at(today, 10, 45))  # 视界未过，归约不封它
        world.drain(at(today, 10, 50))
        assert len(world.router.physical_calls()) == before  # 封口之前一次都不问
        _until_sealed(world, at(today, 11), at(today, 13))
        assert len(world.router.physical_calls()) == before + 1  # 封口时一次
        assert world.tokens("physical")[f"{at(today, 10).isoformat(timespec='microseconds')} 吃药"] == MEDICINE
    finally:
        world.close()


def test_c16_before_todays_generation_the_queue_does_not_ask_for_an_unsealed_physical_judgement(
    tmp_path: Path,
) -> None:
    """裁定 120：今天这一代之前送到的物理判断，模型队列不再替它提前选词（队列只剩出错重试、同步词表两类）；只在归约封口时
    问一次。

    撤回即失败：队列放回 ``unsealed`` 一类，01:00 那一趟就问了一次、总共两次。"""

    world = World(tmp_path, start=at(D13, 0))
    try:
        today = _unsealed_before_generation(world)
        before = len(world.router.physical_calls())
        report = world.drain(at(today, 1))
        assert report["physical"].done == () and set(report["physical"].owed) == {"retry", "sync"}, report
        world.slot(at(today, 1))  # 一整轮：归约（这一刻封不了它）+ 换代（裁定 121 起没有"只看换代不归约"的走法）
        assert today.isoformat() in world.marks("physical")
        assert len(world.router.physical_calls()) == before  # 封口之前一次都不问
        _until_sealed(world, at(today, 1, 15), at(today, 3))
        assert len(world.router.physical_calls()) == before + 1  # 封口时一次
        assert world.tokens("physical")[f"{at(today, 0, 40).isoformat(timespec='microseconds')} 吃药"] == MEDICINE
    finally:
        world.close()


def test_c17_an_upstream_not_watching_day_is_unobserved(
    tmp_path: Path,
) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        world.physical_days(D13, [MORNING])
        day = D13 + timedelta(days=1)
        world.use("physical", MEDICINE)
        world.deliver(day_delivery(day, [], state="not_worn"), now=at(day + timedelta(days=1), 0, 5))
        world.generation_hours(day + timedelta(days=1))
        world.physical_days(day + timedelta(days=1), [MORNING])
        assert any(day.isoformat() in str(gap.get("started_at")) for gap in world.gaps("physical"))
    finally:
        world.close()
