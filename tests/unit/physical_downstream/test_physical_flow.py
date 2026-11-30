"""第二步丙二：物理一支走通（场景 C8–C17；共享说明 3.3）。

物理一支自己的换代、语义树、机会表、日子预期、递送、结算；未封口的判断由模型队列的 ``unsealed`` 认欠账；上游送来的"没在看"
落「未观测」。提醒出口只有一个（``runtime.claim_reminders``），两支的预期都从它说。预期、递送、回话、结算按目录读写这一支的
账本（``<foresight_root>/physical/``）。改动前物理一支没有下游，这几条在"物理一支做了"那一处失败。
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from habitus.model_client.errors import ModelContentSafetyError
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
    """两天物理记录、两代之后，今天 10:00–10:10 一条还没封口的物理判断（10:15 送到）。返回今天。

    今天这一代已经做完：这条判断归预测拍自己选（``runtime.model_queue`` 模块文档 ``unsealed`` 一行与第 19 行）。"""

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
    """今天这一代还没做、触发条件里除完成标记之外都满足的那一刻（今天 01:00 归约刚把昨天定了稿、预测 worker 还没跑这一槽），
    一条今天 00:40–00:50 还没封口的物理判断（01:00 送到）。返回今天。

    阶段 C 改的造法：原来的 ``_unsealed_today`` 在今天这一代**之后**送判断，而模型队列的 ``unsealed`` 一类按设计只在今天这一代
    还没做时认欠账（``runtime/model_queue.py:10,19``、``runtime/model_queue_work.py:76-79``：``not self._generated(night)``），
    之后归预测拍自己选；这里换成换代之前的那一刻。"""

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


def _bridge_rows(world: World, today: date) -> list[str | None]:
    """物理一支那座未封口的桥此刻缓存的选词（只读缓存，不问模型）：每条还没封口的判断选到的词，选不出是 None。"""

    pipeline = world.runtime.components.pipeline("physical")
    assert pipeline is not None
    bridge = pipeline.queue.daily.bridge
    assert bridge is not None
    return [token or None for token in bridge._picked.values()]


def test_c15_an_unsealed_physical_judgement_is_owed_to_the_queue_picked_once_and_read_from_the_cache(
    tmp_path: Path,
) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        today = _unsealed_before_generation(world)
        before = len(world.router.physical_calls())
        report = world.drain(at(today, 1))
        assert [item.category for item in report["physical"].done] == ["unsealed"], report
        assert len(world.router.physical_calls()) == before + 1
        assert _bridge_rows(world, today) == [MEDICINE]  # 此刻场景里这一行带着词
        world.slot(at(today, 1), reduce=False)  # 换代 + 那一拍（读缓存，不再问）
        assert today.isoformat() in world.marks("physical")
        world.slots_between(at(today, 1, 15), at(today, 1, 30))
        world.drain(at(today, 1, 35))
        assert len(world.router.physical_calls()) == before + 1
    finally:
        world.close()


def test_c15b_after_todays_generation_the_tick_picks_an_unsealed_physical_judgement_once(tmp_path: Path) -> None:
    """今天这一代做完之后的那一条：队列不再认它，预测拍选一次、之后读缓存。"""

    world = World(tmp_path, start=at(D13, 0))
    try:
        today = _unsealed_today(world)
        before = len(world.router.physical_calls())
        report = world.drain(at(today, 10, 20))
        assert report["physical"].owed["unsealed"] == 0, report
        assert len(world.router.physical_calls()) == before
        world.slots_between(at(today, 10, 30), at(today, 10, 45))  # 视界未过，归约不封它
        assert len(world.router.physical_calls()) == before + 1
        assert _bridge_rows(world, today) == [MEDICINE]
        world.drain(at(today, 10, 50))
        assert len(world.router.physical_calls()) == before + 1
    finally:
        world.close()


def test_c16_an_unsealed_physical_judgement_refused_by_content_safety_is_not_asked_again(tmp_path: Path) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        today = _unsealed_today(world)
        before = len(world.router.physical_calls())
        world.router.physical.append(ModelContentSafetyError("blocked"))
        world.drain(at(today, 10, 20))
        world.slots_between(at(today, 10, 30), at(today, 10, 45))
        world.drain(at(today, 10, 50))
        world.drain(at(today, 11, 5))
        assert len(world.router.physical_calls()) == before + 1
        assert _bridge_rows(world, today) == [None]  # 按错误处理：这一行不带词
    finally:
        world.close()


def test_c16b_refused_in_the_queue_before_todays_generation_is_not_asked_again(tmp_path: Path) -> None:
    world = World(tmp_path, start=at(D13, 0))
    try:
        today = _unsealed_before_generation(world)
        before = len(world.router.physical_calls())
        world.router.physical.append(ModelContentSafetyError("blocked"))
        report = world.drain(at(today, 1))
        assert report["physical"].owed["unsealed"] == 0, report  # 不算欠
        world.drain(at(today, 1, 5))
        world.slot(at(today, 1), reduce=False)
        world.slots_between(at(today, 1, 15), at(today, 1, 30))
        assert len(world.router.physical_calls()) == before + 1
        assert _bridge_rows(world, today) == [None]
        assert today.isoformat() in world.marks("physical")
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
        world.night(day + timedelta(days=1))
        world.physical_days(day + timedelta(days=1), [MORNING])
        assert any(day.isoformat() in str(gap.get("started_at")) for gap in world.gaps("physical"))
    finally:
        world.close()
