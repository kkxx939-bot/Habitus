"""换代的语义树一步：同步词表 → 材料（复现），在真链子上跑一遍。

词表口用一个假的 ``ClassCatalog``：在用的词与修订号由测试直接给（真实的在用状态读法在 ``test_scene_vocabulary`` 里测）。
行为树上的编号用 ``kind_id(类名)``，与概念夹具里行为概念的身份同一套。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import timedelta

from habitus.conditions import LocalCalendar
from habitus.runtime.scene_step import SceneStep, SceneStepReport
from habitus.scene.concepts.catalog import CatalogWord, CatalogWords
from habitus.scene.concepts.store import ConceptStore
from habitus.temporal import Rulers
from tests.series_helpers import read_series
from tests.unit.kind_ids import kind_id
from tests.unit.scene.fixtures import DAY1, Site, at, publish

STEP_DAY = DAY1 + timedelta(days=3)  # 2026-08-18，周二
NOW = at(STEP_DAY + timedelta(days=1), 3, 0)
SLEEP, BREAKFAST, MEAL = (kind_id(name) for name in ("就寝", "早餐", "吃饭"))
#: 在用的词（编号 → 名字、定义）。
CLASSES = {SLEEP: ("就寝", "上床睡觉"), BREAKFAST: ("早餐", "早上的第一顿饭"), MEAL: ("吃饭", "坐下吃一顿饭")}


@dataclass
class FakeCatalog:
    """按 ``ClassCatalog`` 协议的假词表口：``active`` 是在用的词（编号 → 名字、定义），``revision`` 是在用状态的修订号。"""

    active: dict[str, tuple[str, str]] = field(default_factory=lambda: dict(CLASSES))
    revision: int = 1

    def current(self) -> CatalogWords:
        return CatalogWords(
            self.revision,
            tuple(
                CatalogWord(word_id, name, definition, "session") for word_id, (name, definition) in self.active.items()
            ),
        )


RULERS = Rulers(
    slot_minutes=15,
    merge_window_seconds=2700,
    pool_half_width=3,
    shrink_slot_to_pool=5.0,
    shrink_pool_to_all_day=5.0,
    recent=35,
)


def scene_step(tmp_path, site: Site, *, catalog: FakeCatalog | None = None) -> SceneStep:
    """一支语义树（这一步不调模型）。"""

    return SceneStep(
        behavior_tree=site.behavior_tree,
        catalog=catalog or FakeCatalog(),
        concepts=ConceptStore(tmp_path / "scene"),
        calendar=LocalCalendar(),
        rulers=RULERS,
    )


def run_step(run: SceneStep, day, now) -> SceneStepReport:  # type: ignore[no-untyped-def]
    """跑一次语义树一步：序列按"换代那天"截（``now`` 的日子）。"""

    series = read_series(run.behavior_tree, cutoff=now.date())
    assert day < series.cutoff
    return asyncio.run(run.generate(series=series, words=run.syncing.catalog.current(), now=now))


def publish_step_day(site: Site, day=STEP_DAY) -> tuple[str, str]:
    """就寝 02:10 + 07:30 一碗面（早餐这个类）。"""

    bed = publish(site.behavior_tree, day, "就寝", 2, 10, summary="上床睡觉", kind="就寝", lasts_minutes=30)
    meal = publish(site.behavior_tree, day, "吃了碗面", 7, 30, summary="坐下吃了碗面", kind="早餐")
    return bed, meal


def test_the_first_generation_makes_a_base_concept_per_class_and_records_the_synced_version(tmp_path) -> None:
    """同步词表：每个在用的词一个行为概念（身份 = 词编号，显示名 = 词名）；同步到的版本（在用状态的修订号）记下。"""

    site = Site(tmp_path, now=NOW)
    publish_step_day(site)
    catalog = FakeCatalog()
    run = scene_step(tmp_path, site, catalog=catalog)
    assert run.concepts.synced_version() == 0
    report = run_step(run, STEP_DAY, NOW)
    concepts = run.concepts.read_all()
    assert {concepts[class_id].label for class_id in CLASSES} == {"就寝", "早餐", "吃饭"}
    assert concepts.base_for(SLEEP) == SLEEP and not concepts[SLEEP].retired
    assert run.concepts.synced_version() == catalog.current().version == 1
    assert sum("已同步" in signal for signal in report.signals) == 3
    # 第二夜没有变更：行为概念一个都不重写
    again = run_step(run, STEP_DAY + timedelta(days=1), NOW + timedelta(days=1))
    assert not any("已同步" in signal for signal in again.signals)
    # 类改了名：行为概念跟着改显示名，身份（编号）不变
    catalog.active[MEAL] = ("正餐", "坐下吃一顿饭")
    renamed = run_step(run, STEP_DAY + timedelta(days=2), NOW + timedelta(days=2))
    assert run.concepts.read_all()[MEAL].label == "正餐" and any("「正餐」" in signal for signal in renamed.signals)


def test_the_heavy_steps_run_off_the_event_loop(tmp_path, monkeypatch) -> None:
    """夜批跑在本地服务的事件循环上：读整支概念、同步词表、复现都在线程里算，
    同一个循环上的心跳每一步都不停（每一步各拖 0.3 秒，心跳最长的间隔也远小于它）。"""

    import threading
    import time

    import habitus.runtime.scene_step as step_module
    import habitus.runtime.scene_step_sync as sync_module

    site = Site(tmp_path, now=NOW)
    publish_step_day(site)
    run = scene_step(tmp_path, site)
    on_loop: list[str] = []
    loop_thread: list[int] = []

    def slowed(name: str, real):  # type: ignore[no-untyped-def]
        def slow(*args, **kwargs):  # type: ignore[no-untyped-def]
            if threading.get_ident() == loop_thread[0]:
                on_loop.append(name)
            # 用 sleep 模拟一步重活（不占 GIL），一步 1 s：放在事件循环线程上跑（或循环同步等它），心跳至少断开 1 s。
            # 共享 CI 虚拟机偶尔整体停顿 0.26–0.38 s（windows-latest 3.12/3.13、ubuntu-latest 3.13 实测），阈值取 0.5 s，
            # 两边各留一倍余量；原先忙循环 0.3 s、阈值 0.2 s 时两者挨得太近
            time.sleep(1.0)
            return real(*args, **kwargs)

        return slow

    # 同步词表那一段（计划、覆盖）在 ``scene_step_sync``；复现在 ``scene_step``
    for module, name in (
        (sync_module, "plan_sync"),
        (step_module, "recurrences_of"),
        (sync_module, "coverage_by_lane"),
    ):
        monkeypatch.setattr(module, name, slowed(name, getattr(module, name)))
    monkeypatch.setattr(run.concepts, "read_all", slowed("read_all", run.concepts.read_all))

    async def main() -> float:
        loop_thread.append(threading.get_ident())
        beats: list[float] = []

        async def heart() -> None:
            while True:
                beats.append(time.perf_counter())
                await asyncio.sleep(0.02)

        task = asyncio.create_task(heart())
        await asyncio.sleep(0.05)
        await run.generate(
            series=read_series(run.behavior_tree, cutoff=NOW.date()), words=run.syncing.catalog.current(), now=NOW
        )  # 收口：离线 ``run`` 删了，守换代那一步
        await asyncio.sleep(0.05)
        task.cancel()
        return max(later - earlier for earlier, later in zip(beats, beats[1:], strict=False))

    longest = asyncio.run(main())
    assert on_loop == [] and longest < 0.5


def test_the_coverage_is_computed_once_a_generation(tmp_path, monkeypatch) -> None:
    """各 lane 的观测覆盖只取决于序列：换代一次算一次，复现用这一份。"""

    import habitus.runtime.scene_step_run as run_module
    import habitus.runtime.scene_step_sync as sync_module

    site = Site(tmp_path, now=NOW)
    publish_step_day(site)
    run = scene_step(tmp_path, site)
    calls: list[str] = []
    real_by_lane = sync_module.coverage_by_lane

    def by_lane(series, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append("lanes")
        return real_by_lane(series, *args, **kwargs)

    # 覆盖在同步词表那一段算（``scene_step_sync``）；``scene_step_run`` 里只剩同步没做成时的退路，两处都数
    monkeypatch.setattr(run_module, "coverage_by_lane", by_lane)
    monkeypatch.setattr(sync_module, "coverage_by_lane", by_lane)
    report = asyncio.run(
        run.generate(
            series=read_series(run.behavior_tree, cutoff=NOW.date()), words=run.syncing.catalog.current(), now=NOW
        )
    )
    assert calls == ["lanes"] and report.materials is not None and report.materials.recurrences
