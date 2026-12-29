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

STEP_DAY = DAY1 + timedelta(days=3)
NOW = at(STEP_DAY + timedelta(days=1), 3, 0)
SLEEP, BREAKFAST, MEAL = (kind_id(name) for name in ("就寝", "早餐", "吃饭"))
CLASSES = {SLEEP: ("就寝", "上床睡觉"), BREAKFAST: ("早餐", "早上的第一顿饭"), MEAL: ("吃饭", "坐下吃一顿饭")}


@dataclass
class FakeCatalog:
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
    return SceneStep(
        behavior_tree=site.behavior_tree,
        catalog=catalog or FakeCatalog(),
        concepts=ConceptStore(tmp_path / "scene"),
        calendar=LocalCalendar(),
        rulers=RULERS,
    )


def run_step(run: SceneStep, day, now) -> SceneStepReport:  # type: ignore[no-untyped-def]

    series = read_series(run.behavior_tree, cutoff=now.date())
    assert day < series.cutoff
    return asyncio.run(run.generate(series=series, words=run.syncing.catalog.current(), now=now))


def publish_step_day(site: Site, day=STEP_DAY) -> tuple[str, str]:
    bed = publish(site.behavior_tree, day, "就寝", 2, 10, summary="上床睡觉", kind="就寝", lasts_minutes=30)
    meal = publish(site.behavior_tree, day, "吃了碗面", 7, 30, summary="坐下吃了碗面", kind="早餐")
    return bed, meal


def test_the_first_generation_makes_a_base_concept_per_class_and_records_the_synced_version(tmp_path) -> None:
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
    again = run_step(run, STEP_DAY + timedelta(days=1), NOW + timedelta(days=1))
    assert not any("已同步" in signal for signal in again.signals)
    catalog.active[MEAL] = ("正餐", "坐下吃一顿饭")
    renamed = run_step(run, STEP_DAY + timedelta(days=2), NOW + timedelta(days=2))
    assert run.concepts.read_all()[MEAL].label == "正餐" and any("「正餐」" in signal for signal in renamed.signals)


def test_the_heavy_steps_run_off_the_event_loop(tmp_path, monkeypatch) -> None:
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
            time.sleep(1.0)
            return real(*args, **kwargs)

        return slow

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
        )
        await asyncio.sleep(0.05)
        task.cancel()
        return max(later - earlier for earlier, later in zip(beats, beats[1:], strict=False))

    longest = asyncio.run(main())
    assert on_loop == [] and longest < 0.5


def test_the_coverage_is_computed_once_a_generation(tmp_path, monkeypatch) -> None:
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

    monkeypatch.setattr(run_module, "coverage_by_lane", by_lane)
    monkeypatch.setattr(sync_module, "coverage_by_lane", by_lane)
    report = asyncio.run(
        run.generate(
            series=read_series(run.behavior_tree, cutoff=NOW.date()), words=run.syncing.catalog.current(), now=NOW
        )
    )
    assert calls == ["lanes"] and report.materials is not None and report.materials.recurrences
