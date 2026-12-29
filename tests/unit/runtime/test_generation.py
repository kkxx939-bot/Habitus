from __future__ import annotations

import asyncio
import re
import threading
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from habitus.behavior.retry import RetryReport
from habitus.model_client import ModelUnreachable
from habitus.runtime.generation import Generation
from habitus.runtime.generation_marks import GenerationMark, GenerationMarkError, GenerationMarks
from habitus.runtime.generation_result import (
    ACTIVE,
    CALENDAR,
    DEGRADED,
    DONE,
    GATE,
    HABITS,
    MARK,
    NO_RECORDS,
    RELATION_CARDS,
    RETRY,
    SCENE,
    SERIES,
    WEIGHTS,
    GenerationResult,
)
from habitus.runtime.generation_vocabulary import Counted
from habitus.scene.concepts.catalog import ClassCatalog
from tests.unit.runtime.test_scene_step import NOW, publish_step_day, scene_step
from tests.unit.scene.fixtures import Site

SHANGHAI = ZoneInfo("Asia/Shanghai")
TODAY = NOW.astimezone(SHANGHAI).date()


def sealed_through(last):  # type: ignore[no-untyped-def]

    return lambda: tuple(last - timedelta(days=offset) for offset in range(30))


class StubVocabulary:
    def __init__(self, catalog: ClassCatalog) -> None:
        self.catalog = catalog
        self.counts = 0

    def revision(self) -> int:
        return self.catalog.current().version

    def count(self, series, today):  # type: ignore[no-untyped-def]
        self.counts += 1
        return Counted(self.catalog.current(), added=0, waiting=0, deleted=0, exited=0, candidates=0)


def assembled(tmp_path, *, clock=lambda: NOW, closed_days=None, vocabulary=None, **options):  # type: ignore[no-untyped-def]
    site = Site(tmp_path, now=NOW)
    scene = scene_step(tmp_path, site)
    return site, Generation(
        behavior_tree=site.behavior_tree,
        scene=scene,
        zone=SHANGHAI,
        closed_days=closed_days if closed_days is not None else sealed_through(TODAY - timedelta(days=1)),
        vocabulary=vocabulary if vocabulary is not None else StubVocabulary(scene.syncing.catalog),
        marks=GenerationMarks(tmp_path / "scene" / "generation", artifact_root=tmp_path),
        clock=clock,
        **options,
    )


def assembled_with(tmp_path, site, scene, **options) -> Generation:  # type: ignore[no-untyped-def]

    values = dict(
        closed_days=sealed_through(TODAY - timedelta(days=1)),
        vocabulary=StubVocabulary(scene.syncing.catalog),
        marks=GenerationMarks(tmp_path / "scene" / "generation", artifact_root=tmp_path),
        clock=lambda: NOW,
    )
    values.update(options)
    return Generation(behavior_tree=site.behavior_tree, scene=scene, zone=SHANGHAI, **values)  # type: ignore[arg-type]


def generate(run: Generation, day: date | None = None) -> GenerationResult:
    return asyncio.run(run.run(day if day is not None else run.today()))


class StubRetry:
    branches = ()

    def __init__(self, *reports, order=None, label="重试") -> None:  # type: ignore[no-untyped-def]
        self.reports = list(reports) or [RetryReport()]
        self.order = order if order is not None else []
        self.label = label
        self.cleaned = 0

    def clean_leftovers(self) -> int:
        self.cleaned += 1
        return 0

    def close(self, *, through):  # type: ignore[no-untyped-def]
        report = self.reports[0] if len(self.reports) == 1 else self.reports.pop(0)
        if isinstance(report, BaseException):
            raise report
        self.order.append(self.label.format(through=through))
        return report


def wired(tmp_path, order: list[str], *, retried=None, **options):  # type: ignore[no-untyped-def]

    site, run = assembled(tmp_path, **options)
    publish_step_day(site)
    scene_run = run.scene.generate

    async def scene_then(**kwargs):  # type: ignore[no-untyped-def]
        order.append("语义树")
        return await scene_run(**kwargs)

    run.scene.generate = scene_then  # type: ignore[method-assign]
    run.retry = StubRetry(*(() if retried is None else (retried,)), order=order)  # type: ignore[assignment]
    return run


ALL = ["重试", "语义树"]


def outcomes(result: GenerationResult) -> dict[str, str]:
    return {item.step: item.outcome for item in result.steps}


def test_a_generation_runs_its_steps_in_the_ruled_order_and_writes_its_mark(tmp_path) -> None:
    order: list[str] = []
    run = wired(tmp_path, order)
    result = generate(run)
    assert order == ALL
    assert [item.step for item in result.steps] == [
        CALENDAR,
        RETRY,
        SERIES,
        ACTIVE,
        SCENE,
        WEIGHTS,
        GATE,
        RELATION_CARDS,
        HABITS,
        MARK,
    ]
    assert result.complete and run.marks.finished(TODAY) is True
    mark = run.marks.read(TODAY)
    assert mark is not None and result.series_cutoff == TODAY and result.vocabulary_version == 1


def test_one_read_feeds_the_semantic_layer_and_is_done_off_the_event_loop(tmp_path, monkeypatch) -> None:
    site, run = assembled(tmp_path)
    publish_step_day(site)
    reads: list[object] = []
    threads: list[bool] = []
    original = run.series.read

    def counting(*, cutoff):  # type: ignore[no-untyped-def]
        reads.append(cutoff)
        threads.append(threading.current_thread() is threading.main_thread())
        return original(cutoff=cutoff)

    monkeypatch.setattr(run.series, "read", counting)
    result = generate(run)
    assert reads == [TODAY] and threads == [False]
    scene = result.step(SCENE)
    assert scene is not None and scene.outcome == DONE
    assert "mapped_days" not in scene.report


def test_nothing_to_build_on_an_empty_tree_still_writes_the_mark(tmp_path) -> None:
    _site, run = assembled(tmp_path)
    result = generate(run)
    assert result.nothing == NO_RECORDS and result.complete
    assert [item.step for item in result.steps if item.step == SCENE] == []


def test_today_is_the_subjects_local_day(tmp_path) -> None:
    _site, run = assembled(tmp_path, clock=lambda: datetime(2026, 8, 17, 16, 30, tzinfo=UTC))
    assert str(run.today()) == "2026-08-18"


def test_the_scene_run_must_read_the_same_tree(tmp_path) -> None:
    site, _run = assembled(tmp_path)
    _other_site, other = assembled(tmp_path / "other")
    with pytest.raises(ValueError, match="same behaviour tree"):
        Generation(
            behavior_tree=site.behavior_tree,
            scene=other.scene,
            zone=SHANGHAI,
            closed_days=tuple,
            vocabulary=other.vocabulary,
            marks=other.marks,
        )


def test_a_generation_waits_for_contiguous_closed_days_through_yesterday(tmp_path) -> None:
    closed: list[date] = []
    _site, run = assembled(tmp_path, closed_days=lambda: tuple(closed))
    yesterday = TODAY - timedelta(days=1)
    assert run.ready().day is None
    closed.extend([yesterday - timedelta(days=3), yesterday - timedelta(days=1)])
    ready = run.ready()
    assert ready.day is None and ready.stuck == yesterday - timedelta(days=2)
    closed.append(yesterday)
    assert run.ready().stuck == yesterday - timedelta(days=2)
    closed.append(yesterday - timedelta(days=2))
    assert run.ready().day == TODAY
    generate(run)
    assert run.ready().day is None


def test_a_generation_waits_while_a_gap_starting_before_today_is_unreduced(tmp_path) -> None:
    held = [1]
    asked: list[date] = []

    def unreduced(cutoff: date) -> int:
        asked.append(cutoff)
        return held[0]

    _site, run = assembled(tmp_path, unreduced_gaps=unreduced)
    ready = run.ready()
    assert ready.day is None and "空判断没归约" in ready.reason
    assert asked == [TODAY]
    assert run.sealed_day() == TODAY
    held[0] = 0
    assert run.ready().day == TODAY
    asked.clear()
    _site, early = assembled(tmp_path / "b", unreduced_gaps=unreduced, closed_days=lambda: ())
    assert early.ready().day is None and asked == []


def test_the_calendar_is_refreshed_first_and_a_failing_refresh_is_a_fallback(tmp_path) -> None:
    order: list[str] = []
    run = wired(tmp_path, order)
    run.refresh_calendar = lambda: order.append("日历")
    generate(run)
    assert order[:2] == ["日历", "重试"]

    def broken() -> None:
        raise TypeError("unhashable type: 'list'")

    order.clear()
    run = wired(tmp_path / "b", order)
    run.refresh_calendar = broken
    result = generate(run)
    assert outcomes(result)[CALENDAR] == DEGRADED
    assert result.complete and order == ALL


def test_a_generation_records_what_the_model_queue_owes_and_completes(tmp_path) -> None:
    order: list[str] = []
    site = Site(tmp_path, now=NOW)
    scene = scene_step(tmp_path, site)
    publish_step_day(site)
    run = assembled_with(tmp_path, site, scene, queue_owed=lambda: {"sync": 1})
    run.retry = StubRetry(order=order)  # type: ignore[assignment]
    result = generate(run)
    assert result.complete and run.marks.finished(TODAY) is True
    assert order == ["重试"]
    assert outcomes(result)[SCENE] == DONE
    assert result.queue_owed == {"sync": 1}


def test_a_scene_step_failing_falls_back_and_the_generation_goes_on(tmp_path) -> None:
    order: list[str] = []
    run = wired(tmp_path, order)

    async def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise ModelUnreachable("model: ModelAuthenticationError: denied")

    run.scene.syncing.run = broken  # type: ignore[method-assign]
    result = generate(run)
    assert outcomes(result)[SCENE] == DEGRADED and "b1" in str(result.step(SCENE).reason)  # type: ignore[union-attr]
    assert result.complete and outcomes(result)[MARK] == DONE


def test_completion_marks_answer_finished_in_three_values_and_refuse_a_corrupt_mark(tmp_path) -> None:
    marks = GenerationMarks(tmp_path / "generation", artifact_root=tmp_path)
    day = date(2026, 8, 18)
    assert marks.finished(day) is None
    marks.write(GenerationMark(day=day, finished_at=NOW))
    assert marks.finished(day) is True
    assert marks.finished(day - timedelta(days=1)) is None
    assert marks.finished(day + timedelta(days=1)) is False
    (tmp_path / "generation" / "reports").mkdir()
    assert marks.days() == (day,)
    marks.path(day + timedelta(days=2)).write_text('{"schema": "x"}', encoding="utf-8")
    with pytest.raises(GenerationMarkError):
        marks.finished(day + timedelta(days=2))
    assert marks.prune(day + timedelta(days=400), 366) == 2


def test_a_closed_today_without_yesterday_does_not_trigger(tmp_path) -> None:
    _site, run = assembled(tmp_path, closed_days=lambda: (TODAY,))
    assert run.ready().day is None
    _site, run = assembled(tmp_path / "b", closed_days=lambda: (TODAY - timedelta(days=2), TODAY))
    assert run.ready().day is None


def test_a_corrupt_mark_is_reported_not_taken_for_done(tmp_path) -> None:
    marks = GenerationMarks(tmp_path / "generation", artifact_root=tmp_path)
    day = TODAY
    marks.write(GenerationMark(day=day - timedelta(days=1), finished_at=NOW))
    marks.path(day).write_text('{"schema": "generation_mark_v1"', encoding="utf-8")
    with pytest.raises(GenerationMarkError):
        marks.exists(day)
    with pytest.raises(GenerationMarkError):
        marks.finished(day)
    good = marks.path(day - timedelta(days=1)).read_text(encoding="utf-8")
    marks.path(day).write_text(good.replace("{\n", '{\n  "day": "x",\n', 1), encoding="utf-8")
    with pytest.raises(GenerationMarkError, match="repeats"):
        marks.read(day)
    _site, run = assembled(tmp_path / "run")
    run.marks.path(TODAY).parent.mkdir(parents=True, exist_ok=True)
    run.marks.path(TODAY).write_text("{", encoding="utf-8")
    assert run.ready().day == TODAY


def test_the_mark_is_version_four_without_stamped_days_and_an_old_one_is_refused_naming_its_file(tmp_path) -> None:
    import json

    marks = GenerationMarks(tmp_path / "generation", artifact_root=tmp_path)
    marks.write(GenerationMark(day=TODAY - timedelta(days=1), finished_at=NOW))
    written = json.loads(marks.path(TODAY - timedelta(days=1)).read_text(encoding="utf-8"))
    assert written["schema"] == "generation_mark_v4" and "stamped_days" not in written
    old = {**written, "schema": "generation_mark_v2", "day": TODAY.isoformat(), "stamped_days": 3}
    marks.path(TODAY).write_text(json.dumps(old), encoding="utf-8")
    for read in (marks.read, marks.exists, marks.finished):
        with pytest.raises(GenerationMarkError, match=re.escape(str(marks.path(TODAY)))):
            read(TODAY)
