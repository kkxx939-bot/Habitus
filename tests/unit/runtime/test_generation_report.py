"""换代报告（裁定 123）：``unwatched`` 收开头落在 [上一份完成标记的那一天, 昨天] 的「未观测」段，没有上一份标记只收昨天，
每一段恰好进一份报告；报告的 ``schema`` 是 ``generation_report_v2``。"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

from habitus.runtime.generation_report import GenerationReports
from habitus.runtime.generation_result import GenerationResult
from tests.unit.runtime.test_generation import assembled, generate, sealed_through
from tests.unit.scene.fixtures import at, publish_gap

CLOSED, OFF, OPENED, NEXT = date(2026, 8, 14), date(2026, 8, 15), date(2026, 8, 16), date(2026, 8, 17)


class Clock:
    def __init__(self) -> None:
        self.moment = at(CLOSED, 1, 0)

    def __call__(self) -> datetime:
        return self.moment


def _wired(tmp_path: Path):  # type: ignore[no-untyped-def]
    clock = Clock()
    site, run = assembled(
        tmp_path, clock=clock, closed_days=lambda: sealed_through(clock.moment.date() - timedelta(1))()
    )
    # 08-14 20:00 合盖，08-15 整天没开，08-16 09:00 打开：一条空白，读序列时切成三段
    publish_gap(site.behavior_tree, CLOSED, (20, 0), (9, 0), end_day=OPENED)
    return clock, run


def _run(clock: Clock, run, day: date):  # type: ignore[no-untyped-def]
    clock.moment = at(day, 1, 0)
    return generate(run, day)


def _starts(result: GenerationResult) -> list[datetime]:
    return [start for start, _end in result.unwatched]


def test_a_day_without_a_generation_hands_its_evening_to_the_next_report_and_no_part_is_reported_twice(
    tmp_path: Path,
) -> None:
    clock, run = _wired(tmp_path)
    first = _run(clock, run, CLOSED)
    assert first.complete and _starts(first) == []
    # 08-15 没开机：没有那一代
    opened = _run(clock, run, OPENED)
    assert opened.complete
    assert _starts(opened) == [at(CLOSED, 20, 0), at(OFF, 0, 0)]
    after = _run(clock, run, NEXT)
    assert _starts(after) == [at(OPENED, 0, 0)]
    everything = _starts(first) + _starts(opened) + _starts(after)
    assert len(everything) == len(set(everything)) == 3


def test_without_an_earlier_mark_only_yesterday_is_taken(tmp_path: Path) -> None:
    clock, run = _wired(tmp_path)
    assert _starts(_run(clock, run, OPENED)) == [at(OFF, 0, 0)]


def test_a_rerun_of_the_same_day_takes_the_same_parts(tmp_path: Path) -> None:
    clock, run = _wired(tmp_path)
    _run(clock, run, CLOSED)
    first = _run(clock, run, OPENED)
    again = _run(clock, run, OPENED)
    assert _starts(again) == _starts(first) == [at(CLOSED, 20, 0), at(OFF, 0, 0)]


def test_unreadable_marks_take_only_yesterday_like_the_readiness_check_does(tmp_path: Path) -> None:
    clock, run = _wired(tmp_path)
    _run(clock, run, CLOSED)
    marks = run.marks.root
    for path in marks.iterdir():
        path.unlink()
    marks.rmdir()
    marks.symlink_to(tmp_path)  # 标记目录换成符号链接：读不了（``GenerationMarkError``）
    clock.moment = at(OPENED, 1, 0)
    assert run.ready().day == OPENED  # 触发照样把它当没有标记
    assert _starts(generate(run, OPENED)) == [at(OFF, 0, 0)]


def test_the_report_schema_is_v2(tmp_path: Path) -> None:
    reports = GenerationReports(tmp_path / "reports", artifact_root=tmp_path, lane="session")
    day = date(2026, 8, 19)
    reports.write(GenerationResult(day, at(day, 1, 0)), now=at(day, 1, 0))
    assert (reports.read(day) or {})["schema"] == "generation_report_v2"
