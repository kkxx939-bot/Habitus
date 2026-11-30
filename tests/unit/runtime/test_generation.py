"""换代（实时化方案第 3 节，阶段 1）：取代夜线的五段 Job。迁自 ``test_nightly.py`` / ``test_nightly_line.py`` 里仍须成立的不变式
（先后、只读一次序列、本地日、同一棵树），加上换代自己的：触发要连续定稿到
昨天与预测拍水位过了余量、必须成 / 尽力而为、各个退路的计数、完成标记的三值。

实时化阶段 2（A1）起换代里没有模型调用：探模型、词表的每晚新增与定期拆改、语义树里调模型的那几段归模型队列
（``test_model_queue.py``），重试收尾只丢弃不试。这里原来守着"换代里调模型"的那几条按新行为改了（各条的文档串里写了改了
什么）。预测重做片 2b 起语义树一步只同步词表、算复现；片 3 在它之后加了算权重表、关系卡片两步，片 4a 在两步之间加了昨天的过线，换代十步。"""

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
    CROSSINGS,
    DEGRADED,
    DONE,
    FALLBACK_CALENDAR,
    FALLBACK_SCENE,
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
from habitus.runtime.generation_watermark import TickWatermark
from habitus.scene.concepts.catalog import ClassCatalog
from tests.unit.runtime.test_scene_night import NOW, nightly, publish_tonight
from tests.unit.scene.fixtures import Site

SHANGHAI = ZoneInfo("Asia/Shanghai")
TODAY = NOW.astimezone(SHANGHAI).date()


def sealed_through(last):  # type: ignore[no-untyped-def]
    """归约说"到 ``last`` 为止都封口了"（往前连续 30 天）。"""

    return lambda: tuple(last - timedelta(days=offset) for offset in range(30))


class StubVocabulary:
    """ "数在用的词"那一步的替身：在用的词就是语义树那份假词表口给的（这里不数，数法在 ``test_kinds_vocabulary``）。"""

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
    scene = nightly(tmp_path, site)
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
    """拿已经建好的那棵树与语义树装一个换代。"""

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
    """重试收尾的替身：按顺序交出 ``reports``（最后一份之后重复它）；``order`` 记每次调到的 ``through``。A1 起换代调的是
    不试的 ``close``（同步、不调模型），不再是 ``run_once``。"""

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
    """真实语义树，其余各步换成只记先后的替身（挂在构造之后，绕开类型检查）。"""

    site, run = assembled(tmp_path, **options)
    publish_tonight(site)
    scene_run = run.scene.generate

    async def scene_then(**kwargs):  # type: ignore[no-untyped-def]
        order.append("语义树")
        return await scene_run(**kwargs)

    run.scene.generate = scene_then  # type: ignore[method-assign]
    run.retry = StubRetry(*(() if retried is None else (retried,)), order=order)  # type: ignore[assignment]
    return run


#: 探模型、词表两步不在换代里了；续做迁移那一步也没有了（裁定 101）。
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
        CROSSINGS,
        RELATION_CARDS,
        HABITS,
        MARK,
    ]
    assert result.complete and run.marks.finished(TODAY) is True
    mark = run.marks.read(TODAY)
    assert mark is not None and mark.series_cutoff == TODAY and mark.vocabulary_version == 1


def test_one_read_feeds_the_semantic_layer_and_is_done_off_the_event_loop(tmp_path, monkeypatch) -> None:
    site, run = assembled(tmp_path)
    publish_tonight(site)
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
    """缺陷 4 / E6：只有定稿日从最早一天起连续到昨天才换代；较早一天还没定稿、较晚一天已定稿是不连续，报出卡住的那一天。"""

    closed: list[date] = []
    _site, run = assembled(tmp_path, closed_days=lambda: tuple(closed))
    yesterday = TODAY - timedelta(days=1)
    assert run.ready().day is None  # 一天都还没定稿
    closed.extend([yesterday - timedelta(days=3), yesterday - timedelta(days=1)])
    ready = run.ready()
    assert ready.day is None and ready.stuck == yesterday - timedelta(days=2)  # 中间那天没定稿
    closed.append(yesterday)
    assert run.ready().stuck == yesterday - timedelta(days=2)  # 昨天定稿了也不越过它
    closed.append(yesterday - timedelta(days=2))
    assert run.ready().day == TODAY
    generate(run)
    assert run.ready().day is None  # 完成标记在：同一代不再做


def test_a_generation_waits_until_the_tick_watermark_passes_the_margin(tmp_path) -> None:
    """用户 11-10「按槽留余量」：预测拍水位过了 max(今天零点, 最后一段跨过零点的「未观测」结尾) + 余量才换代；今天白天合盖
    写的空白（不跨零点）不让等待重来（用户 2026-11-16）。"""

    mark = [TickWatermark()]
    _site, run = assembled(tmp_path, watermark=lambda: mark[0], margin=timedelta(minutes=45))
    midnight = datetime.combine(TODAY, datetime.min.time(), tzinfo=SHANGHAI)
    assert run.ready().day is None  # 还没有水位
    mark[0] = TickWatermark(ticked_at=midnight + timedelta(minutes=30))
    assert run.ready().day is None
    mark[0] = TickWatermark(ticked_at=midnight + timedelta(minutes=45))
    assert run.ready().day == TODAY
    woke = midnight + timedelta(hours=1, minutes=30)
    mark[0] = TickWatermark(ticked_at=midnight + timedelta(hours=2), unwatched_until=woke, overnight_until=woke)
    assert run.ready().day is None  # 跨夜的空白刚写下：再等余量
    mark[0] = TickWatermark(
        ticked_at=midnight + timedelta(hours=2, minutes=15), unwatched_until=woke, overnight_until=woke
    )
    assert run.ready().day == TODAY
    daytime = midnight + timedelta(hours=2, minutes=10)
    mark[0] = TickWatermark(
        ticked_at=midnight + timedelta(hours=2, minutes=15), unwatched_until=daytime, overnight_until=woke
    )
    assert run.ready().day == TODAY  # 白天合盖的空白不跨零点：不再等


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
    assert outcomes(result)[CALENDAR] == DEGRADED and result.fallbacks[FALLBACK_CALENDAR] == 1
    assert result.complete and order == ALL


def test_a_generation_records_what_the_model_queue_owes_and_completes(tmp_path) -> None:
    """A1（实时化方案第 4 节"换代里没有模型调用"）：语义树一步不接模型，这一代照样写成；换代那一刻模型队列各类还欠着几项
    记进结果。"""

    order: list[str] = []
    site = Site(tmp_path, now=NOW)
    scene = nightly(tmp_path, site)
    publish_tonight(site)
    run = assembled_with(tmp_path, site, scene, queue_owed=lambda: {"sync": 1})
    run.retry = StubRetry(order=order)  # type: ignore[assignment]
    result = generate(run)
    assert result.complete and run.marks.finished(TODAY) is True
    assert order == ["重试"]
    assert outcomes(result)[SCENE] == DONE
    assert result.queue_owed == {"sync": 1}


def test_a_scene_step_failing_falls_back_and_the_generation_goes_on(tmp_path) -> None:
    """E3 / E4：语义树那一步里抛了（同步词表）——走退路（按盘上的概念集算复现），后面的步照做、这一代照样写成。"""

    order: list[str] = []
    run = wired(tmp_path, order)

    async def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise ModelUnreachable("model: ModelAuthenticationError: denied")

    run.scene.syncing.run = broken  # type: ignore[method-assign]
    result = generate(run)
    assert outcomes(result)[SCENE] == DEGRADED and "b1" in str(result.step(SCENE).reason)  # type: ignore[union-attr]
    assert result.fallbacks[FALLBACK_SCENE] == 1
    assert result.complete and outcomes(result)[MARK] == DONE


def test_completion_marks_answer_finished_in_three_values_and_refuse_a_corrupt_mark(tmp_path) -> None:
    marks = GenerationMarks(tmp_path / "generation", artifact_root=tmp_path)
    day = date(2026, 8, 18)
    assert marks.finished(day) is None  # 一个标记都没有：认不出
    marks.write(GenerationMark(day=day, finished_at=NOW))
    assert marks.finished(day) is True
    assert marks.finished(day - timedelta(days=1)) is None  # 早于第一个标记
    assert marks.finished(day + timedelta(days=1)) is False  # 晚于第一个标记而没有标记
    (tmp_path / "generation" / "reports").mkdir()  # 子目录不是标记
    assert marks.days() == (day,)
    marks.path(day + timedelta(days=2)).write_text('{"schema": "x"}', encoding="utf-8")
    with pytest.raises(GenerationMarkError):  # 问到的那一天的标记坏了：明确报错，不当"做过"（F6）
        marks.finished(day + timedelta(days=2))
    assert marks.prune(day + timedelta(days=400), 366) == 2


# ── 第一轮修复（04-修复清单 F1、F2、F4）──────────────────────────────────


def test_a_closed_today_without_yesterday_does_not_trigger(tmp_path) -> None:
    """F4（codex R3）：定稿日里只有今天、没有昨天时不换代——昨天必须已定稿，并且从最早定稿日连续到昨天。"""

    _site, run = assembled(tmp_path, closed_days=lambda: (TODAY,))
    assert run.ready().day is None
    _site, run = assembled(tmp_path / "b", closed_days=lambda: (TODAY - timedelta(days=2), TODAY))
    assert run.ready().day is None


def test_a_corrupt_mark_is_reported_not_taken_for_done(tmp_path) -> None:
    """F6、F7：完成标记坏了（截断、重复键）——``exists`` / ``finished`` 读出校验、明确报错，不吞成"做过"；换代不把它当已做。"""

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
    assert run.ready().day == TODAY  # 坏的标记不当"今天做过"


def test_the_mark_is_version_three_without_stamped_days_and_an_old_one_is_refused_naming_its_file(tmp_path) -> None:
    """完成标记去掉了 ``stamped_days``、升到 ``generation_mark_v3``（预测重做片 2b；片 2a 去掉了 ``relation_nights``）。盘上旧版本的
    标记不迁移：读的时候明确报错、点名是哪个文件，``exists`` / ``finished`` 也不把它当成做过或没做过。"""

    import json

    marks = GenerationMarks(tmp_path / "generation", artifact_root=tmp_path)
    marks.write(GenerationMark(day=TODAY - timedelta(days=1), finished_at=NOW))
    written = json.loads(marks.path(TODAY - timedelta(days=1)).read_text(encoding="utf-8"))
    assert written["schema"] == "generation_mark_v3" and "stamped_days" not in written
    old = {**written, "schema": "generation_mark_v2", "day": TODAY.isoformat(), "stamped_days": 3}
    marks.path(TODAY).write_text(json.dumps(old), encoding="utf-8")
    for read in (marks.read, marks.exists, marks.finished):
        with pytest.raises(GenerationMarkError, match=re.escape(str(marks.path(TODAY)))):
            read(TODAY)
