"""事件序列（语义树新方案 ``13`` 第四节）：行为树的读法只写一处、截止日是类型的一部分、各个读者读同一份。

CI 钉的两条都在这里：
- 截止日之后追加任意数据，第 N 晚的序列与从它算出的复现（``temporal``，预测层「离上次够久」读它）都不变；
- 语义树映射与复现对同一条记录的读法一致（有类的进复现、待定的不进，是同一批 uri；预测树删了，裁定 59）。
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from habitus.behavior.kinds.ids import Lane, not_event_token, pending_token
from habitus.scene.recurrence import recurrences_of
from habitus.series import (
    EventSeries,
    GapKind,
    SeriesError,
    SkippedRecord,
    SkipReason,
)
from habitus.temporal import Rulers
from tests.series_helpers import read_series
from tests.unit.scene.concept_fixtures import every_kind
from tests.unit.scene.fixtures import DAY1, Site, at, publish, publish_gap

NOW = datetime(2026, 9, 1, 3, 0, tzinfo=UTC)
PENDING = pending_token(Lane.SESSION)
RULERS = Rulers(15, 2700, 3, 5.0, 5.0, 35)
NOT_EVENT = not_event_token(Lane.SESSION)


def day(offset: int) -> date:
    return DAY1 + timedelta(days=offset)


def a_week(site: Site) -> None:
    """一周的会话：每天写代码、晚上睡觉，夹着待定、非事件、撞车重复、被提醒过的一条与两种空白。"""

    for offset in range(7):
        publish(site.behavior_tree, day(offset), "改代码", 10, 0, kind="修改代码")
        publish(site.behavior_tree, day(offset), "上床", 23, 30, kind="就寝", lasts_minutes=20)
    publish(site.behavior_tree, day(1), "说不清的一件事", 15, 0, kind=PENDING)
    publish(site.behavior_tree, day(1), "看了眼手机", 15, 30, kind=NOT_EVENT)
    publish(site.behavior_tree, day(2), "改代码-2", 10, 0, kind="修改代码", original_name="改代码")
    publish_gap(site.behavior_tree, day(3), (12, 0), (13, 0), kind="没读懂")
    publish_gap(site.behavior_tree, day(4), (23, 55), (0, 5), kind="未观测", end_day=day(5))


def test_the_reading_rules_live_in_one_place(tmp_path) -> None:
    site = Site(tmp_path, now=NOW)
    a_week(site)
    meal = publish(site.behavior_tree, day(2), "吃早饭", 8, 0, kind="早餐", reminded=True, goal="吃饱")

    series = read_series(site.behavior_tree, cutoff=day(5))
    assert series.cutoff == day(5) and series.last_day == day(4)
    assert {record.day for record in series.records} == {day(offset) for offset in range(5)}
    pending = [record for record in series.records if not record.classified]
    assert [(record.name, record.kind_token) for record in pending] == [("说不清的一件事", PENDING)]
    assert {record.lane for record in series.records} == {"session"}
    # 非事件与撞车重复不进序列，只留可观测量
    skipped = [(item.day, item.reason) for item in series.skipped]
    assert skipped.count((day(1), SkipReason.NOT_EVENT)) == 1 and skipped.count((day(2), SkipReason.DUPLICATE)) == 1
    assert all(record.kind_token != NOT_EVENT for record in series.records)
    # 被提醒过的原样带着，概要也在
    (reminded,) = [record for record in series.records if record.uri == meal]
    assert reminded.reminded and reminded.summary
    # 两种空白；按本地日切开，只留截止日之前那几天的段（第 4 天 23:55 起的未观测本来到第 5 天 00:05）
    kinds = {(gap.started_at.date(), gap.kind) for gap in series.gaps}
    assert kinds == {(day(3), GapKind.UNREADABLE), (day(4), GapKind.UNOBSERVED)}
    cut = next(gap for gap in series.gaps if gap.kind is GapKind.UNOBSERVED)
    assert cut.ended_at == series.boundary_for(cut.started_at)
    assert not cut.watched and next(gap for gap in series.gaps if gap.watched)


def test_cutting_a_series_equals_reading_at_that_cutoff(tmp_path) -> None:
    """回放、回测只读一次行为树，再一天一天往前截：截出来的必须与直接按那个截止日读的逐值相等。"""

    site = Site(tmp_path, now=NOW)
    a_week(site)
    latest = read_series(site.behavior_tree, cutoff=day(7))
    for offset in range(8):
        assert latest.until(day(offset)) == read_series(site.behavior_tree, cutoff=day(offset))
    with pytest.raises(SeriesError, match="past its own cutoff"):
        latest.until(day(8))


def test_appending_data_from_the_cutoff_on_changes_nothing_on_cutoff_day_n(tmp_path) -> None:
    """第 N 晚只用 N 之前的数据：在 N 当天及以后追加任意记录与空白，第 N 晚的序列和从它算出的复现都不变。"""

    site = Site(tmp_path, now=NOW)
    a_week(site)
    cutoff_day = day(5)

    def read_on_day_n() -> tuple[EventSeries, dict]:  # type: ignore[type-arg]
        series = read_series(site.behavior_tree, cutoff=cutoff_day)
        return series, dict(recurrences_of(series, RULERS, every_kind(series)))

    before = read_on_day_n()
    publish(site.behavior_tree, cutoff_day, "又改代码", 0, 10, kind="修改代码")
    publish(site.behavior_tree, cutoff_day, "说不清", 9, 0, kind=PENDING)
    publish(site.behavior_tree, day(9), "吃早饭", 8, 0, kind="早餐")
    publish_gap(site.behavior_tree, cutoff_day, (1, 0), (6, 0), kind="没读懂")
    after = read_on_day_n()
    assert after[0] == before[0]
    assert after[1] == before[1]
    # 第 N+1 晚就看得到了
    assert read_series(site.behavior_tree, cutoff=day(6)) != before[0]


def test_the_series_and_the_recurrences_read_the_same_records(tmp_path) -> None:
    """同一条记录各个读者读法一致：序列里有类的记录，就是复现里数到的那几类；待定的不当成一类的发生（同一份序列给的）。
    以前就是两处各写一遍写反了（「待定」在一处是占位、在另一处被当成"没来"）。预测重做片 2b 起语义树不再封口生成命中记录，
    这里只比序列与复现。
    """

    site = Site(tmp_path, now=NOW)
    a_week(site)
    pending = publish(site.behavior_tree, day(2), "说不清的另一件事", 16, 0, kind=PENDING)
    publish(site.behavior_tree, day(2), "边吃边看", 12, 0, kind="早餐")
    publish(
        site.behavior_tree,
        day(2),
        "看文档",
        12,
        5,
        kind="修改代码",
    )
    series = read_series(site.behavior_tree, cutoff=day(7))
    recurrences = recurrences_of(series, RULERS, every_kind(series))

    by_uri = {record.uri: record for record in series.records}
    # 类 / 待定两边分得一样：复现里的类 = 序列里有类的记录的类，待定的不在复现里
    assert set(recurrences) == {record.kind_token for record in series.records if record.classified}
    assert PENDING not in recurrences and NOT_EVENT not in recurrences
    assert not by_uri[pending].classified and by_uri[pending].kind_token == PENDING


def test_a_reminded_record_is_carried_and_the_recurrence_counts_it_as_done_but_not_natural(tmp_path) -> None:
    """序列原样带着 ``reminded``；复现里那一天算做了（"离上次多久"按全部发生算），但不是自然发生（不进命中，裁定 54）。"""

    site = Site(tmp_path, now=NOW)
    publish(site.behavior_tree, day(0), "吃早饭", 8, 0, kind="早餐", reminded=True)
    series = read_series(site.behavior_tree, cutoff=day(1))
    assert series.records[0].reminded
    (breakfast,) = recurrences_of(series, RULERS, every_kind(series)).values()
    (only,) = breakfast.days
    assert (only.count, only.natural, only.natural_uri) == (1, 0, None)


def test_a_series_refuses_what_it_cannot_hold() -> None:
    with pytest.raises(SeriesError, match="cutoff must be a date"):
        EventSeries(cutoff=datetime(2026, 1, 1, tzinfo=UTC))  # type: ignore[arg-type]


def test_a_disproved_unreadable_gap_is_dropped_once_for_every_reader(tmp_path) -> None:
    """「没读懂」10:15–10:30 里读出了 10:20 那条行为的开始：这段空白被证伪、整段作废。序列这一处消解，每个读者读到同一份。
    「未观测」不被证伪（那段照样算没在看，目前没有哪一处单独报这种矛盾）。"""

    site = Site(tmp_path, now=datetime(2026, 8, 20, tzinfo=UTC))
    publish(site.behavior_tree, DAY1, "写代码", 10, 0, kind="修改代码")
    publish(site.behavior_tree, DAY1, "又写代码", 10, 20, kind="修改代码")
    publish_gap(site.behavior_tree, DAY1, (10, 15), (10, 30), kind="没读懂")
    publish_gap(site.behavior_tree, DAY1, (6, 0), (7, 0), kind="未观测")
    series = read_series(site.behavior_tree, cutoff=DAY1 + timedelta(days=1))
    assert [gap.kind for gap in series.gaps] == [GapKind.UNOBSERVED]


@pytest.mark.parametrize(
    ("record_on", "standing"),
    [((1, 0, 30), ((0, 23), (1, 0))), ((0, 23, 30), ((1, 0), (1, 2)))],
    ids=["disproved after midnight", "disproved before midnight"],
)
def test_a_cross_midnight_unreadable_gap_reads_the_same_on_every_night(tmp_path, record_on, standing) -> None:  # type: ignore[no-untyped-def]
    """「没读懂」第 0 天 23:00 → 第 1 天 02:00，一条行为落在里面：按本地日切开，每天那段只由那一天的行为判——被证伪的
    那一天那段作废，另一天那段留着。哪一晚读、读完再截到哪一晚，结果都一样（截止日不变量：``read(N) == read(N+k).until(N)``）。"""

    site = Site(tmp_path, now=NOW)
    publish(site.behavior_tree, day(0), "看书", 21, 0)
    publish_gap(site.behavior_tree, day(0), (23, 0), (2, 0), kind="没读懂", end_day=day(1))
    offset, hour, minute = record_on
    publish(site.behavior_tree, day(offset), "看手机", hour, minute)
    publish(site.behavior_tree, day(2), "看书", 21, 0)
    by_cutoff = {cutoff: read_series(site.behavior_tree, cutoff=day(cutoff)) for cutoff in (1, 2, 3, 4)}
    for cutoff, series in by_cutoff.items():
        for later in range(cutoff, 5):
            assert by_cutoff[later].until(day(cutoff)) == series
    (gap,) = by_cutoff[4].gaps
    (begin_day, begin_hour), (end_day, end_hour) = standing
    assert (gap.started_at, gap.ended_at) == (at(day(begin_day), begin_hour, 0), at(day(end_day), end_hour, 0))


def test_who_prompted_it_is_read_into_the_series_and_old_records_without_it_read_as_unknown(tmp_path) -> None:
    """行为树 ``prompted_by``（裁定 54）：写了就带进序列；没写的（已写好的旧记录）是 None。"""

    site = Site(tmp_path, now=datetime.combine(day(1), datetime.min.time(), UTC))
    publish(site.behavior_tree, day(0), "查快递", 16, 30, prompted_by="host_agent")
    publish(site.behavior_tree, day(0), "查快递", 18, 45)
    series = read_series(site.behavior_tree, cutoff=day(1))
    assert [record.prompted_by for record in series.records] == ["host_agent", None]


def test_a_record_backfilled_three_days_late_shows_up_in_the_next_generation(tmp_path) -> None:
    """26 号清单 6.7：序列按天缓存、每晚在内存里重新拼；补发进 3 天前的一条，归约把那一天记进脏日日志，下一晚重读那一天。
    没记脏的日子读缓存——同一棵树上改了却不记，下一晚看不见（缓存确实在起作用、靠的就是这份日志）。"""

    from habitus.behavior.tree.dirty_days import DirtyDayLog
    from habitus.series.reader import SeriesReader

    site = Site(tmp_path, now=NOW)
    a_week(site)
    log = DirtyDayLog(tmp_path / "reduction")
    log.record({day(0)})  # 第一次读之前记的：缓存本来就是空的，跳过
    reader = SeriesReader(site.behavior_tree, (log,))
    first = reader.read(cutoff=day(7))
    late = publish(site.behavior_tree, day(4), "补发的一条", 16, 0, kind="修改代码")
    log.record({day(4)})
    unlogged = publish(site.behavior_tree, day(3), "改了却没记", 17, 0, kind="修改代码")
    second = reader.read(cutoff=day(8))
    uris = {record.uri for record in second.records}
    assert late in uris and late not in {record.uri for record in first.records}
    assert unlogged not in uris  # 没记脏：读的是缓存
    assert log.after(0) == (log.last(), frozenset())  # 读过的截掉了
    assert (
        read_series(site.behavior_tree, cutoff=day(8)).records
        == SeriesReader(site.behavior_tree).read(cutoff=day(8)).records
    )
    assert unlogged in {record.uri for record in read_series(site.behavior_tree, cutoff=day(8)).records}


def test_a_reader_without_a_dirty_day_log_never_serves_a_stale_day(tmp_path) -> None:
    """没有脏日日志就不知道哪天变过：不缓存，每次照读（L10.3；原先永久缓存，改过的日子一直读成旧的）。"""

    from habitus.series.reader import SeriesReader

    site = Site(tmp_path, now=NOW)
    a_week(site)
    reader = SeriesReader(site.behavior_tree)
    reader.read(cutoff=day(7))
    changed = publish(site.behavior_tree, day(3), "改过的一天", 17, 0, kind="修改代码")

    assert changed in {record.uri for record in reader.read(cutoff=day(8)).records}


def test_an_unobserved_gap_is_not_voided_by_a_record_inside_it(tmp_path) -> None:
    """「未观测」10:00–11:00 里 10:10 有一条记录：没在看的那段不被证伪，空白照样留着（只有「没读懂」会被作废）。"""

    site = Site(tmp_path, now=NOW)
    publish(site.behavior_tree, DAY1, "看手机", 10, 10)
    publish_gap(site.behavior_tree, DAY1, (10, 0), (11, 0), kind="未观测")
    assert len(read_series(site.behavior_tree, cutoff=day(1)).gaps) == 1


def test_a_record_starting_exactly_where_an_unreadable_gap_ends_does_not_void_it(tmp_path) -> None:
    """空白是半开区间 [开始, 结束)：恰在「没读懂」结束那一刻开始的记录不在里面，空白留着。"""

    site = Site(tmp_path, now=NOW)
    publish(site.behavior_tree, DAY1, "看手机", 11, 0)
    publish_gap(site.behavior_tree, DAY1, (10, 0), (11, 0), kind="没读懂")
    assert len(read_series(site.behavior_tree, cutoff=day(1)).gaps) == 1


def test_a_last_seen_written_with_another_offset_is_read_in_the_start_offset(tmp_path) -> None:
    """开始 23:00 +08:00、最后所见写成 00:55 +09:00（= 23:55 +08:00，同一天）：读出来统一到开始的偏移，还是当天、不当跨午夜。"""

    from datetime import timezone

    from habitus.behavior.model import BehaviorKind
    from habitus.behavior.tree.writer import BehaviorDocumentWriter
    from tests.lock_store import ProcessLocalLockStore
    from tests.unit.behavior.tree_payloads import occurrence_payload
    from tests.unit.kind_ids import kind_id
    from tests.unit.scene.fixtures import at

    site = Site(tmp_path, now=NOW)
    started = at(DAY1, 23, 0)
    last = datetime(DAY1.year, DAY1.month, DAY1.day + 1, 0, 55, tzinfo=timezone(timedelta(hours=9)))
    writer = BehaviorDocumentWriter(
        site.behavior_tree, ProcessLocalLockStore(), clock=lambda: started + timedelta(hours=3)
    )
    writer.publish(
        BehaviorKind.OCCURRENCE,
        occurrence_payload(
            occurred_on=DAY1,
            name="追剧",
            kind_token=kind_id("追剧"),
            started_at=started,
            last_observed_at=last,
            onset_available_at=started + timedelta(seconds=2),
            basis=(),
            goal=None,
        ),
    )
    series = read_series(site.behavior_tree, cutoff=day(1))
    (record,) = series.records
    assert record.last_observed_at == last and record.last_observed_at.utcoffset() == started.utcoffset()
    assert record.day == DAY1 and record.last_observed_at.date() == DAY1


def test_active_days_count_skipped_records_too() -> None:
    """那天只有一条「非事件」也算有记录（开过会话）：``active_days`` 进序列的、没进的都算。"""

    first, second = date(2026, 5, 1), date(2026, 5, 2)
    found = EventSeries(cutoff=date(2026, 5, 4), skipped=(SkippedRecord("occ:x", second, SkipReason.NOT_EVENT),))
    assert found.active_days() == frozenset({second}) and first not in found.active_days()


def test_error_gap_voided_by_exact_recovery_for_continued_not_event_and_zero_length(tmp_path) -> None:
    """BUG-11：重试恢复成续话、非事件或零长轮时，同起止的旧 ERROR 空白必须精准作废。"""

    from habitus.behavior.kinds.ids import continued_token

    continued = continued_token(Lane.SESSION)
    site = Site(tmp_path, now=NOW)
    # 1) 重试恢复为续话 [10:00, 10:10]
    publish_gap(site.behavior_tree, DAY1, (10, 0), (10, 10), kind="错误")
    publish(site.behavior_tree, DAY1, "接着改", 10, 0, kind=continued, lasts_minutes=10)
    # 2) 重试恢复为非事件 [11:00, 11:05]
    publish_gap(site.behavior_tree, DAY1, (11, 0), (11, 5), kind="错误")
    publish(site.behavior_tree, DAY1, "后台通知", 11, 0, kind=NOT_EVENT, lasts_minutes=5)
    # 3) 零长轮 [12:00, 12:00] 恢复成正常词 & 零长轮 [13:00, 13:00] 恢复成续话
    publish_gap(site.behavior_tree, DAY1, (12, 0), (12, 0), kind="错误")
    publish(site.behavior_tree, DAY1, "快查", 12, 0, kind="调研", lasts_minutes=0)
    publish_gap(site.behavior_tree, DAY1, (13, 0), (13, 0), kind="错误")
    publish(site.behavior_tree, DAY1, "补一句", 13, 0, kind=continued, lasts_minutes=0)
    # 4) 零长「没读懂」空白 [14:00, 14:00] 被同刻行为证伪
    publish_gap(site.behavior_tree, DAY1, (14, 0), (14, 0), kind="没读懂")
    publish(site.behavior_tree, DAY1, "看一眼", 14, 0, kind="调研", lasts_minutes=0)

    series = read_series(site.behavior_tree, cutoff=day(1))
    assert series.gaps == ()
    assert len(series.records) == 2


def test_parallel_session_occurrence_never_erases_unrecovered_error_gap(tmp_path) -> None:
    """BUG-11：并行会话 B 的任意记录（即使起止落在会话 A 的 ERROR 区间内或同起点不同终点）绝不能抹除会话 A 未恢复的 ERROR 空白。"""

    site = Site(tmp_path, now=NOW)
    # 会话 A 未恢复的 ERROR 空白 [10:00, 10:15]
    publish_gap(site.behavior_tree, DAY1, (10, 0), (10, 15), kind="错误")
    # 并行会话 B：一条落在中间 [10:05, 10:07]，另一条同起点不同终点 [10:00, 10:03]
    publish(site.behavior_tree, DAY1, "另一会话改代码", 10, 5, kind="修改代码", lasts_minutes=2)
    publish(site.behavior_tree, DAY1, "另一会话查日志", 10, 0, kind="排查问题", lasts_minutes=3)
    # 跨午夜未恢复 ERROR 空白 [day0 23:50, day1 00:10]，两边都有并行会话 B 记录
    publish_gap(site.behavior_tree, day(0), (23, 50), (0, 10), kind="错误", end_day=day(1))
    publish(site.behavior_tree, day(0), "夜里并行", 23, 55, kind="调研", lasts_minutes=3)
    publish(site.behavior_tree, day(1), "零点并行", 0, 2, kind="调研", lasts_minutes=3)

    d1 = read_series(site.behavior_tree, cutoff=day(1))
    d2 = read_series(site.behavior_tree, cutoff=day(2))
    assert d2.until(day(1)) == d1  # 截止日不变量成立
    assert [(g.started_at, g.ended_at, g.kind) for g in d1.gaps] == [
        (at(day(0), 10, 0), at(day(0), 10, 15), GapKind.ERROR),
        (at(day(0), 23, 50), at(day(1), 0, 0), GapKind.ERROR),
    ]
    assert [(g.started_at, g.ended_at, g.kind) for g in d2.gaps] == [
        (at(day(0), 10, 0), at(day(0), 10, 15), GapKind.ERROR),
        (at(day(0), 23, 50), at(day(1), 0, 0), GapKind.ERROR),
        (at(day(1), 0, 0), at(day(1), 0, 10), GapKind.ERROR),
    ]


def test_raw_kind_token_preserves_pre_resolution_id_while_kind_token_resolves_to_parent(tmp_path) -> None:
    """Carbon-05 P0-1：SeriesReader 换算已删子词为父词时，``kind_token`` 给下游用换算后父词，
    ``raw_kind_token`` 保留树上原始未换算 ID，且 ``until()`` 完整保留该字段。"""

    from habitus.series.model import SeriesRecord
    from habitus.series.reader import SeriesReader

    site = Site(tmp_path, now=NOW)
    child_id, parent_id = "s-k0280", "s-k0001"
    publish(site.behavior_tree, day(0), "子词事件", 10, 0, kind=child_id)
    publish(site.behavior_tree, day(1), "父词事件", 10, 0, kind=parent_id)

    reader = SeriesReader(site.behavior_tree, kinds=lambda: lambda token: parent_id if token == child_id else token)
    full = reader.read(cutoff=day(2))
    assert [(rec.kind_token, rec.raw_kind_token) for rec in full.records] == [
        (parent_id, child_id),
        (parent_id, parent_id),
    ]
    assert full.until(day(1)).records[0].raw_kind_token == child_id

    with pytest.raises(SeriesError, match="raw_kind_token"):
        SeriesRecord(
            uri="occ:bad",
            name="测试",
            day=day(0),
            started_at=at(day(0), 10, 0),
            last_observed_at=at(day(0), 10, 5),
            kind_token=parent_id,
            lane="session",
            classified=True,
            reminded=False,
            summary="测试",
            raw_kind_token="",
        )
