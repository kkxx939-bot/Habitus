"""白天读树和还没落树的判断（片 4b）：按天读不走按天缓存、不碰脏日日志和读者水位、不读空白，交回序列记录和这几天全部事件
文档（被跳过的也算）的 ``chain_digest``；还没落树的判断转成序列记录和读树用同一套跳过、换算、认词。"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from habitus.behavior.kinds.ids import Lane, continued_token, missing_token, not_event_token, pending_token
from habitus.behavior.tree.dirty_days import DirtyDayLog
from habitus.series import SeriesError
from habitus.series.reader import SeriesReader, unsealed_records
from tests.unit.kind_ids import kind_id
from tests.unit.scene.fixtures import DAY1, DAY2, Site, at, publish

NOW = datetime(2026, 8, 18, 9, 0, tzinfo=at(DAY1, 0, 0).tzinfo)


def test_reading_days_never_serves_a_cached_today_and_leaves_the_dirty_log_alone(tmp_path) -> None:
    site = Site(tmp_path, now=NOW)
    publish(site.behavior_tree, DAY1, "写周报", 9, 0, kind="写周报", chain_digest="a" * 64)
    log = DirtyDayLog(tmp_path / "reduction")
    reader = SeriesReader(site.behavior_tree, (log,))
    reader.read(cutoff=DAY2)  # 缓存里有了 DAY1，日志水位也推了
    first, _ = reader.read_days([DAY1])
    later = publish(site.behavior_tree, DAY1, "写方案", 10, 0, kind="写方案", chain_digest="b" * 64)  # 不记脏

    second, chains = reader.read_days([DAY1])

    assert later not in {record.uri for record in first.records}
    assert later in {record.uri for record in second.records}
    assert chains == frozenset({"a" * 64, "b" * 64})
    assert later not in {record.uri for record in reader.read(cutoff=DAY2).records}  # 换代那份缓存照旧


def test_reading_days_does_not_touch_the_readers_cache_or_watermark(tmp_path) -> None:
    site = Site(tmp_path, now=NOW)
    publish(site.behavior_tree, DAY1, "写周报", 9, 0, kind="写周报")
    log = DirtyDayLog(tmp_path / "reduction")
    log.record({DAY1})
    reader = SeriesReader(site.behavior_tree, (log,), name="daytime")

    reader.read_days([DAY1])

    assert reader._days == {} and reader._read_through is None
    assert log.after(0) == (log.last(), frozenset({DAY1}))  # 日志没被这个读者截过


def test_today_is_read_and_skipped_documents_still_give_their_chain(tmp_path) -> None:
    site = Site(tmp_path, now=NOW)
    kept = publish(site.behavior_tree, DAY2, "写周报", 9, 0, kind="写周报", chain_digest="a" * 64)
    publish(site.behavior_tree, DAY2, "通知", 9, 30, kind=not_event_token(Lane.SESSION), chain_digest="b" * 64)
    publish(site.behavior_tree, DAY2, "接着改", 9, 40, kind=continued_token(Lane.SESSION), chain_digest="c" * 64)
    publish(site.behavior_tree, DAY2, "写周报-2", 9, 0, kind="写周报", chain_digest="d" * 64, original_name="写周报")
    publish(site.behavior_tree, DAY1, "昨天的", 22, 0, kind="写方案", chain_digest="e" * 64)

    series, chains = SeriesReader(site.behavior_tree).read_days([DAY1, DAY2])

    assert series.cutoff == DAY2 + timedelta(days=1)
    assert [record.uri for record in series.records if record.day == DAY2] == [kept]
    assert len(series.records) == 2
    assert chains == frozenset(letter * 64 for letter in "abcde")
    assert series.gaps == ()


def _row(token: str, chain: str, hour: int, minute: int = 0, *, day: date = DAY2) -> dict[str, object]:
    started = at(day, hour, minute)
    return {
        "chain_digest": chain,
        "name": "写周报",
        "summary": "他让助手写周报；助手写完了。",
        "started_at": started,
        "last_observed_at": started + timedelta(minutes=10),
        "kind_token": token,
    }


def test_an_unsealed_judgement_reads_like_the_same_record_on_the_tree(tmp_path) -> None:
    site = Site(tmp_path, now=NOW)
    publish(
        site.behavior_tree, DAY2, "写周报", 9, 0, kind="写周报", summary="他让助手写周报；助手写完了。",
        goal=None, place=None,
    )  # fmt: skip
    (on_tree,) = SeriesReader(site.behavior_tree).read_days([DAY2])[0].records

    (unsealed,) = unsealed_records([_row(kind_id("写周报"), "f" * 64, 9)], resolve=None)

    assert unsealed.uri != on_tree.uri
    for field in ("name", "day", "started_at", "last_observed_at", "kind_token", "lane", "classified", "reminded"):
        assert getattr(unsealed, field) == getattr(on_tree, field), field


def test_unsealed_judgements_are_skipped_resolved_and_classified_by_the_same_rules() -> None:
    word, parent = kind_id("写周报"), kind_id("写文档")
    rows = [
        _row(word, "1" * 64, 9),
        _row(not_event_token(Lane.SESSION), "2" * 64, 10),
        _row(continued_token(Lane.SESSION), "3" * 64, 11),
        _row(missing_token(Lane.SESSION), "4" * 64, 12),
        _row(pending_token(Lane.SESSION), "5" * 64, 13),
    ]

    records = unsealed_records(rows, resolve=lambda token: parent if token == word else token)

    assert [(record.kind_token, record.classified) for record in records] == [
        (parent, True),
        (missing_token(Lane.SESSION), False),
        (pending_token(Lane.SESSION), False),
    ]
    assert len({record.uri for record in records}) == 3
    with pytest.raises(SeriesError):
        unsealed_records([_row("不是编号", "6" * 64, 14)], resolve=None)
