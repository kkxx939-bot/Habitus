"""白天记的到线和第二天晚上算的对账（裁定 128）：干净的一天（全是选上了真的词的轮、一轮结束以后下一轮才开始、同一个词 45 分钟
内不连着做）按先后经真实组合根一轮一轮记下，第二天跑换代："落在的那一段晚上没到线"是 0、"同一段多记的"是 0、"晚上到线、
白天没记到的"里"别的"是 0；白天记的条数 = 晚上到线的段数 − "一开就结束的"；白天用的提醒表和晚上接的是同一份（都是起步表），
``other_gate`` 是 0。"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, time, timedelta
from pathlib import Path

from habitus.runtime.generation_weights import scene_branch_root
from habitus.scene.weights.gate_store import GateStore
from tests.unit.runtime.daytime_site import DAY, TODAY_DID, A, B, DaytimeSite, V, W, at, entry
from tests.unit.word_pick.site import CST

CLEAN = [
    (A, "8:00", "8:10"),
    (B, "9:00", "9:10"),
    (W, "10:00", "10:10"),
    (A, "11:00", "11:10"),
    (V, "12:00", "12:10"),
    (W, "13:00", "13:10"),
    (B, "14:00", "14:10"),
    (V, "15:00", "15:10"),
]


def _generate(site: DaytimeSite, day: object) -> dict[str, object]:
    generation = site.runtime.components.pipeline("session").generation.generation
    moment = datetime.combine(day, time(1), tzinfo=CST)  # type: ignore[arg-type]
    generation.clock = lambda: moment
    result = asyncio.run(generation.run(day))  # type: ignore[arg-type]
    (step,) = [item for item in result.steps if item.step == "gate"]
    assert step.outcome == "done", step
    return step.report


def test_a_clean_day_reconciles_exactly(tmp_path: Path) -> None:
    site = DaytimeSite(tmp_path)
    try:
        site.table(entry(W, bias=1.0), entry(V, weights={(TODAY_DID, A): 1.0}))
        for number, (word, start, end) in enumerate(CLEAN, start=1):
            site.record(at(start), at(end), word)
            if number % 3 == 0:
                site.reduce()
        site.reduce()
        recorded = site.lines()
        assert recorded

        report = _generate(site, DAY + timedelta(days=1))

        daytime = report["daytime"]
        assert isinstance(daytime, dict)
        post = GateStore(scene_branch_root(site.config, "session"), lane="session").read(DAY)
        reached = [item for item in post.segments if item.reached_at is not None]
        instant = sum(1 for item in reached if item.opened_at >= item.ended_at)
        assert daytime["recorded"] == len(recorded)
        assert daytime["landed_not_reached"] == 0
        assert daytime["extra_same_segment"] == 0
        assert daytime["missed"]["other"] == 0
        assert daytime["recorded"] == len(reached) - instant
        assert daytime["landed_reached"] == len(recorded)
        assert daytime["no_segment"] == 0 and daytime["other_table"] == 0 and daytime["unreadable"] == 0
        assert daytime["other_gate"] == 0 and post.previous is None
        json.dumps(report)  # 报告只有数
        assert site.lines() == recorded  # 白天的文件不改写
    finally:
        site.close()


def test_without_daytime_records_the_reconciliation_is_all_zero(tmp_path: Path) -> None:
    site = DaytimeSite(tmp_path)
    try:
        site.record(at("8:00"), at("8:10"), A)  # 没有表：白天什么都不记
        site.reduce()
        site.table(entry(W, bias=1.0))

        report = _generate(site, DAY + timedelta(days=1))

        daytime = report["daytime"]
        assert isinstance(daytime, dict)
        assert daytime["recorded"] == 0 and daytime["missed"] == {"instant": 0, "other": 0}
        assert not site.path().exists()
    finally:
        site.close()


def test_a_day_the_hook_looked_at_but_recorded_nothing_counts_every_reached_segment_as_missed(tmp_path: Path) -> None:
    """口在跑、白天一条都没记到（口用的表里 w 不到线），晚上用的表里 w 到线：晚上到线的 N 段全数进"白天没记到"，不是 0。
    对照（那一天根本没有文件，都是 0）是上面那条。"""

    site = DaytimeSite(tmp_path)
    try:
        site.table(entry(W))  # 白天用的表：w 永远不到线
        for word, start, end in CLEAN[:4]:
            site.record(at(start), at(end), word)
        site.reduce()
        assert site.lines() == [] and site.path().exists()
        site.table(entry(W, bias=1.0))  # 同一截止日重写最晚一张：晚上算这一天时 w 到线

        report = _generate(site, DAY + timedelta(days=1))

        daytime = report["daytime"]
        assert isinstance(daytime, dict)
        post = GateStore(scene_branch_root(site.config, "session"), lane="session").read(DAY)
        reached = [item for item in post.segments if item.reached_at is not None]
        assert reached
        assert daytime["recorded"] == 0
        assert daytime["missed"]["instant"] + daytime["missed"]["other"] == len(reached)
    finally:
        site.close()


def test_lines_made_with_another_gate_record_are_counted(tmp_path: Path) -> None:
    """上午用前天那份提醒表（换代下午才跑），下午换成昨天那份；晚上算这一天接的是昨天那份：上午那一行数进 ``other_gate``。"""

    site = DaytimeSite(tmp_path)
    try:
        site.table(entry(W, bias=1.0), entry(V, weights={(TODAY_DID, B): 1.0}))
        site.gate(DAY - timedelta(days=2), 0.55)
        site.record(at("8:00"), at("8:10"), A)
        site.gate(DAY - timedelta(days=1), 0.55)
        site.record(at("14:00"), at("14:10"), B)
        site.reduce()
        assert [(line["word"], line["gate_day"]) for line in site.lines()] == [
            (W, (DAY - timedelta(days=2)).isoformat()),
            (V, (DAY - timedelta(days=1)).isoformat()),
        ]

        report = _generate(site, DAY + timedelta(days=1))

        daytime = report["daytime"]
        assert isinstance(daytime, dict)
        post = GateStore(scene_branch_root(site.config, "session"), lane="session").read(DAY)
        assert post.previous == DAY - timedelta(days=1)
        assert (daytime["recorded"], daytime["other_gate"], daytime["other_table"]) == (2, 1, 0)
    finally:
        site.close()
