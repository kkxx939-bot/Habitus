"""预测不等换代（2026-11-16）阶段 C 补的验收里还留着的：旧版本的水位明确拒掉、换代只等跨零点的空白。"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from habitus.runtime.generation_watermark import (
    WATERMARK_FILENAME,
    TickWatermark,
    TickWatermarkError,
    TickWatermarkStore,
)
from tests.integration.test_runtime_assembly import _fully_enabled_runtime

ZONE = ZoneInfo("Asia/Shanghai")
BASE = date(2026, 10, 12)


def clock(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=ZONE)


def _write_v1_watermark(root: Path, at: datetime) -> Path:
    path = root / WATERMARK_FILENAME
    root.mkdir(parents=True, exist_ok=True)
    stamp = at.isoformat()
    body = {
        "schema": "tick_watermark_v1",
        "ticked_at": stamp,
        "unwatched_until": None,
        "formed_through": stamp,
        "formed_generation": at.date().isoformat(),
    }
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_adversarial_a_v1_watermark_stops_both_the_tick_and_the_generation(tmp_path: Path) -> None:
    """上一个版本形状的水位（升级后盘上留着的 ``tick_watermark_v1``）：那一拍与换代的触发都读它，一直抛——明确报错，不悄悄当空。"""

    runtime = _fully_enabled_runtime(tmp_path)
    pipeline = runtime.components.pipeline("session")
    assert pipeline is not None and pipeline.tick is not None and pipeline.foresight is not None
    today = date(2026, 10, 20)
    _write_v1_watermark(pipeline.foresight.watermark.root, clock(today, 9))
    tick = pipeline.tick
    tick._clock = lambda: clock(today, 10, 15)
    with pytest.raises(TickWatermarkError):
        asyncio.run(tick.run_once())
    generation = pipeline.generation.generation
    generation.clock = lambda: clock(today, 10, 15)
    generation.closed_days = lambda: (today - timedelta(days=2), today - timedelta(days=1))
    with pytest.raises(TickWatermarkError):
        generation.ready()


def test_adversarial_a_v1_watermark_error_names_the_file(tmp_path: Path) -> None:
    root = tmp_path.resolve() / "foresight"
    path = _write_v1_watermark(root, clock(BASE, 9))
    with pytest.raises(TickWatermarkError) as caught:
        TickWatermarkStore(root).read()
    assert str(path) in str(caught.value) or WATERMARK_FILENAME in str(caught.value)


def test_c10_a_stretch_that_starts_today_is_not_overnight_but_one_from_before_midnight_is() -> None:
    """``TickWatermark.unwatched``：从零点之前开始的空白记成跨夜那一段；今天零点之后开始的只推 ``unwatched_until``。"""

    today = BASE + timedelta(days=4)
    mark = TickWatermark().unwatched(clock(today - timedelta(days=1), 23), clock(today, 9))
    assert mark.overnight_until == clock(today, 9)
    later = mark.unwatched(clock(today, 10), clock(today, 11))
    assert later.unwatched_until == clock(today, 11) and later.overnight_until == clock(today, 9)
    edge = TickWatermark().unwatched(clock(today - timedelta(days=1), 23, 30), clock(today, 0))
    assert edge.overnight_until == clock(today, 0)


def test_c11_the_generation_waits_for_an_overnight_stretch_written_by_the_first_tick_of_the_day(tmp_path: Path) -> None:
    """C11（单元一半）：昨晚 23:00 合盖、今天 09:00 开盖。开盖前换代不触发（水位停在昨晚）；09:00 那一拍写下跨夜空白后，等到 09:30
    才触发——给归约留了 2 槽把这段落树。重放一半见 ``summary.json`` 的 ``unreduced_gaps``。"""

    runtime = _fully_enabled_runtime(tmp_path)
    pipeline = runtime.components.pipeline("session")
    assert pipeline is not None
    generation = pipeline.generation.generation
    zone = runtime.config.locale.zone()
    today = date(2026, 10, 20)
    generation.closed_days = lambda: (today - timedelta(days=2), today - timedelta(days=1))
    closed = datetime.combine(today - timedelta(days=1), time(23), tzinfo=zone)
    opened = datetime.combine(today, time(9), tzinfo=zone)
    steps = [
        (opened, TickWatermark(ticked_at=closed)),
        (opened + timedelta(minutes=15), TickWatermark(ticked_at=opened).unwatched(closed, opened)),
        (
            opened + timedelta(minutes=30),
            TickWatermark(ticked_at=opened + timedelta(minutes=15)).unwatched(closed, opened),
        ),
        (
            opened + timedelta(minutes=45),
            TickWatermark(ticked_at=opened + timedelta(minutes=30)).unwatched(closed, opened),
        ),
    ]
    found = []
    for now, mark in steps:
        generation.clock = lambda now=now: now + timedelta(seconds=1)
        generation.watermark = lambda mark=mark: mark
        found.append(generation.ready().day)
    assert found == [None, None, None, today]
