"""那一拍：推水位、两拍之间隔久了写「未观测」、给还没封口的判断选词；每拍一个 span。"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from habitus.runtime.foresight_tick import ForesightTick
from habitus.runtime.generation_watermark import TickTrack, TickWatermark, TickWatermarkError, TickWatermarkStore
from tests.unit.scene.fixtures import DAY1, at

TODAY = DAY1 + timedelta(days=3)  # 2026-08-18
SHANGHAI = ZoneInfo("Asia/Shanghai")


class Picking:
    """未封口的桥的替身：记下每次选词问到哪一刻。"""

    def __init__(self) -> None:
        self.until: list[datetime] = []

    async def prepare(self, *, until: datetime) -> None:
        self.until.append(until)


def tick(clock: list[datetime], *, track: TickTrack | None = None, unsealed: Picking | None = None) -> ForesightTick:
    return ForesightTick(unsealed or Picking(), zone=SHANGHAI, clock=lambda: clock[0], track=track)


def test_each_tick_is_a_span_with_the_gate_and_how_late_it_started(tmp_path) -> None:
    """trace 细度：每拍一个 ``foresight.tick`` span，带时刻、lane、闸放没放行及原因、离它该开始的槽边界晚了多少、一拍用时
    （实时化方案第 10 节 E12）；落换代同一份本地 trace（按当地日子一天一份）。"""

    from habitus.runtime.generation_trace import TraceFiles

    traces = TraceFiles(tmp_path / "traces", artifact_root=tmp_path)
    run = tick([at(TODAY, 10, 15) + timedelta(seconds=7)])
    run.trace = traces.sink
    asyncio.run(run.run_once(scheduled=at(TODAY, 10, 15)))
    (span,) = traces.read(TODAY)
    attributes = span["attributes"]
    assert span["name"] == "foresight.tick" and span["parent_id"] is None
    assert attributes["lane"] == "session" and attributes["gate_open"] is True and attributes["skipped"] == ""
    assert attributes["lateness_seconds"] == 7.0 and "tick_seconds" in attributes


def test_the_tick_checks_its_lane() -> None:
    with pytest.raises(ValueError):
        ForesightTick(Picking(), zone=SHANGHAI, lane="")


def test_each_tick_picks_words_for_the_unsealed_judgements_up_to_now() -> None:
    """物理一支还没落树、没带选词结果的判断，每拍交未封口的桥选词（选到此刻）。"""

    picking = Picking()
    clock = [at(TODAY, 10, 0)]
    run = tick(clock, unsealed=picking)
    asyncio.run(run.run_once())
    clock[0] = at(TODAY, 10, 15)
    asyncio.run(run.run_once())
    assert picking.until == [at(TODAY, 10, 0), at(TODAY, 10, 15)]


def test_a_gap_between_ticks_is_written_as_unwatched_and_the_watermark_advances(tmp_path) -> None:
    """实时化方案第 5、6 节（缺陷 1，E7、E15）：每拍跑完把水位落盘；下一拍离上一拍超过容差（2 槽），中间那段交会话一支写成
    「未观测」，落盘它的结尾；第一次启动（没有水位）不写。写不成：这一拍报出、水位不推。"""

    written: list[tuple[datetime, datetime]] = []
    store = TickWatermarkStore(tmp_path / "foresight" / "session")
    track = TickTrack(
        store, slot=timedelta(minutes=15), tolerance_slots=2, unwatched=lambda start, end: written.append((start, end))
    )
    clock = [at(TODAY, 10, 0)]
    run = tick(clock, track=track)
    first = asyncio.run(run.run_once())
    assert first.unwatched is None and written == []  # 第一次启动：不知道之前在不在跑
    assert store.read().ticked_at == at(TODAY, 10, 0)
    clock[0] = at(TODAY, 10, 15)
    assert asyncio.run(run.run_once()).unwatched is None
    clock[0] = at(TODAY, 13, 45)  # 合盖三个半小时
    late = asyncio.run(run.run_once())
    assert written == [(at(TODAY, 10, 15), at(TODAY, 13, 45))] and late.unwatched == written[0]
    assert store.read().unwatched_until == at(TODAY, 13, 45) and store.read().ticked_at == at(TODAY, 13, 45)
    assert store.read().overnight_until is None  # 白天合盖：不跨零点

    def broken(_start, _end) -> None:  # type: ignore[no-untyped-def]
        raise OSError("judgement store")

    track.unwatched = broken
    clock[0] = at(TODAY, 18, 0)
    with pytest.raises(OSError):
        asyncio.run(run.run_once())
    assert store.read().ticked_at == at(TODAY, 13, 45)  # 写不成：水位不推，下一拍再写


def test_each_tick_reports_how_many_ticks_since_the_previous_one(tmp_path) -> None:
    """span 读数 ``ticks_since_previous`` 记这一拍离上一拍隔了几拍（被挤掉一拍是 2）；第一次启动是 None。"""

    clock = [at(TODAY, 10, 0)]
    track = TickTrack(
        TickWatermarkStore(tmp_path / "foresight" / "session"), slot=timedelta(minutes=15), tolerance_slots=2
    )
    run = tick(clock, track=track)
    ticks = []
    for hour, minute in ((10, 0), (10, 15), (10, 45), (14, 0)):
        clock[0] = at(TODAY, hour, minute)
        ticks.append(asyncio.run(run.run_once()).ticks_since_previous)
    assert ticks == [None, 1, 2, 13]


def test_a_tick_watermark_with_a_repeated_key_is_refused(tmp_path) -> None:
    """F7：水位文件里同一个键写了两次——报错，不让后一个悄悄盖掉前一个。"""

    store = TickWatermarkStore(tmp_path)
    store.write(TickWatermark(ticked_at=at(TODAY, 10, 0)))
    text = store.path.read_text(encoding="utf-8")
    store.path.write_text(text.replace("{", '{\n  "ticked_at": null,', 1), encoding="utf-8")
    with pytest.raises(TickWatermarkError, match="repeats"):
        store.read()


def test_the_watermark_keeps_its_on_disk_shape_and_its_two_unused_keys_are_written_empty(tmp_path) -> None:
    """``formed_through`` / ``formed_generation`` 没有读者了，盘上的格式不变（``tick_watermark_v2``，键集照旧）：写成 null，读的
    时候不看——留着旧值的文件照样读得出；缺了这两个键的文件照样按坏文件拒、点名是哪个文件。"""

    store = TickWatermarkStore(tmp_path)
    store.write(TickWatermark(ticked_at=at(TODAY, 10, 0)))
    raw = json.loads(store.path.read_text(encoding="utf-8"))
    assert raw["schema"] == "tick_watermark_v2"
    assert raw["formed_through"] is None and raw["formed_generation"] is None
    old = {**raw, "formed_through": at(TODAY, 9, 45).isoformat(), "formed_generation": TODAY.isoformat()}
    store.path.write_text(json.dumps(old), encoding="utf-8")
    assert store.read() == TickWatermark(ticked_at=at(TODAY, 10, 0))
    del old["formed_generation"]
    store.path.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(TickWatermarkError, match="tick_watermark.json"):
        store.read()


def test_only_a_gap_reaching_back_before_midnight_is_kept_as_the_overnight_one(tmp_path) -> None:
    """用户 2026-11-16：换代只等伸进昨天的那段「未观测」落树。醒来写的空白从零点之前开始就记成跨夜的那一段；之后白天合盖写的
    空白只推 ``unwatched_until``，不动跨夜的那一段。"""

    store = TickWatermarkStore(tmp_path)
    store.write(TickWatermark(ticked_at=at(TODAY - timedelta(days=1), 22, 0)))
    written: list[tuple[datetime, datetime]] = []
    track = TickTrack(
        store, slot=timedelta(minutes=15), tolerance_slots=2, unwatched=lambda start, end: written.append((start, end))
    )
    morning = at(TODAY, 9, 0)
    asyncio.run(track.begin(morning))
    asyncio.run(track.write(store.read().ticked(morning)))
    assert store.read().overnight_until == morning and store.read().unwatched_until == morning
    afternoon = at(TODAY, 14, 0)
    asyncio.run(track.begin(afternoon))
    assert written[-1] == (morning, afternoon)
    assert store.read().unwatched_until == afternoon and store.read().overnight_until == morning
