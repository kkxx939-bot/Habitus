"""白天判、写进出口、被取走记"说了"、晚上读回来（裁定 129），经真实组合根（预测层、语义树都开着）走整条链。

- 权重表手工造（只有写周报 w 一个词：一天开始时把握约 0.27、在线下；写总结（a）做完那一刻约 0.73、到线；他做完 w 以后新开的一段
  只有"自己今天做过"，又在线下），每晚换代跑完以后把它重写成截止到昨天的同一张（换代自己训练的那张被盖掉），这样白天、晚上
  用的都是这张表，账能照规格手算。上一晚的提醒表第一份手工放（线 0.55、w 提醒）；之后都是换代算出来的。
- 每一轮经会话 lane 正常记下（选词按脚本答），口的钟是这一轮结束后 30 秒；取的时候宿主的钟、服务端的钟各拨一刻。
- 规矩是默认配置：线步子 0.02、目标 0.2（进线一段：做了 −0.004、没做 +0.016），连错 2 次进静默、连着预测对 2 次恢复、一天 1 次。
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.kinds.ids import ClassId
from habitus.runtime.foresight_said import SaidLine, SaidLog
from habitus.runtime.generation_weights import scene_branch_root
from habitus.scene.weights import WeightTable, WordEntry
from habitus.scene.weights.gate_day import GateDay
from habitus.scene.weights.gate_model import GateTable, Mode, WordGate
from habitus.scene.weights.gate_store import GateStore
from habitus.scene.weights.moments import TODAY_DID
from habitus.scene.weights.store import WeightStore
from tests.unit.runtime.daytime_site import DaytimeSite
from tests.unit.word_pick.site import CST

START = date(2026, 4, 6)
WEEKLY, OTHER = "s-k0002", "s-k0003"  # 写周报、写总结（别的一件事）
SENTENCE = "该写周报了"
STEP, TARGET = 0.02, 0.2


def at(day: date, clock: str) -> datetime:
    hour, minute, *second = map(int, clock.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, *second, tzinfo=CST)


def day_of(index: int) -> date:
    return START + timedelta(days=index)


def request_id(day: date, number: int = 1) -> str:
    return f"session.{day:%Y%m%d}.{WEEKLY}.r{number}"


def moved(line: float, *done: bool) -> float:
    for item in done:
        line += STEP * ((0.0 if item else 1.0) - TARGET)
    return line


class World:
    """一份装好的运行时和手工的表；``turn`` 记一轮、``claim`` 取、``night`` 归约并跑一代。"""

    def __init__(self, tmp_path: Path, **options: Any) -> None:
        self.site = DaytimeSite(tmp_path, **options)
        self.config = self.site.config
        self.trained: dict[date, WeightTable] = {}
        self.root = scene_branch_root(self.config, "session")
        branch = self.site.session
        branch.kind_store.update(
            lambda current: current.with_active(
                {
                    **current.active,
                    ClassId.parse(WEEKLY): START - timedelta(30),
                    ClassId.parse(OTHER): START - timedelta(30),
                }
            )
        )
        self.table(START - timedelta(days=1))
        GateStore(self.root, lane="session").write(
            GateDay(
                "session", START - timedelta(days=1), START - timedelta(days=2), None, 0.55, (), GateTable(TARGET, 0.55)
            )
        )

    def table(self, through: date) -> None:
        entry = WordEntry(WEEKLY, -1.0, {(TODAY_DID, OTHER): 2.0}, {}, 7, 1.0, None, (), START - timedelta(60))
        table = WeightTable("session", through, 0.1, 10, {WEEKLY: entry}, None)
        WeightStore(self.root, lane="session", fallback_generations=self.config.lifecycle.fallback_generations).write(
            table
        )

    def turn(self, day: date, start: str, end: str, word: str, conversation: str = "c1") -> None:
        self.site.record(at(day, start), at(day, end), word, conversation=f"{conversation}-{day.isoformat()}")

    def claim(self, day: date, host_clock: str, conversation: str = "c1", server: str | None = None) -> Any:
        moment = at(day, host_clock)
        return self.site.claim(
            f"{conversation}-{day.isoformat()}", moment, server=None if server is None else at(day, server)
        )

    def ask(
        self, day: date, asked_clock: str, conversation: str = "c1", *, answer: str = "知道了", server: str | None = None
    ) -> int:
        moment = at(day, asked_clock)
        return self.site.ask(
            f"{conversation}-{day.isoformat()}",
            SENTENCE,
            moment,
            answer=answer,
            server=None if server is None else at(day, server),
        )

    def night(self, today: date, clock: str = "1:00") -> Any:
        """归约，跑 ``today`` 这一代（换代的钟是 ``today`` 的 ``clock``），记下换代自己训练的那张（``trained``），再把表重写成
        手工那张（截止到昨天）。"""

        self.site.reduce()
        generation = self.site.runtime.components.pipeline("session").generation.generation
        moment = at(today, clock)
        generation.clock = lambda: moment
        result = asyncio.run(generation.run(today))
        store = WeightStore(self.root, lane="session", fallback_generations=self.config.lifecycle.fallback_generations)
        if today - timedelta(days=1) in store.days():
            self.trained[today - timedelta(days=1)] = store.read(today - timedelta(days=1))  # 换代自己训练的那张
        self.table(today - timedelta(days=1))
        return result

    def record(self, day: date) -> GateDay:
        return GateStore(self.root, lane="session").read(day)

    def said_report(self, result: Any) -> dict[str, int]:
        step = next(item for item in result.steps if item.step == "gate")
        return dict(step.report["said"])

    def daytime(self, result: Any) -> dict[str, Any]:
        step = next(item for item in result.steps if item.step == "gate")
        return dict(step.report["daytime"])

    def verdicts(self, day: date) -> list[tuple[int, str, str | None]]:
        return [(line["segment"], line["verdict"], line["gate_day"]) for line in self.site.of(WEEKLY, day)]

    def close(self) -> None:
        self.site.close()


@pytest.fixture
def world(tmp_path: Path) -> Any:
    built = World(tmp_path)
    yield built
    built.close()


def _first(record: GateDay) -> Any:
    return next(item for item in record.segments if item.word == WEEKLY and item.number == 1)


def test_one_day_moment_by_moment_said_right_and_said_after_he_started(world: World) -> None:
    """设计第八节场景①（平常的一天：说了一条，他做了）和场景⑤（取走时他已经开口去做了），每一刻读盘。"""

    d, e = day_of(0), day_of(1)
    # ① 08:30–09:00 一轮写总结，09:00:30 记下：写周报在 09:00 到线 → 说
    world.turn(d, "8:30", "9:00", OTHER)
    assert world.verdicts(d) == [(1, "说", (d - timedelta(1)).isoformat())]
    assert world.site.rows() == [
        {
            "request_id": request_id(d),
            "kind_token": WEEKLY,
            "text": SENTENCE,
            "deadline": at(d + timedelta(days=1), "0:00").isoformat(),
            "formed_at": at(d, "9:00").isoformat(),
            "level": 1,
            "day": d.isoformat(),
            "lane": "session",
            "daily_limit": 1,
            "confidence": pytest.approx(1.0 / (1.0 + math.exp(-1.0))),
        }
    ]
    # 09:05 他在 c1 敲一句话，插件召回以后（宿主的钟 09:05:03）来取：领取本身不写"说了"
    (got,) = world.claim(d, "9:05:03")
    assert (got.request_id, got.text, got.claimed_at) == (request_id(d), SENTENCE, at(d, "9:05:03"))
    assert got.lease_until == at(d, "9:35:03")
    (claim,) = world.site.claimed().values()
    assert claim["holder"]["session"] == f"c1-{d.isoformat()}"
    assert world.site.said(d) == []
    # 09:05:10 agent 真用提问工具问出提醒：这才按问出口的时刻补写"说了"的流水（裁定 133）
    assert world.ask(d, "9:05:10") == 1
    assert world.site.said(d) == [
        {
            "schema": "habitus.said/v1",
            "request_id": request_id(d),
            "word": WEEKLY,
            "day": d.isoformat(),
            "reached_at": at(d, "9:00").isoformat(),
            "claimed_at": at(d, "9:05:10").isoformat(),
        }
    ]
    # 那一轮（09:05–09:19，不是写周报）记下：今天已经占了 1 次 → 第4关，清单空
    world.turn(d, "9:05", "9:19", OTHER)
    assert world.site.rows() == [] and list(world.site.claimed()) == [request_id(d)]
    # 10:00–10:40 他写周报：第 1 段在 10:00 结束；第 2 段在线下
    world.turn(d, "10:00", "10:40", WEEKLY)
    assert world.verdicts(d) == [(1, "说", (START - timedelta(1)).isoformat())]
    # 10:10 另一个会话 c2 来取：拿不到
    assert world.claim(d, "10:10", conversation="c2") == ()

    # ⑤ 第二天：换代跑完以后，14:00–14:15 一轮写总结，写周报 14:15 到线
    first = world.night(e)
    record = world.record(d)
    segment = _first(record)
    assert (segment.said, segment.bucket.value, segment.result.value, segment.counted) == (True, "说了", "说对", True)
    assert record.table.line == pytest.approx(moved(0.55, True))
    assert record.table.gate_of(WEEKLY) == WordGate(Mode.REMIND, 0, 0)
    assert world.said_report(first) == {
        "unplaced": 0, "mismatched": 0, "after_start": 0, "shifted": 0, "unreadable": 0, "failed_days": 0, "no_table": 0,
    }  # fmt: skip
    assert list(world.site.claimed()) == [request_id(d)]  # 补证窗（24h）内仍保留关联记录
    world.turn(e, "14:00", "14:15", OTHER)
    assert request_id(d) in world.site.claimed()  # 还在 d 的 24h 补证窗内，但不可再发、不再开放
    assert [(row["request_id"], row["formed_at"]) for row in world.site.rows()] == [
        (request_id(e), at(e, "14:15").isoformat())
    ]
    # 14:25:00 他在 c1 提前领走，14:30:00 已经开始写周报，14:35:00 agent 才问出口 → 真实展示晚于开做（不算、不标 reminded）
    (got,) = world.claim(e, "14:25:00")
    assert got.request_id == request_id(e)
    assert world.ask(e, "14:35:00") == 1
    # 这一轮（开口 14:30:00、最后一条 14:50）记下：写周报第 1 段在 14:30:00 结束；今天占了 1 次 → 清单空
    world.turn(e, "14:30", "14:50", WEEKLY)
    assert world.site.rows() == []
    second = world.night(e + timedelta(days=1))
    record = world.record(e)
    segment = _first(record)
    assert segment.answer.value == "做了" and segment.ended_at == at(e, "14:30")
    assert (segment.said, segment.bucket.value, segment.result.value, segment.counted) == (True, "说了", "不算", False)
    assert record.table.line == pytest.approx(moved(0.55, True))  # 线不因它动
    assert record.table.gate_of(WEEKLY) == WordGate(Mode.REMIND, 0, 0)
    assert world.said_report(second)["after_start"] == 1


def test_several_days_through_the_real_runtime(world: World) -> None:
    """设计 7.3：说对的一天；连着两天说错、第三天判第3关不写进出口；静默里连着两次预测对、恢复、又能说；一天"取走时他已经
    开口去做了"。每天的流水、记录、线和状态和照规格手算的逐位相同。"""

    plan = [
        # (那一天做什么, 期望：流水行数、第 1 段的归类/结果/进线、当晚的线、当晚的状态、白天第 1 段的判定)
        ("说了、做了", 1, ("说了", "说对", True), True, WordGate(Mode.REMIND, 0, 0), "说"),
        ("说了、没做", 1, ("说了", "说错", True), False, WordGate(Mode.REMIND, 1, 0), "说"),
        ("说了、没做", 1, ("说了", "说错", True), False, WordGate(Mode.SILENT, 2, 0), "说"),
        ("静默、之后做了", 0, ("静默", "预测对", True), True, WordGate(Mode.SILENT, 2, 1), "第3关"),
        ("静默、之后做了", 0, ("静默", "预测对", True), True, WordGate(), "第3关"),
        ("说了、取走时已经开口去做", 1, ("说了", "不算", False), None, WordGate(), "说"),
    ]
    line = 0.55
    for index, (what, lines, segment_want, done, state, verdict) in enumerate(plan):
        d = day_of(index)
        if index:
            world.night(d)
        if what == "说了、取走时已经开口去做":
            world.turn(d, "14:00", "14:15", OTHER)
            assert [row["request_id"] for row in world.site.rows()] == [request_id(d)]
            assert [item.text for item in world.claim(d, "14:30:03")] == [SENTENCE]
            assert world.ask(d, "14:30:10") == 1
            world.turn(d, "14:30", "14:50", WEEKLY)
        else:
            world.turn(d, "8:30", "9:00", OTHER)
            if verdict == "说":
                assert [row["request_id"] for row in world.site.rows()] == [request_id(d)]
                assert [item.text for item in world.claim(d, "9:05:03")] == [SENTENCE]
                assert world.ask(d, "9:05:10") == 1
            else:
                assert world.site.rows() == []  # 第3关：不写进出口
            if done:
                world.turn(d, "15:00", "15:30", WEEKLY)
            else:
                world.turn(d, "11:00", "11:10", OTHER, conversation="c2")  # 下一轮记下时口收回取走过的那条
        assert world.site.rows() == []
        assert [item[1] for item in world.verdicts(d)][:1] == [verdict]
        result = world.night(d + timedelta(days=1))
        record = world.record(d)
        segment = _first(record)
        said = world.site.said(d)
        if done is not None:
            line = moved(line, done)
        assert (record.previous, record.table_through) == (d - timedelta(days=1), d - timedelta(days=1)), what
        assert len(said) == lines, what
        assert (segment.bucket.value, segment.result.value, segment.counted) == segment_want, what
        assert record.table.line == pytest.approx(line, abs=1e-12), what
        assert record.table.gate_of(WEEKLY) == state, what
        report = world.said_report(result)
        assert report == {
            "unplaced": 0,
            "mismatched": 0,
            "after_start": 1 if done is None else 0,
            "shifted": 0,
            "unreadable": 0,
            "failed_days": 0,
            "no_table": 0,
        }, what
        # 其余的段（他做完以后新开的那一段）在线下：不进线、不动状态
        assert all(not item.counted for item in record.segments if item.word == WEEKLY and item.number > 1)


def test_a_late_morning_uses_the_older_record_then_the_new_one(world: World) -> None:
    """设计场景⑦：连着两天说错（第二晚进静默）；第三天 09:00 才开机，换代 09:15 才跑——上午口用前天那份（还在提醒）判"说"、
    被取走；换代写出昨天那份（静默）以后，下午同一段第4关。第四晚以事实为准：说了、没做 → 说错、连错 3、仍静默；重算是第3关，
    ``mismatched`` 1；对账里白天用的提醒表和这一晚接的不一样，``other_gate`` 1。"""

    one, two, three, four = (day_of(index) for index in range(4))
    for index, d in enumerate((one, two)):
        if index:
            world.night(d)
        world.turn(d, "8:30", "9:00", OTHER)
        assert len(world.claim(d, "9:05:03")) == 1
        assert world.ask(d, "9:05:10") == 1
    world.site.reduce()
    # 第三天 09:00 开机：盘上最晚的提醒表是第一天那份
    world.turn(three, "8:58", "9:00", OTHER)
    assert world.verdicts(three) == [(1, "说", one.isoformat())]
    assert [item.request_id for item in world.claim(three, "9:05:03")] == [request_id(three)]
    assert world.ask(three, "9:05:10") == 1
    world.night(three, "9:15")
    assert world.record(two).table.gate_of(WEEKLY) == WordGate(Mode.SILENT, 2, 0)
    world.turn(three, "14:00", "14:10", OTHER)
    assert world.site.rows() == []  # 已经占了 1 次：第4关（第4关在第3关之前查）
    assert world.verdicts(three) == [(1, "说", one.isoformat())]  # 这一段只记第一次到线那一轮

    result = world.night(four)
    record = world.record(three)
    segment = _first(record)
    assert (segment.said, segment.bucket.value, segment.result.value, segment.counted) == (True, "说了", "说错", True)
    assert record.table.gate_of(WEEKLY) == WordGate(Mode.SILENT, 3, 0)
    assert record.table.line == pytest.approx(moved(0.55, False, False, False), abs=1e-12)
    assert world.said_report(result)["mismatched"] == 1
    assert world.daytime(result)["other_gate"] == 1
    assert len(world.site.said(three)) == 1


# ── 被提醒才做的接进换代（裁定 130）────────────────────────────────────────


def _two_days(world: World) -> tuple[Any, Any]:
    """第一天 07:00 自己写了一次周报（自然的）；09:00 写周报到线、09:05:03 他在 09:05 那一句开头取走，10:00 才去写 → 被提醒
    才做的。第二天 14:15 到线、14:30:03 取走，他 14:30 那一句正好就是去写 → 取走时他已经开口去做了。预测层关着时没有口、没有
    出口，流水由手工放进同样的两行（像开过又关了）。"""

    d, e = day_of(0), day_of(1)
    on = world.config.foresight.enabled
    log = SaidLog(world.config.foresight_root / "session", lane="session")
    world.turn(d, "7:00", "7:20", WEEKLY, conversation="c0")
    world.turn(d, "8:30", "9:00", OTHER)
    if on:
        assert [item.request_id for item in world.claim(d, "9:05:03")] == [request_id(d)]
        assert world.ask(d, "9:05:10") == 1
    else:
        log.append(SaidLine(request_id(d), WEEKLY, d, at(d, "9:00"), at(d, "9:05:10")))
    world.turn(d, "9:05", "9:19", OTHER)
    world.turn(d, "10:00", "10:40", WEEKLY)
    first = world.night(e)
    world.turn(e, "14:00", "14:15", OTHER)
    if on:
        assert [item.request_id for item in world.claim(e, "14:30:03")] == [request_id(e)]
        assert world.ask(e, "14:30:10") == 1
    else:
        log.append(SaidLine(request_id(e), WEEKLY, e, at(e, "14:15"), at(e, "14:30:10")))
    world.turn(e, "14:30", "14:50", WEEKLY)
    second = world.night(e + timedelta(days=1))
    assert [(line["reached_at"], line["claimed_at"]) for line in world.site.said(d) + world.site.said(e)] == [
        (at(d, "9:00").isoformat(), at(d, "9:05:10").isoformat()),
        (at(e, "14:15").isoformat(), at(e, "14:30:10").isoformat()),
    ]  # 问出口时刻在 09:05:10、14:30:10：第二天晚于 14:30:00 开做
    return first, second


def _weights_report(result: Any) -> dict[str, Any]:
    return dict(next(item for item in result.steps if item.step == "weights").report)


def _said_segment(record: GateDay) -> Any:
    (segment,) = [item for item in record.segments if item.word == WEEKLY and item.said]
    return segment


@pytest.mark.parametrize("learn", [True, False])
def test_a_reminder_taken_before_he_starts_is_marked_through_the_real_runtime(tmp_path: Path, learn: bool) -> None:
    """设计第八节判据 7：预测层开着，第一天 10:00 那一次被标——下一代的表里"自然做过几次"比预测层关着（流水在盘上、不读）
    少 1，提醒表记录里那一段说对；第二天正好在他去做的那一句取走的不标、结果不算。开关 ``learn_reminded`` 假时，被标的那一段
    不进学习（"出现过几段"少），门禁的结果仍是说对。预测层关着时什么都不标。"""

    d, e = day_of(0), day_of(1)
    worlds = {
        "on": World(tmp_path / "on", weights={"learn_reminded": learn}),
        "off": World(tmp_path / "off", foresight=False, weights={"learn_reminded": learn}),
    }
    try:
        runs = {name: _two_days(world) for name, world in worlds.items()}
        on, off = worlds["on"], worlds["off"]
        assert [on.trained[day].words[WEEKLY].natural_count for day in (d, e)] == [1, 2]
        assert [off.trained[day].words[WEEKLY].natural_count for day in (d, e)] == [2, 3]
        for result in runs["on"]:  # 两晚都用全部历史：标的都是第一天那一次
            report = _weights_report(result)
            assert (report["reminded"], report["said"]) == (1, {"unreadable": 0, "failed_days": 0})
        assert all({"reminded", "said"}.isdisjoint(_weights_report(result)) for result in runs["off"])
        first, second = _said_segment(on.record(d)), _said_segment(on.record(e))
        assert (first.answer.value, first.result.value, first.counted) == ("做了", "说对", True)
        assert (second.answer.value, second.result.value, second.counted) == ("做了", "不算", False)
        assert not [item for item in off.record(d).segments if item.said]  # 关着：提醒表一步不读流水
        table_on, table_off = on.trained[d].words[WEEKLY], off.trained[d].words[WEEKLY]
        seen_on = sum(seen for seen, _ in table_on.presence.values())
        seen_off = sum(seen for seen, _ in table_off.presence.values())
        if learn:
            assert dataclasses.replace(table_on, natural_count=0) == dataclasses.replace(table_off, natural_count=0)
        else:
            assert seen_on < seen_off  # 被标的那一段答案"不知道"、不学
    finally:
        for world in worlds.values():
            world.close()


def test_claimed_without_ask_writes_no_said_and_never_pollutes_night_gate(world: World) -> None:
    """裁定 133：宿主只领走（``claim``）但转写从未实证问出（无 ``ask``），不写 ``SaidLine``，夜间门禁不判「说了/说错」、
    不累加连错静默，权重表也不标 ``reminded``；超 24 小时补证窗后清扫才记 ``expired``。"""

    import json

    from habitus.runtime.foresight_feedback import RETENTION, FeedbackLog

    # 连续两天都只领未问、且他当天也没做写周报：若被误当「说了」会在第 2 晚连错 2 次进静默
    for index in range(2):
        d = day_of(index)
        if index:
            world.night(d)
        world.turn(d, "8:30", "9:00", OTHER)
        assert [row["request_id"] for row in world.site.rows()] == [request_id(d)]
        assert [item.request_id for item in world.claim(d, "9:05:03")] == [request_id(d)]
        assert world.site.said(d) == []  # 只领未问绝不写 SaidLine
        result = world.night(d + timedelta(days=1))
        record = world.record(d)
        segment = _first(record)
        assert (segment.said, segment.bucket.value, segment.result.value) == (False, "提醒没说", "不算")
        assert record.table.gate_of(WEEKLY) == WordGate(Mode.REMIND, 0, 0)  # 绝不累错进静默
        assert _weights_report(result)["reminded"] == 0
        assert world.said_report(result) == {
            "unplaced": 0,
            "mismatched": 0,
            "after_start": 0,
            "shifted": 0,
            "unreadable": 0,
            "failed_days": 0,
            "no_table": 0,
        }

    # 第 3 天：只领未问但之后他自己做了写周报 → 自然完成，不标 reminded
    d2 = day_of(2)
    world.turn(d2, "8:30", "9:00", OTHER)
    assert [item.request_id for item in world.claim(d2, "9:05:03")] == [request_id(d2)]
    world.turn(d2, "10:00", "10:30", WEEKLY)
    res2 = world.night(day_of(3))
    assert world.site.said(d2) == []
    assert _first(world.record(d2)).said is False
    assert _weights_report(res2)["reminded"] == 0

    # 过了第 1 天的 deadline + 24h 补证窗，清扫写出 expired 审计事件
    d0 = day_of(0)
    world.site.outlet.sweep(at(d0 + timedelta(days=1), "0:00") + RETENTION)
    fb_path = FeedbackLog(world.config.foresight_root / "session", lane="session").path(d0)
    events = [json.loads(line) for line in fb_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(ev["event"] == "expired" and ev["request_id"] == request_id(d0) for ev in events)
