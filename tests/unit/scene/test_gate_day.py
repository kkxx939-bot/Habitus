"""一天怎么算（裁定 128）：切段 → 事实 → 门禁的晚上算 → 一天的记录；"说了"对不上的两个数；报告里的数（含 loss）。

造的一天：A 8:00–8:30、B 9:00、C 9:30、w 10:00、D 11:00。表里 w 看到"今天做过 B"才有把握（0.731），别的时候 0.5；
v 一直 0.119。w 第 1 段 8:00–10:00 做了，时刻 8:00 / 8:30（0.5）、9:00 / 9:30（0.731）；第 2 段 10:00–11:00 没做，时刻 10:00 /
11:00（0.5）。v 一段 8:00–11:00 没做。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, timedelta

import pytest

from habitus.scene.weights import Answer, WeightsError
from habitus.scene.weights.gate import settle_gate_day
from habitus.scene.weights.gate_day import (
    BUCKET_CODES,
    RESULT_CODES,
    GateDay,
    GateEntry,
    SettledDay,
    settle_day,
    tally,
)
from habitus.scene.weights.gate_facts import gate_facts_of_day
from habitus.scene.weights.gate_model import (
    Bucket,
    GateRules,
    GateTable,
    Mode,
    Result,
    SaidFeedback,
    SaidMoment,
    WordGate,
    starting_table,
)
from tests.unit.scene.gate_fixtures import rules
from tests.unit.scene.test_gate_facts import CALENDAR, CONFIG, D0, D1, LANE, E, T, cut_of, entry, table

W = entry("w", weights={("今天做过", "B"): 1.0})
V = entry("v", bias=-2.0)
WEIGHTS = table(W, V)
EVENTS = [E("A", "8:00", "8:30"), E("B", "9:00"), E("C", "9:30"), E("w", "10:00"), E("D", "11:00")]
HIGH = 1.0 / (1.0 + math.exp(-1.0))
FINAL = rules()


def settle(
    last_night: GateTable | None = None,
    said: Mapping[str, Sequence[SaidMoment]] | None = None,
    *,
    gate_rules: GateRules = FINAL,
    previous: date | None = None,
) -> SettledDay:
    night = last_night if last_night is not None else starting_table(gate_rules)
    return settle_day(WEIGHTS, EVENTS, CALENDAR, (), CONFIG, gate_rules, night, previous, said or {})


def _entry(day: SettledDay, word: str, number: int) -> GateEntry:
    (found,) = [item for item in day.record.segments if (item.word, item.number) == (word, number)]
    return found


# ── 记录的每一栏 ─────────────────────────────────────────────────────


def test_each_column_of_the_record_matches_the_account_and_the_facts() -> None:
    last_night = GateTable(target=0.2, line=0.6, words={"v": WordGate(Mode.SILENT, 2, 0)})
    day = settle(last_night, previous=D0 - timedelta(days=3))
    record = day.record
    assert (record.lane, record.day, record.table_through) == (LANE, D1, D0)
    assert record.previous == D0 - timedelta(days=3)
    assert record.line == 0.6
    facts = gate_facts_of_day(WEIGHTS, cut_of(WEIGHTS, EVENTS), {})
    night = settle_gate_day(FINAL, last_night, facts.segments)
    assert record.table == night.table
    assert [(item.word, item.number) for item in record.segments] == [("v", 1), ("w", 1), ("w", 2)]
    for item, fact, account in zip(record.segments, facts.segments, night.accounts, strict=True):
        assert (item.word, item.number) == (fact.word, fact.number) == (account.word, account.number)
        assert (item.opened_at, item.ended_at, item.answer, item.said) == (
            fact.opened_at,
            fact.ended_at,
            fact.answer,
            fact.said,
        )
        assert (item.bucket, item.counted, item.result, item.before) == (
            account.bucket,
            account.counted,
            account.result,
            account.before,
        )
        assert (item.reached_at, item.confidence) == (account.reached_at, account.confidence)
    assert facts.unlisted > 0
    assert (day.unlisted, day.unplaced, day.mismatched) == (facts.unlisted, 0, 0)


def test_reached_at_is_the_first_moment_at_or_above_last_nights_line() -> None:
    day = settle(GateTable(target=0.2, line=0.6))
    first = _entry(day, "w", 1)
    assert (first.reached_at, first.confidence, first.before) == (T("9:00"), pytest.approx(HIGH), True)
    assert first.answer is Answer.DONE and first.bucket is Bucket.NOT_TAKEN and first.counted
    for word, number in (("w", 2), ("v", 1)):
        missed = _entry(day, word, number)
        assert (missed.reached_at, missed.confidence, missed.before) == (None, None, None)
        assert missed.bucket is Bucket.BELOW_LINE


def test_a_confidence_equal_to_the_line_reaches_it() -> None:
    day = settle(GateTable(target=0.2, line=0.5))
    assert (_entry(day, "w", 1).reached_at, _entry(day, "w", 1).confidence) == (T("8:00"), 0.5)
    second = _entry(day, "w", 2)
    assert (second.reached_at, second.confidence, second.before) == (T("10:00"), 0.5, False)


def test_the_line_of_the_record_is_last_nights_and_the_table_is_tonights() -> None:
    last_night = GateTable(target=0.2, line=0.6)
    day = settle(last_night)
    assert day.record.line == 0.6
    assert day.record.previous is None
    # w 第 1 段做了、进线：0.6 − 0.02 × 0.2
    assert day.record.table.line == 0.6 + 0.02 * (0.0 - 0.2)
    assert day.record.table.target == 0.2


def test_an_empty_day_writes_an_empty_record_and_keeps_the_table() -> None:
    last_night = GateTable(target=0.2, line=0.62, words={"w": WordGate(Mode.SILENT, 2, 1)})
    day = settle_day(WEIGHTS, [], CALENDAR, (), CONFIG, rules(target=0.25), last_night, D0, {})
    assert day.record.segments == ()
    assert (day.record.line, day.record.table.line, day.record.table.target) == (0.62, 0.62, 0.25)
    assert day.record.table.words == last_night.words


# ── "说了"对不上 ─────────────────────────────────────────────────────


def test_a_said_segment_that_the_rules_would_also_say_is_not_mismatched() -> None:
    day = settle(GateTable(target=0.2, line=0.6), {"w": [(T("9:30"), T("9:30"))]})
    assert _entry(day, "w", 1).said and _entry(day, "w", 1).bucket is Bucket.SAID
    assert (day.unplaced, day.mismatched) == (0, 0)


def test_said_while_silent_in_the_morning_is_mismatched() -> None:
    last_night = GateTable(target=0.2, line=0.6, words={"w": WordGate(Mode.SILENT, 2, 0)})
    day = settle(last_night, {"w": [(T("9:30"), T("9:30"))]})
    assert _entry(day, "w", 1).result is Result.RIGHT
    assert (day.unplaced, day.mismatched) == (0, 1)


def test_said_without_reaching_the_line_is_mismatched() -> None:
    day = settle(GateTable(target=0.2, line=0.6), {"v": [(T("9:30"), T("9:30"))]})
    assert _entry(day, "v", 1).said
    assert (day.unplaced, day.mismatched) == (0, 1)


def test_the_same_word_said_in_two_segments_is_mismatched_past_the_daily_limit() -> None:
    said = {"w": [(T("9:30"), T("9:30")), (T("10:30"), T("10:30"))]}
    line = GateTable(target=0.2, line=0.5)
    limited = settle(line, said)
    assert [_entry(limited, "w", k).said for k in (1, 2)] == [True, True]
    assert (limited.unplaced, limited.mismatched) == (0, 1)
    unlimited = settle(line, said, gate_rules=rules(daily_limit=None))
    assert (unlimited.unplaced, unlimited.mismatched) == (0, 0)


def test_unplaced_said_moments_are_counted_not_attached() -> None:
    day = settle(
        GateTable(target=0.2, line=0.6),
        {"w": [(T("7:00"), T("7:00")), (T("9:30"), T("9:30")), (T("9:40"), T("9:40"))], "z": [(T("9:00"), T("9:00"))]},
    )
    assert [item.said for item in day.record.segments] == [False, True, False]
    assert (day.unplaced, day.mismatched) == (3, 0)


def test_taken_after_he_started_is_counted_as_after_start_and_leaves_line_and_state() -> None:
    """w 第 1 段 10:00 他开始做；10:00 取走（不早于结束）→ 说了、不算、不进线、不动状态、占一次；``after_start`` 1。"""

    last_night = GateTable(target=0.2, line=0.6, words={"w": WordGate(Mode.REMIND, 1, 0)})
    day = settle(last_night, {"w": [(T("9:00"), T("10:00"))]})
    first = _entry(day, "w", 1)
    assert (first.said, first.answer, first.bucket, first.result, first.counted) == (
        True,
        Answer.DONE,
        Bucket.SAID,
        Result.UNCOUNTED,
        False,
    )
    assert day.record.table.line == 0.6 and day.record.table.words["w"] == WordGate(Mode.REMIND, 1, 0)
    assert tally([day])["said"] == {"unplaced": 0, "mismatched": 0, "after_start": 1, "shifted": 0}


def test_taken_before_he_started_is_right_and_not_after_start() -> None:
    last_night = GateTable(target=0.2, line=0.6, words={"w": WordGate(Mode.REMIND, 1, 0)})
    day = settle(last_night, {"w": [(T("9:00"), T("9:59"))]})
    assert (_entry(day, "w", 1).result, _entry(day, "w", 1).counted) == (Result.RIGHT, True)
    assert day.record.table.words["w"] == WordGate(Mode.REMIND, 0, 0)
    assert tally([day])["said"]["after_start"] == 0


def test_silent_in_the_morning_said_after_he_started_takes_the_slot_only() -> None:
    """线 0.5：w 第 2 段 10:00 也到线，照第 4 关挡住、不进线。"""

    last_night = GateTable(target=0.2, line=0.5, words={"w": WordGate(Mode.SILENT, 2, 1)})
    day = settle(last_night, {"w": [(T("9:00"), T("10:30"))]})
    assert (_entry(day, "w", 1).bucket, _entry(day, "w", 1).result) == (Bucket.SAID, Result.UNCOUNTED)
    assert (_entry(day, "w", 2).bucket, _entry(day, "w", 2).counted) == (Bucket.DAILY_LIMIT, False)
    assert day.record.table.words["w"] == WordGate(Mode.SILENT, 2, 1) and day.record.table.line == 0.5
    assert (day.mismatched, tally([day])["said"]["after_start"]) == (1, 1)


def test_shifted_counts_said_segments_whose_reach_moment_differs_from_tonights() -> None:
    """按 0.6 的线 w 第 1 段晚上 9:00 到线：流水记 9:00 不算挪了、记 9:30 算；v 晚上没到线也算；挂不上的不算。"""

    line = GateTable(target=0.2, line=0.6)
    same = settle(line, {"w": [(T("9:00"), T("9:05"))]})
    assert (same.shifted, tally([same])["said"]["shifted"]) == (0, 0)
    moved = settle(line, {"w": [(T("9:30"), T("9:35"))]})
    assert (moved.shifted, tally([moved])["said"]["shifted"]) == (1, 1)
    never = settle(line, {"v": [(T("9:30"), T("9:35"))], "w": [(T("7:00"), T("7:05"))]})
    assert (never.shifted, never.unplaced) == (1, 1)
    assert settle(line).shifted == 0


# ── 值对象 ───────────────────────────────────────────────────────────


def _item(word: str = "w", number: int = 1, **changes: object) -> GateEntry:
    values: dict[str, object] = {
        "word": word,
        "number": number,
        "opened_at": T("8:00"),
        "ended_at": T("10:00"),
        "answer": Answer.DONE,
        "said": False,
        "bucket": Bucket.NOT_TAKEN,
        "counted": True,
        "result": Result.UNCOUNTED,
        "reached_at": T("9:00"),
        "confidence": 0.9,
        "before": True,
    }
    values.update(changes)
    return GateEntry(**values)  # type: ignore[arg-type]


def _day(segments: Sequence[GateEntry], *, day: date = D1, line: float = 0.6, target: float = 0.2) -> GateDay:
    return GateDay(
        lane=LANE,
        day=day,
        table_through=day - timedelta(days=1),
        previous=None,
        line=line,
        segments=tuple(segments),
        table=GateTable(target=target, line=line),
    )


def test_a_record_needs_a_table_that_ends_before_its_day() -> None:
    with pytest.raises(WeightsError):
        GateDay(LANE, D1, D1, None, 0.6, (), GateTable(target=0.2, line=0.6))


def test_a_record_holds_its_segments_once_in_word_and_number_order() -> None:
    with pytest.raises(WeightsError):
        _day([_item("w", 2), _item("w", 1)])
    with pytest.raises(WeightsError):
        _day([_item("w", 1), _item("w", 1)])
    assert _day([_item("v", 3), _item("w", 1), _item("w", 2)]).segments[0].word == "v"


# ── 报告里的数 ───────────────────────────────────────────────────────


def _settled(
    record: GateDay, unlisted: int = 0, unplaced: int = 0, mismatched: int = 0, shifted: int = 0
) -> SettledDay:
    return SettledDay(record=record, unlisted=unlisted, unplaced=unplaced, mismatched=mismatched, shifted=shifted)


def test_the_codes_cover_every_bucket_and_result() -> None:
    assert set(BUCKET_CODES) == set(Bucket) and len(set(BUCKET_CODES.values())) == len(Bucket)
    assert set(RESULT_CODES) == set(Result) and len(set(RESULT_CODES.values())) == len(Result)
    assert set(BUCKET_CODES.values()) == {
        "never_open",
        "said",
        "too_few",
        "below_line",
        "daily_limit",
        "not_taken",
        "silent",
        "after_resume",
    }
    assert set(RESULT_CODES.values()) == {"right", "wrong", "predicted", "mispredicted", "uncounted"}


def test_tally_adds_up_every_number() -> None:
    first = _day(
        [
            _item("a", 1, said=True, bucket=Bucket.SAID, result=Result.RIGHT, confidence=0.9),
            _item(
                "a", 2, answer=Answer.NOT_DONE, said=True, bucket=Bucket.SAID, result=Result.WRONG, confidence=0.99999
            ),
            _item("b", 1, confidence=0.00001),
            _item("c", 1, answer=Answer.UNKNOWN, counted=False, confidence=0.8),
            _item("d", 1, ended_at=T("8:00"), bucket=Bucket.NEVER_OPEN, counted=False, result=None, confidence=0.8),
            _item("e", 1, bucket=Bucket.BELOW_LINE, counted=False, result=None, reached_at=None, confidence=None),
            _item("f", 1, answer=Answer.NOT_DONE, bucket=Bucket.SILENT, result=Result.MISPREDICTED, confidence=0.7),
            _item(
                "g",
                1,
                said=True,
                bucket=Bucket.SAID,
                counted=False,
                result=Result.UNCOUNTED,
                confidence=0.7,
                said_after_start=True,
            ),
            _item(
                "g",
                2,
                said=True,
                bucket=Bucket.SAID,
                counted=False,
                result=Result.UNCOUNTED,
                confidence=0.7,
                said_after_start=False,
            ),
            _item("h", 1, answer=Answer.UNKNOWN, said=True, bucket=Bucket.SAID, counted=False, result=Result.UNCOUNTED),
        ],
        day=D1,
    )
    second = _day(
        [_item("a", 1, bucket=Bucket.TOO_FEW, counted=False, result=None, reached_at=None, confidence=None)],
        day=D1 + timedelta(days=1),
        line=0.62,
        target=0.25,
    )
    found = tally([_settled(first, 3, 1, 2, 1), _settled(second, 4, 0, 1, 2)])
    assert found["unlisted_segments"] == 7
    assert found["said"] == {"unplaced": 1, "mismatched": 3, "after_start": 1, "shifted": 3}
    assert found["segments"] == {
        "never_open": 1,
        "said": 5,
        "too_few": 1,
        "below_line": 1,
        "daily_limit": 0,
        "not_taken": 2,
        "silent": 1,
        "after_resume": 0,
    }
    assert found["results"] == {"right": 1, "wrong": 1, "predicted": 0, "mispredicted": 1, "uncounted": 5}
    assert (found["line"], found["target"]) == (0.62, 0.25)
    # 有 loss 的：a1 做了 0.9、a2 没做 0.99999→夹到 0.9999、b1 做了 0.00001→夹到 0.0001、f1 没做 0.7、g1 做了 0.7、g2 做了 0.7；
    # c1、h1 不知道没有、d1 一开段就结束不算、e1 没到线没有
    expected = -math.log(0.9) - math.log(1 - 0.9999) - math.log(0.0001) - math.log(1 - 0.7) - 2 * math.log(0.7)
    assert found["loss_segments"] == 6
    assert found["loss_sum"] == pytest.approx(expected, abs=1e-12)


def test_tally_of_no_days_has_no_line() -> None:
    found = tally([])
    assert (found["line"], found["target"], found["loss_segments"], found["loss_sum"]) == (None, None, 0, 0.0)
    assert found["said"] == {"unplaced": 0, "mismatched": 0, "after_start": 0, "shifted": 0}
    assert found["segments"]["said"] == 0 and found["results"]["right"] == 0


def test_tally_reports_the_line_of_the_last_day_by_date() -> None:
    early = _day([], day=D1, line=0.7)
    late = _day([], day=D1 + timedelta(days=2), line=0.58, target=0.15)
    assert (tally([_settled(late), _settled(early)])["line"], tally([_settled(early), _settled(late)])["target"]) == (
        0.58,
        0.15,
    )


def test_tally_of_the_built_day_matches_its_record() -> None:
    day = settle(GateTable(target=0.2, line=0.6), {"w": [(T("9:30"), T("9:30"))]})
    found = tally([day])
    assert found["segments"]["said"] == 1 and found["segments"]["below_line"] == 2
    assert found["results"]["right"] == 1
    assert found["loss_segments"] == 1
    assert found["loss_sum"] == pytest.approx(-math.log(HIGH), abs=1e-12)
    assert found["line"] == day.record.table.line


def test_settle_day_decouples_explicit_feedback_and_collision_counting() -> None:
    """P7a 经 ``settle_day``：``负``+DONE 推高线；``已做``+DONE 不算撞车且不动线；真撞车显式计 ``after_start=1``。"""

    last_night = GateTable(target=0.2, line=0.6, words={"w": WordGate(Mode.REMIND, 1, 0)})
    rejected = settle_day(
        WEIGHTS,
        EVENTS,
        CALENDAR,
        (),
        CONFIG,
        FINAL,
        last_night,
        None,
        {"w": [(T("9:00"), T("9:05"))]},
        feedback={"w": [(SaidFeedback("负", "option", T("9:10")),)]},
    )
    first = _entry(rejected, "w", 1)
    assert (first.answer, first.result, first.counted, first.said_after_start) == (
        Answer.DONE,
        Result.WRONG,
        True,
        False,
    )
    assert rejected.record.table.line == pytest.approx(0.6 + 0.02 * (1.0 - 0.2))
    assert rejected.record.table.words["w"] == WordGate(Mode.SILENT, 2, 0)
    assert tally([rejected])["said"]["after_start"] == 0

    already = settle_day(
        WEIGHTS,
        EVENTS,
        CALENDAR,
        (),
        CONFIG,
        FINAL,
        last_night,
        None,
        {"w": [(T("9:00"), T("9:05"))]},
        feedback={"w": [(SaidFeedback("已做", "option", T("9:10")),)]},
    )
    first = _entry(already, "w", 1)
    assert (first.answer, first.result, first.counted, first.said_after_start) == (
        Answer.DONE,
        Result.UNCOUNTED,
        False,
        False,
    )
    assert already.record.table.line == 0.6 and already.record.table.words["w"] == WordGate(Mode.REMIND, 1, 0)
    assert tally([already])["said"]["after_start"] == 0
