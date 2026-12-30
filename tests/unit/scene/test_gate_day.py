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


def test_each_column_of_the_record_matches_the_account_and_the_facts() -> None:
    until = D1 + timedelta(days=5)
    last_night = GateTable(target=0.2, line=0.7, words={"v": WordGate(offset=0.08, muted_until=until)})
    day = settle(last_night, previous=D0 - timedelta(days=3))
    record = day.record
    assert (record.lane, record.day, record.table_through) == (LANE, D1, D0)
    assert record.previous == D0 - timedelta(days=3)
    assert record.line == 0.7
    facts = gate_facts_of_day(WEIGHTS, cut_of(WEIGHTS, EVENTS), {})
    night = settle_gate_day(FINAL, last_night, facts.segments, day=D1)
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


def test_reached_at_is_the_first_moment_at_or_above_word_effective_threshold() -> None:
    day = settle(GateTable(target=0.2, line=0.7))
    first = _entry(day, "w", 1)
    assert (first.reached_at, first.confidence, first.before) == (T("9:00"), pytest.approx(HIGH), True)
    assert first.answer is Answer.DONE and first.bucket is Bucket.NOT_TAKEN and not first.counted
    elevated = settle(GateTable(target=0.2, line=0.7, words={"w": WordGate(offset=0.08)}))
    assert _entry(elevated, "w", 1).bucket is Bucket.BELOW_LINE
    assert elevated.record.table.gate_of("w") == WordGate(0.0, None)


def test_an_empty_day_writes_an_empty_record_and_keeps_active_word_states() -> None:
    until = D1 + timedelta(days=3)
    last_night = GateTable(target=0.2, line=0.7, words={"w": WordGate(offset=0.16, muted_until=until)})
    day = settle_day(WEIGHTS, [], CALENDAR, (), CONFIG, rules(target=0.25), last_night, D0, {})
    assert day.record.segments == ()
    assert (day.record.line, day.record.table.line, day.record.table.target) == (0.7, 0.65, 0.25)
    assert day.record.table.words == last_night.words


def test_said_mismatches_and_unplaced_and_after_start_and_shifted() -> None:
    ok = settle(GateTable(target=0.2, line=0.7), {"w": [(T("9:00"), T("9:05"))]})
    assert (_entry(ok, "w", 1).result, ok.unplaced, ok.mismatched, ok.shifted) == (Result.RIGHT, 0, 0, 0)

    muted = GateTable(target=0.2, line=0.7, words={"w": WordGate(muted_until=D1 + timedelta(days=2))})
    m = settle(muted, {"w": [(T("9:00"), T("9:05"))]})
    assert (_entry(m, "w", 1).result, m.mismatched) == (Result.RIGHT, 1)

    low = settle(GateTable(target=0.2, line=0.7), {"v": [(T("9:30"), T("9:35"))], "w": [(T("7:00"), T("7:05"))]})
    assert (low.unplaced, low.mismatched, low.shifted) == (1, 1, 1)

    moved = settle(GateTable(target=0.2, line=0.7), {"w": [(T("9:30"), T("9:35"))]})
    assert (moved.shifted, tally([moved])["said"]["shifted"]) == (1, 1)

    coll = settle(GateTable(target=0.2, line=0.7, words={"w": WordGate(offset=0.08)}), {"w": [(T("9:00"), T("10:00"))]})
    assert (_entry(coll, "w", 1).result, _entry(coll, "w", 1).counted, tally([coll])["said"]["after_start"]) == (
        Result.UNCOUNTED,
        False,
        1,
    )
    assert coll.record.table.gate_of("w") == WordGate(offset=0.08)


def _item(word: str = "w", number: int = 1, **changes: object) -> GateEntry:
    values: dict[str, object] = {
        "word": word,
        "number": number,
        "opened_at": T("8:00"),
        "ended_at": T("10:00"),
        "answer": Answer.DONE,
        "said": False,
        "bucket": Bucket.NOT_TAKEN,
        "counted": False,
        "result": Result.UNCOUNTED,
        "reached_at": T("9:00"),
        "confidence": 0.9,
        "before": True,
    }
    values.update(changes)
    return GateEntry(**values)  # type: ignore[arg-type]


def _day(segments: Sequence[GateEntry], *, day: date = D1, line: float = 0.7, target: float = 0.2) -> GateDay:
    return GateDay(
        lane=LANE,
        day=day,
        table_through=day - timedelta(days=1),
        previous=None,
        line=line,
        segments=tuple(segments),
        table=GateTable(target=target, line=line),
    )


def test_record_invariants_and_codes() -> None:
    with pytest.raises(WeightsError):
        GateDay(LANE, D1, D1, None, 0.7, (), GateTable(target=0.2, line=0.7))
    with pytest.raises(WeightsError):
        GateDay(LANE, D1, D1 - timedelta(days=1), None, 0.7, (), GateTable(target=0.2, line=0.7), previous_digest="a" * 64)
    with pytest.raises(WeightsError):
        GateDay(
            LANE,
            D1,
            D1 - timedelta(days=1),
            D1 - timedelta(days=1),
            0.7,
            (),
            GateTable(target=0.2, line=0.7),
            previous_digest="bad",
        )
    with pytest.raises(WeightsError):
        GateDay(
            LANE,
            D1,
            D1 - timedelta(days=1),
            D1 - timedelta(days=1),
            0.7,
            (),
            GateTable(target=0.2, line=0.7),
            previous_digest="a" * 64,
            carried_input=GateTable(target=0.2, line=0.7),
        )
    with pytest.raises(WeightsError):
        GateDay(
            LANE,
            D1,
            D1 - timedelta(days=1),
            D1 - timedelta(days=1),
            0.7,
            (),
            GateTable(target=0.2, line=0.7),
            previous_digest="a" * 64,
            carried_input=GateTable(target=0.2, line=0.7),
            bypassed_digest="a" * 64,
        )
    with pytest.raises(WeightsError):
        GateDay(
            LANE,
            D1,
            D1 - timedelta(days=1),
            D1 - timedelta(days=1),
            0.7,
            (),
            GateTable(target=0.2, line=0.7),
            previous_digest="a" * 64,
            carried_input=GateTable(target=0.2, line=0.7),
            bypassed_digest="bad",
        )
    with pytest.raises(WeightsError):
        GateDay(
            LANE,
            D1,
            D1 - timedelta(days=1),
            None,
            0.7,
            (),
            GateTable(target=0.2, line=0.7),
            evidence_counts=(1, 0),
        )
    with pytest.raises(WeightsError):
        GateDay(
            LANE,
            D1,
            D1 - timedelta(days=1),
            None,
            0.7,
            (),
            GateTable(target=0.2, line=0.7),
            said_digest="a" * 64,
            evidence_counts=(0, 0),
        )
    with pytest.raises(WeightsError):
        GateDay(
            LANE,
            D1,
            D1 - timedelta(days=1),
            None,
            0.7,
            (),
            GateTable(target=0.2, line=0.7),
            said_digest="a" * 64,
            evidence_counts=(1, -1),
        )
    with pytest.raises(WeightsError):
        GateDay(
            LANE,
            D1,
            D1 - timedelta(days=1),
            None,
            0.7,
            (),
            GateTable(target=0.2, line=0.7),
            previous_evidence_counts=(1, 0),
        )
    with pytest.raises(WeightsError):
        GateDay(
            LANE,
            D1,
            D1 - timedelta(days=1),
            D1 - timedelta(days=1),
            0.7,
            (),
            GateTable(target=0.2, line=0.7),
            previous_digest="a" * 64,
            previous_evidence_counts=(0, 1),
        )
    with pytest.raises(WeightsError):
        _day([_item("w", 2), _item("w", 1)])
    assert set(BUCKET_CODES) == set(Bucket) and set(RESULT_CODES) == set(Result)
    assert set(BUCKET_CODES.values()) == {
        "never_open",
        "said",
        "too_few",
        "below_line",
        "daily_limit",
        "not_taken",
        "silent",
    }
    assert set(RESULT_CODES.values()) == {"right", "wrong", "uncounted"}


def test_tally_adds_up_every_number() -> None:
    first = _day(
        [
            _item("a", 1, said=True, bucket=Bucket.SAID, counted=True, result=Result.RIGHT, confidence=0.9),
            _item(
                "a",
                2,
                answer=Answer.NOT_DONE,
                said=True,
                bucket=Bucket.SAID,
                counted=True,
                result=Result.WRONG,
                confidence=0.99999,
            ),
            _item("b", 1, confidence=0.00001),
            _item("c", 1, answer=Answer.UNKNOWN, confidence=0.8),
            _item("d", 1, ended_at=T("8:00"), bucket=Bucket.NEVER_OPEN, result=None, confidence=0.8),
            _item("e", 1, bucket=Bucket.BELOW_LINE, result=None, reached_at=None, confidence=None),
            _item("f", 1, answer=Answer.NOT_DONE, bucket=Bucket.SILENT, result=Result.UNCOUNTED, confidence=0.8),
            _item(
                "g",
                1,
                said=True,
                bucket=Bucket.SAID,
                result=Result.UNCOUNTED,
                confidence=0.7,
                said_after_start=True,
            ),
            _item("h", 1, answer=Answer.UNKNOWN, said=True, bucket=Bucket.SAID, result=Result.UNCOUNTED),
        ],
        day=D1,
    )
    second = _day(
        [_item("a", 1, bucket=Bucket.TOO_FEW, result=None, reached_at=None, confidence=None)],
        day=D1 + timedelta(days=1),
        line=0.65,
        target=0.25,
    )
    found = tally(
        [
            SettledDay(first, 3, 1, 2, 1),
            SettledDay(second, 4, 0, 1, 2),
        ]
    )
    assert found["unlisted_segments"] == 7
    assert found["said"] == {"unplaced": 1, "mismatched": 3, "after_start": 1, "shifted": 3}
    assert found["segments"] == {
        "never_open": 1,
        "said": 4,
        "too_few": 1,
        "below_line": 1,
        "daily_limit": 0,
        "not_taken": 2,
        "silent": 1,
    }
    assert found["results"] == {"right": 1, "wrong": 1, "uncounted": 5}
    assert (found["line"], found["target"]) == (0.65, 0.25)
    expected = -math.log(0.9) - math.log(1 - 0.9999) - math.log(0.0001) - math.log(1 - 0.8) - math.log(0.7)
    assert found["loss_segments"] == 5
    assert found["loss_sum"] == pytest.approx(expected, abs=1e-12)
    assert tally([])["line"] is None


def test_settle_day_decouples_explicit_feedback_and_collision_counting() -> None:
    last_night = GateTable(target=0.2, line=0.7, words={"w": WordGate(offset=0.08)})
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
    assert rejected.record.table.gate_of("w") == WordGate(offset=0.16, muted_until=D1 + timedelta(days=7))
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
    assert already.record.table.gate_of("w") == WordGate(offset=0.08, muted_until=None)
    assert tally([already])["said"]["after_start"] == 0


def test_zero_length_final_segment_preserves_explicit_reject_feedback() -> None:
    w_high = entry("w", bias=1.0)
    tbl = table(w_high)
    only_w = [E("w", "8:00", "8:05")]
    settled = settle_day(
        tbl,
        only_w,
        CALENDAR,
        (),
        CONFIG,
        FINAL,
        starting_table(FINAL),
        None,
        {"w": [(T("8:05"), T("8:25"))]},
        feedback={"w": [(SaidFeedback("负", "option", T("8:26")),)]},
    )
    seg2 = _entry(settled, "w", 2)
    assert (seg2.bucket, settled.unplaced) == (Bucket.NEVER_OPEN, 1)
    assert settled.record.table.gate_of("w") == WordGate(offset=0.08, muted_until=D1 + timedelta(days=7))


def test_daily_limit_mismatched_and_tally_picks_latest_day_regardless_of_input_order() -> None:
    w_always = entry("w", bias=1.0)
    two_segs = [E("A", "8:00"), E("w", "9:00"), E("B", "10:00")]
    res = settle_day(
        table(w_always),
        two_segs,
        CALENDAR,
        (),
        CONFIG,
        FINAL,
        starting_table(FINAL),
        None,
        {"w": [(T("8:00"), T("8:05")), (T("9:00"), T("9:05"))]},
    )
    assert res.mismatched == 1 and res.unplaced == 0

    early = SettledDay(_day([], day=D1, line=0.70, target=0.20), 0, 0, 0, 0)
    late = SettledDay(_day([], day=D1 + timedelta(days=2), line=0.75, target=0.15), 0, 0, 0, 0)
    mid = SettledDay(_day([], day=D1 + timedelta(days=1), line=0.65, target=0.25), 0, 0, 0, 0)
    summary = tally([late, early, mid])
    assert (summary["line"], summary["target"]) == (0.75, 0.15)
