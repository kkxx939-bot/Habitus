"""门禁（裁定 127）：白天判一段还开着的段能不能说，晚上拿当天每一段的事实记账、走每件事的状态、一起挪线。

造的小例子：开段 = 第一个时刻 = 100·段号 秒，第 k 个时刻再加 k 秒；结束默认是最后一个时刻之后 1 秒。没特别写的规矩是定稿的
（门槛 5、目标 0.20、起步 0.55、0.50–0.95、步子 0.02、连错 2、连对 2、一件事一天最多说 1 次）；"一段一次" = 一天不限次数。
离线一天 = 白天逐段判，判为"说"就当立刻被取走；晚上算账（``gate_fixtures.replay_day``）。
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
from typing import Any

import pytest

from habitus.scene.weights import WeightsError
from habitus.scene.weights.gate import judge_open_segment, settle_gate_day
from habitus.scene.weights.gate_model import (
    Bucket,
    GateTable,
    Result,
    SaidFeedback,
    Verdict,
    WordGate,
    resolve_feedback,
    starting_table,
)
from tests.unit.scene.gate_fixtures import (
    DONE,
    NOT_DONE,
    REMIND,
    SILENT,
    UNKNOWN,
    D,
    E,
    F,
    at,
    gate,
    never_open,
    replay,
    replay_day,
    replay_day_by_key,
    rules,
    seg,
    table,
    table_from_plain,
    table_to_plain,
)

FINAL = rules()
EACH = rules(daily_limit=None)


def _walk(start: WordGate, segments: list[Any], gate_rules: Any = EACH, line: float = 0.55) -> tuple[Any, WordGate]:
    records, tonight = replay_day_by_key(gate_rules, table(line, a=start), segments)
    return records, tonight.words["a"]


def _night(gate_rules: Any, last_night: GateTable, segments: list[Any]) -> tuple[dict[tuple[str, int], Any], GateTable]:
    result = settle_gate_day(gate_rules, last_night, segments)
    return {(item.word, item.number): item for item in result.accounts}, result.table


def _line(start: float, done: list[bool], target: float = 0.20, step: float = 0.02) -> float:
    value = start
    for item in done:
        value = value + step * ((0.0 if item else 1.0) - target)
    return value


# ---- 转移表：早上的状态 × 这一段的结果（晚上走） ----


def test_remind_said_right_clears_misses() -> None:
    records, after = _walk(gate(REMIND, 1), [seg(D, "a", 1, DONE, [0.3, 0.6])])
    item = records["a", 1]
    assert item.verdict is Verdict.SAY
    assert (item.account.said, item.account.result, item.account.before, item.account.counted) == (
        True,
        Result.RIGHT,
        True,
        True,
    )
    assert after == gate(REMIND, 0)


def test_remind_said_wrong_once_stays_remind() -> None:
    records, after = _walk(gate(REMIND), [seg(D, "a", 1, NOT_DONE, [0.6])])
    assert records["a", 1].account.result is Result.WRONG
    assert after == gate(REMIND, 1)


def test_remind_two_wrongs_in_a_row_go_silent_and_keep_misses() -> None:
    _, after = _walk(gate(REMIND, 1), [seg(D, "a", 1, NOT_DONE, [0.6])])
    assert after == gate(SILENT, 2, 0)


def test_remind_wrong_right_wrong_leaves_one_miss() -> None:
    _, after = _walk(gate(REMIND), [seg(D, "a", 1, NOT_DONE, [0.6]), seg(D, "a", 2, DONE, [0.6])])
    assert after == gate(REMIND, 0)
    _, after = _walk(gate(REMIND, 1), [seg(E, "a", 1, DONE, [0.6])])
    _, after = _walk(after, [seg(F, "a", 1, NOT_DONE, [0.6])])
    assert after == gate(REMIND, 1)


def test_remind_reached_at_the_moment_he_starts_is_said_and_right() -> None:
    records, after = _walk(gate(REMIND, 1), [seg(D, "a", 1, DONE, [0.3, 0.6], reach_at=1)])
    item = records["a", 1]
    assert (item.verdict, item.account.result, item.account.before) == (Verdict.SAY, Result.RIGHT, False)
    assert after == gate(REMIND, 0)


def test_silent_one_prediction_right() -> None:
    records, after = _walk(gate(SILENT, 2, 0), [seg(D, "a", 1, DONE, [0.6])])
    item = records["a", 1]
    assert item.verdict is Verdict.SILENT
    assert (item.account.said, item.account.bucket, item.account.result, item.account.counted) == (
        False,
        Bucket.SILENT,
        Result.PREDICTED,
        True,
    )
    assert after == gate(SILENT, 2, 1)


def test_silent_two_predictions_right_resume_and_clear() -> None:
    _, after = _walk(gate(SILENT, 2, 1), [seg(D, "a", 1, DONE, [0.6])])
    assert after == gate(REMIND, 0, 0)


def test_silent_prediction_wrong_restarts_hits() -> None:
    records, after = _walk(gate(SILENT, 2, 1), [seg(D, "a", 1, NOT_DONE, [0.6])])
    assert (records["a", 1].account.result, after) == (Result.MISPREDICTED, gate(SILENT, 2, 0))


def test_silent_reached_when_he_starts_is_uncounted_and_off_the_line() -> None:
    """BUG-17 ②：未说段答案为 DONE 但到线不早于行为开始（``not before``）时，不算且不进线（不拉低 ``line``）。"""

    records, tonight = replay_day_by_key(
        EACH, table(0.55, a=gate(SILENT, 2, 1)), [seg(D, "a", 1, DONE, [0.3, 0.6], reach_at=1)]
    )
    account = records["a", 1].account
    assert (account.result, account.before, account.counted, tonight.words["a"], tonight.line) == (
        Result.UNCOUNTED,
        False,
        False,
        gate(SILENT, 2, 1),
        0.55,
    )


def test_unsaid_done_reached_at_or_after_start_stays_off_the_line_for_all_unsaid_buckets() -> None:
    """BUG-17 ②：``NOT_TAKEN`` / ``SILENT`` / ``AFTER_RESUME`` 三类未说段在 ``DONE`` 且 ``not before`` 时 ``counted=False``；
    ``NOT_DONE`` 照常 ``counted=True`` 推高 ``line``。"""

    # NOT_TAKEN + DONE + not before -> off the line
    accounts, tonight = _night(FINAL, table(0.55), [seg(D, "a", 1, DONE, [0.3, 0.6], reach_at=1, said=False)])
    assert (accounts["a", 1].bucket, accounts["a", 1].before, accounts["a", 1].counted, tonight.line) == (
        Bucket.NOT_TAKEN,
        False,
        False,
        0.55,
    )
    # AFTER_RESUME + DONE + not before -> off the line; NOT_DONE -> on the line
    accounts, tonight = _night(
        EACH,
        table(0.55, a=gate(SILENT, 2, 1)),
        [
            seg(D, "a", 1, DONE, [0.6], said=False),  # resumes -> counted=True (line down)
            seg(D, "a", 2, DONE, [0.3, 0.6], reach_at=1, said=False),  # AFTER_RESUME + not before -> off the line
            seg(D, "a", 3, NOT_DONE, [0.6], said=False),  # AFTER_RESUME + NOT_DONE -> on the line (line up)
        ],
    )
    assert (accounts["a", 2].bucket, accounts["a", 2].before, accounts["a", 2].counted) == (
        Bucket.AFTER_RESUME,
        False,
        False,
    )
    assert (accounts["a", 3].bucket, accounts["a", 3].counted) == (Bucket.AFTER_RESUME, True)
    assert tonight.line == _line(0.55, [True, False])


def test_silent_unknown_answer_is_uncounted_and_off_the_line() -> None:
    records, after = _walk(gate(SILENT, 2, 1), [seg(D, "a", 1, UNKNOWN, [0.6])])
    account = records["a", 1].account
    assert (account.result, account.counted, after) == (Result.UNCOUNTED, False, gate(SILENT, 2, 1))


def test_silent_below_the_line_does_not_count() -> None:
    records, after = _walk(gate(SILENT, 2, 1), [seg(D, "a", 1, NOT_DONE, [0.5])])
    item = records["a", 1]
    assert (item.verdict, item.account.bucket, item.account.result, after) == (
        Verdict.BELOW_LINE,
        Bucket.BELOW_LINE,
        None,
        gate(SILENT, 2, 1),
    )


def test_gate_one_or_two_leave_the_state_alone() -> None:
    records, after = _walk(
        gate(REMIND, 1), [seg(D, "a", 1, NOT_DONE, [0.9], natural=4), seg(D, "a", 2, NOT_DONE, [0.54])]
    )
    assert (records["a", 1].verdict, records["a", 2].verdict, after) == (
        Verdict.TOO_FEW,
        Verdict.BELOW_LINE,
        gate(REMIND, 1),
    )


# ---- 状态只在晚上变 ----


def test_daytime_uses_last_nights_state_whatever_happened_earlier_today() -> None:
    records, tonight = replay_day_by_key(
        EACH, starting_table(EACH), [seg(D, "a", k, NOT_DONE if k < 3 else DONE, [0.6]) for k in (1, 2, 3)]
    )
    assert [records["a", k].verdict for k in (1, 2, 3)] == [Verdict.SAY] * 3
    # 晚上按先后：错 1、错 2 进静默、对 只把连错清零、不恢复。
    assert tonight.words["a"] == gate(SILENT, 0, 0)
    _, tonight = replay_day_by_key(EACH, starting_table(EACH), [seg(D, "a", k, NOT_DONE, [0.6]) for k in (1, 2)])
    assert tonight.words["a"] == gate(SILENT, 2, 0)


def test_silent_resumes_tonight_and_later_segments_that_day_move_the_line_but_their_result_is_uncounted() -> None:
    """静默里连对两次当晚恢复：恢复以后那天的段结果不算（``UNCOUNTED``），进线照上（``counted`` 仍为真）。"""

    last_night = table(a=gate(SILENT, 2, 0))
    segments = [seg(D, "a", 1, DONE, [0.6]), seg(D, "a", 2, DONE, [0.6]), seg(D, "a", 3, NOT_DONE, [0.6])]
    records, tonight = replay_day_by_key(FINAL, last_night, segments)
    assert [records["a", k].verdict for k in (1, 2, 3)] == [Verdict.SILENT] * 3
    assert [records["a", k].account.bucket for k in (1, 2, 3)] == [Bucket.SILENT, Bucket.SILENT, Bucket.AFTER_RESUME]
    assert [records["a", k].account.result for k in (1, 2, 3)] == [Result.PREDICTED, Result.PREDICTED, Result.UNCOUNTED]
    assert [records["a", k].account.counted for k in (1, 2, 3)] == [True, True, True]
    assert tonight.words["a"] == gate(REMIND, 0, 0)
    assert tonight.line == _line(0.55, [True, True, False])


def test_passed_the_gate_but_not_taken_is_uncounted_and_takes_no_slot() -> None:
    accounts, tonight = _night(
        FINAL,
        table(a=gate(REMIND, 1)),
        [seg(D, "a", 1, NOT_DONE, [0.6], said=False), seg(D, "a", 2, NOT_DONE, [0.6], said=True)],
    )
    assert (accounts["a", 1].bucket, accounts["a", 1].result, accounts["a", 1].counted) == (
        Bucket.NOT_TAKEN,
        Result.UNCOUNTED,
        True,
    )
    assert (accounts["a", 2].bucket, accounts["a", 2].result) == (Bucket.SAID, Result.WRONG)
    assert tonight.words["a"] == gate(SILENT, 2, 0)


def test_unsaid_segments_after_a_said_one_hit_the_daily_limit_off_the_line() -> None:
    accounts, tonight = _night(
        FINAL,
        starting_table(FINAL),
        [seg(D, "a", 1, DONE, [0.6], said=True), seg(D, "a", 2, NOT_DONE, [0.6], said=False)],
    )
    assert (accounts["a", 2].bucket, accounts["a", 2].counted, accounts["a", 2].result) == (
        Bucket.DAILY_LIMIT,
        False,
        None,
    )
    assert tonight.words["a"] == gate(REMIND, 0)


def test_said_segments_go_by_the_fact_without_rejudging_the_gate() -> None:
    accounts, tonight = _night(FINAL, starting_table(FINAL), [seg(D, "a", 1, NOT_DONE, [0.3], natural=0, said=True)])
    assert (accounts["a", 1].bucket, accounts["a", 1].result, accounts["a", 1].counted) == (
        Bucket.SAID,
        Result.WRONG,
        True,
    )
    assert tonight.words["a"] == gate(REMIND, 1)


def test_said_with_unknown_answer_takes_a_slot_but_neither_line_nor_state() -> None:
    records, tonight = replay_day_by_key(
        FINAL, table(a=gate(REMIND, 1)), [seg(D, "a", 1, UNKNOWN, [0.9]), seg(D, "a", 2, NOT_DONE, [0.6])]
    )
    first, second = records["a", 1], records["a", 2]
    assert (first.verdict, first.account.said, first.account.result, first.account.counted) == (
        Verdict.SAY,
        True,
        Result.UNCOUNTED,
        False,
    )
    assert (second.verdict, second.account.bucket, second.account.counted) == (
        Verdict.DAILY_LIMIT,
        Bucket.DAILY_LIMIT,
        False,
    )
    assert tonight == table(a=gate(REMIND, 1))


def test_switch_off_nobody_said_line_still_moves_nothing_goes_silent() -> None:
    records, tonight = replay_day_by_key(
        FINAL,
        starting_table(FINAL),
        [seg(D, "a", 1, NOT_DONE, [0.6]), seg(D, "b", 1, DONE, [0.6]), seg(D, "b", 2, NOT_DONE, [0.7])],
        switch=False,
    )
    assert all(item.daytime is None and not item.account.said for item in records.values())
    assert [records[key].account.bucket for key in (("a", 1), ("b", 1), ("b", 2))] == [Bucket.NOT_TAKEN] * 3
    assert tonight.words == {}
    assert tonight.line == _line(0.55, [False, True, False])


# ---- 一天的上限 ----


def test_one_word_reaching_the_line_three_times_in_a_day() -> None:
    segments = [seg(D, "a", k, DONE, [0.6]) for k in (1, 2, 3)]
    records, tonight = replay_day_by_key(FINAL, starting_table(FINAL), segments)
    assert [records["a", k].verdict for k in (1, 2, 3)] == [Verdict.SAY] + [Verdict.DAILY_LIMIT] * 2
    assert [records["a", k].account.counted for k in (1, 2, 3)] == [True, False, False]
    assert tonight.line == 0.55 + 0.02 * (0.0 - 0.20)
    records, tonight = replay_day_by_key(EACH, starting_table(EACH), segments)
    assert [records["a", k].verdict for k in (1, 2, 3)] == [Verdict.SAY] * 3
    assert tonight.line == _line(0.55, [True, True, True])


def test_daily_limit_does_not_apply_while_silent() -> None:
    records, _ = replay_day_by_key(
        FINAL, table(a=gate(SILENT, 2, 0)), [seg(D, "a", 1, NOT_DONE, [0.6]), seg(D, "a", 2, NOT_DONE, [0.6])]
    )
    assert [records["a", k].account.result for k in (1, 2)] == [Result.MISPREDICTED] * 2
    assert [records["a", k].account.counted for k in (1, 2)] == [True, True]


def test_unknown_answer_and_fewer_than_five_is_gate_one() -> None:
    records, _ = replay_day_by_key(FINAL, starting_table(FINAL), [seg(D, "a", 1, UNKNOWN, [0.9], natural=3)])
    assert records["a", 1].verdict is Verdict.TOO_FEW


# ---- 线 ----


def test_steps_at_target_020() -> None:
    _, tonight = replay_day_by_key(FINAL, starting_table(FINAL), [seg(D, "a", 1, NOT_DONE, [0.6])])
    assert tonight.line - 0.55 == pytest.approx(0.016, abs=1e-15)
    _, tonight = replay_day_by_key(FINAL, starting_table(FINAL), [seg(D, "a", 1, DONE, [0.6])])
    assert tonight.line - 0.55 == pytest.approx(-0.004, abs=1e-15)


def test_clamped_exactly_at_the_ceiling() -> None:
    high = rules(start=0.94, daily_limit=None)
    _, tonight = replay_day_by_key(high, starting_table(high), [seg(D, "a", k, NOT_DONE, [0.95]) for k in (1, 2)])
    assert tonight.line == 0.95
    _, tonight = replay_day_by_key(high, tonight, [seg(E, "a", 1, NOT_DONE, [0.96])])
    assert tonight.line == 0.95


def test_clamped_exactly_at_the_floor() -> None:
    low = rules(floor=0.50, start=0.504, daily_limit=None)
    _, tonight = replay_day_by_key(low, starting_table(low), [seg(D, "a", k, DONE, [0.6]) for k in (1, 2)])
    assert tonight.line == 0.50


def test_clamped_once_after_the_whole_night_not_per_segment() -> None:
    high = rules(start=0.95, daily_limit=None)
    segments = [seg(D, "a", 1, NOT_DONE, [0.96])] + [seg(D, "b", k, DONE, [0.96]) for k in (1, 2, 3, 4, 5)]
    _, tonight = replay_day_by_key(high, starting_table(high), segments)
    assert tonight.line == _line(0.95, [False] + [True] * 5)  # 每段夹会是 0.93
    assert tonight.line == pytest.approx(0.946, abs=1e-12)


def test_the_line_adds_segment_by_segment_in_word_and_number_order() -> None:
    """线按（词，段号）的先后一段一段加：起步 0.468、目标 0.20，a 没做、b 没做、c 做了，一路是 0.484、0.5、0.496，
    都在 [0.40, 0.95] 里不会被夹。按这个次序加出 0.496；倒过来加、先加做了的再加没做的，都是 0.49600000000000005
    （线跨过 0.5 时浮点的进位不同）。"""

    low = rules(floor=0.40, start=0.468, daily_limit=None)
    segments = [seg(D, "c", 1, DONE, [0.6]), seg(D, "b", 1, NOT_DONE, [0.6]), seg(D, "a", 1, NOT_DONE, [0.6])]
    records, tonight = replay_day_by_key(low, starting_table(low), segments)
    assert [records[word, 1].account.counted for word in "abc"] == [True, True, True]
    assert tonight.line == 0.496
    assert _line(0.468, [True, False, False]) == 0.49600000000000005  # 例子真能分出次序


def test_daytime_uses_the_line_fixed_for_the_day() -> None:
    segments = [seg(D, "a", 1, NOT_DONE, [0.56]), seg(D, "b", 1, NOT_DONE, [0.56])]
    records, tonight = replay_day_by_key(FINAL, starting_table(FINAL), segments)
    assert (records["a", 1].verdict, records["b", 1].verdict) == (Verdict.SAY, Verdict.SAY)
    records, _ = replay_day_by_key(FINAL, tonight, [seg(E, "a", 1, NOT_DONE, [0.56])])
    assert records["a", 1].verdict is Verdict.BELOW_LINE


def test_segments_failing_gate_one_stay_off_the_line() -> None:
    _, tonight = replay_day_by_key(FINAL, starting_table(FINAL), [seg(D, "a", 1, NOT_DONE, [0.9], natural=4)])
    assert tonight.line == 0.55


def test_a_night_with_nothing_on_the_line_keeps_the_line() -> None:
    last_night = table(line=0.61)
    _, tonight = replay_day_by_key(
        FINAL, last_night, [seg(D, "a", 1, NOT_DONE, [0.6]), seg(D, "b", 1, DONE, [0.9], natural=0)]
    )
    assert tonight.line == 0.61


# ---- 几件事、开头的日子 ----


def test_three_words_reaching_the_line_together_are_independent_of_order() -> None:
    segments = [seg(D, word, 1, answer, [0.6]) for word, answer in (("c", NOT_DONE), ("a", DONE), ("b", NOT_DONE))]
    records, tonight = replay_day_by_key(FINAL, starting_table(FINAL), segments)
    assert {records[word, 1].verdict for word in "abc"} == {Verdict.SAY}
    shuffler = random.Random(3)
    for _ in range(5):
        shuffler.shuffle(segments)
        assert replay_day_by_key(FINAL, starting_table(FINAL), segments) == (records, tonight)
    assert tonight.words == {"a": gate(REMIND, 0), "b": gate(REMIND, 1), "c": gate(REMIND, 1)}


def test_the_day_the_word_reaches_five() -> None:
    every = [seg(D, "a", 1, DONE, [0.9], natural=4), seg(E, "a", 1, NOT_DONE, [0.9], natural=5)]
    records, lines, states = replay(FINAL, every)
    assert [item.verdict for item in records] == [Verdict.TOO_FEW, Verdict.SAY]
    assert lines == {D: 0.55, E: 0.55}
    assert (states[D], states[E]) == ({}, {"a": gate(REMIND, 1)})


def _random_history() -> list[Any]:
    rnd = random.Random(7)
    every = []
    for offset in range(40):
        day = date(2026, 1, 1) + timedelta(days=offset)
        for word in "abcd":
            count = rnd.randint(1, 3)
            for number in range(1, count + 1):
                answer = rnd.choice([DONE, DONE, NOT_DONE, UNKNOWN]) if number == count else DONE
                confidences = [round(rnd.uniform(0.3, 0.95), 3) for _ in range(rnd.randint(1, 4))]
                reach = len(confidences) - 1 if rnd.random() < 0.1 and answer is DONE else None
                zero = number == 1 and answer is DONE and rnd.random() < 0.1
                every.append(
                    seg(day, word, number, answer, confidences, natural=max(0, offset - 2), reach_at=reach, zero=zero)
                )
    return every


@pytest.mark.parametrize(
    ("gate_rules", "switch"),
    [(FINAL, True), (EACH, True), (rules(target=0.15, start=0.67), True), (FINAL, False)],
    ids=["final", "each", "t015-s067", "off"],
)
def test_the_table_survives_a_round_trip_through_plain_dicts_every_night(gate_rules: Any, switch: bool) -> None:
    """表每晚转成普通的字典、写成 JSON 再读回，第二天接着用，不丢东西：一天一天这样喂出来的每段结果和每晚的表，
    和表一直留在内存里一口气走到底的相同（场景 n）。两边是同一套算法，所以它不证明算法对，只证明表经字典读回不变。"""

    every = _random_history()
    records, lines, states = replay(gate_rules, every, switch)
    by_day: dict[date, list[Any]] = {}
    for item in every:
        by_day.setdefault(item.day, []).append(item)
    stored = json.dumps(table_to_plain(starting_table(gate_rules)))
    again: list[Any] = []
    for day in sorted(by_day):
        last_night = table_from_plain(json.loads(stored))
        assert last_night.line == lines[day]
        taken: dict[str, int] = {}
        with_said = []
        verdicts = []
        for item in sorted(by_day[day], key=lambda s: (s.word, s.number)):
            verdict = None
            if switch and not never_open(item):
                verdict = judge_open_segment(
                    gate_rules, last_night, item.word, item.natural_count, item.moments, taken.get(item.word, 0)
                )
            said = verdict is not None and verdict.verdict is Verdict.SAY
            taken[item.word] = taken.get(item.word, 0) + int(said)
            verdicts.append(verdict)
            with_said.append(replace(item, said=said))
        night = settle_gate_day(gate_rules, last_night, with_said)
        _, tonight = replay_day(gate_rules, last_night, by_day[day], switch)
        assert night.table == tonight
        assert night.table.words == states[day]
        again += [(verdict, account) for verdict, account in zip(verdicts, night.accounts, strict=True)]
        stored = json.dumps(table_to_plain(night.table))
    assert again == [(item.daytime, item.account) for item in records]
    assert {item.account.bucket for item in records} >= (
        {Bucket.NEVER_OPEN, Bucket.TOO_FEW, Bucket.BELOW_LINE}
        | ({Bucket.SAID, Bucket.SILENT} if switch else {Bucket.NOT_TAKEN})
        | ({Bucket.DAILY_LIMIT} if switch and gate_rules.daily_limit is not None else set())
    )


# ---- 一开段就结束的段 ----


def test_never_open_segments_are_not_judged_off_the_line_and_take_no_slot() -> None:
    records, tonight = replay_day_by_key(
        FINAL,
        table(a=gate(REMIND, 1)),
        [seg(D, "a", 1, DONE, [0.9], zero=True), seg(D, "a", 2, NOT_DONE, [0.6])],
    )
    first = records["a", 1]
    assert (first.daytime, first.account.said, first.account.bucket, first.account.counted, first.account.result) == (
        None,
        False,
        Bucket.NEVER_OPEN,
        False,
        None,
    )
    assert (records["a", 2].verdict, records["a", 2].account.result) == (Verdict.SAY, Result.WRONG)
    assert tonight.words["a"] == gate(SILENT, 2, 0)
    assert tonight.line == 0.55 + 0.02 * (1.0 - 0.20)


def test_never_open_segments_while_silent_do_not_count() -> None:
    records, tonight = replay_day_by_key(FINAL, table(a=gate(SILENT, 2, 1)), [seg(D, "a", 1, DONE, [0.9], zero=True)])
    assert (records["a", 1].account.bucket, tonight.words["a"], tonight.line) == (
        Bucket.NEVER_OPEN,
        gate(SILENT, 2, 1),
        0.55,
    )


def test_never_open_segments_are_skipped_even_when_recorded_as_said() -> None:
    accounts, tonight = _night(
        FINAL,
        starting_table(FINAL),
        [seg(D, "a", 1, NOT_DONE, [0.9], zero=True, said=True), seg(D, "a", 2, NOT_DONE, [0.6], said=True)],
    )
    assert (accounts["a", 1].bucket, accounts["a", 1].counted, accounts["a", 1].result) == (
        Bucket.NEVER_OPEN,
        False,
        None,
    )
    assert (accounts["a", 2].bucket, accounts["a", 2].result) == (Bucket.SAID, Result.WRONG)
    assert tonight.words == {"a": gate(REMIND, 1)}
    accounts, tonight = _night(FINAL, starting_table(FINAL), [seg(D, "a", 1, NOT_DONE, [0.9], zero=True, said=True)])
    assert (accounts["a", 1].bucket, accounts["a", 1].counted, tonight.words) == (Bucket.NEVER_OPEN, False, {})


# ---- 被提醒才做的 ----


def test_done_after_a_reminder_counts_as_right_when_said() -> None:
    """门禁的"做了"不管有没有被提醒：调用方把被提醒才做的段给成做了，说了就算说对、线往下放。"""

    records, tonight = replay_day_by_key(FINAL, table(a=gate(REMIND, 1)), [seg(D, "a", 1, DONE, [0.6])])
    assert (records["a", 1].account.result, records["a", 1].account.counted, tonight.words["a"], tonight.line) == (
        Result.RIGHT,
        True,
        gate(REMIND, 0),
        0.55 + 0.02 * (0.0 - 0.20),
    )


# ---- 事实和重算对不上 ----


def test_silent_in_the_morning_but_said_goes_by_the_fact_and_later_segments_hit_the_limit() -> None:
    accounts, tonight = _night(
        FINAL,
        table(a=gate(SILENT, 2, 1)),
        [seg(D, "a", 1, DONE, [0.6], said=True), seg(D, "a", 2, DONE, [0.6], said=False)],
    )
    assert (accounts["a", 1].bucket, accounts["a", 1].result, accounts["a", 1].counted) == (
        Bucket.SAID,
        Result.RIGHT,
        True,
    )
    assert (accounts["a", 2].bucket, accounts["a", 2].counted) == (Bucket.DAILY_LIMIT, False)
    assert tonight.words["a"] == gate(SILENT, 0, 1)


def test_silent_in_the_morning_but_said_wrong_stays_silent() -> None:
    accounts, tonight = _night(FINAL, table(a=gate(SILENT, 2, 1)), [seg(D, "a", 1, NOT_DONE, [0.6], said=True)])
    assert (accounts["a", 1].result, tonight.words["a"]) == (Result.WRONG, gate(SILENT, 3, 1))


def test_said_but_below_the_line_and_too_few_still_on_the_line() -> None:
    accounts, tonight = _night(FINAL, starting_table(FINAL), [seg(D, "a", 1, DONE, [0.3], natural=0, said=True)])
    assert (accounts["a", 1].result, accounts["a", 1].counted, accounts["a", 1].before) == (Result.RIGHT, True, None)
    assert tonight.line == 0.55 + 0.02 * (0.0 - 0.20)


# ---- 取走时他已经开口去做了（规格第 24a 条）：答案照实是做了，说了、占一次，结果不算、不进线、不动状态 ----


def _after_start(segment: Any) -> Any:
    return replace(segment, said=True, said_after_start=True)


def test_said_but_taken_after_he_started_is_uncounted_off_the_line_and_takes_the_slot() -> None:
    accounts, tonight = _night(
        FINAL,
        table(a=gate(REMIND, 1)),
        [_after_start(seg(D, "a", 1, DONE, [0.6])), seg(D, "a", 2, NOT_DONE, [0.6])],
    )
    first, second = accounts["a", 1], accounts["a", 2]
    assert (first.said, first.bucket, first.result, first.counted, first.before) == (
        True,
        Bucket.SAID,
        Result.UNCOUNTED,
        False,
        True,
    )
    assert (second.bucket, second.counted, second.result) == (Bucket.DAILY_LIMIT, False, None)
    assert tonight == table(a=gate(REMIND, 1))


def test_said_and_taken_before_he_started_is_still_right() -> None:
    """同一段不带这个事实（取走早于他开始做）：照旧说对、进线、连错清零。"""

    accounts, tonight = _night(FINAL, table(a=gate(REMIND, 1)), [seg(D, "a", 1, DONE, [0.6], said=True)])
    assert (accounts["a", 1].result, accounts["a", 1].counted) == (Result.RIGHT, True)
    assert tonight == table(_line(0.55, [True]), a=gate(REMIND, 0))


def test_taken_after_he_started_only_changes_a_done_answer() -> None:
    """这一格只认答案是做了的段：带着这个事实的没做、不知道照"说了的段"原来那几行走。"""

    wrong, tonight = _night(FINAL, table(a=gate(REMIND, 1)), [_after_start(seg(D, "a", 1, NOT_DONE, [0.6]))])
    assert (wrong["a", 1].result, wrong["a", 1].counted, tonight.words["a"]) == (Result.WRONG, True, gate(SILENT, 2))
    unknown, tonight = _night(FINAL, table(a=gate(REMIND, 1)), [_after_start(seg(D, "a", 1, UNKNOWN, [0.6]))])
    assert (unknown["a", 1].result, unknown["a", 1].counted, tonight) == (
        Result.UNCOUNTED,
        False,
        table(a=gate(REMIND, 1)),
    )


def test_silent_in_the_morning_but_said_after_he_started_takes_the_slot_and_nothing_else() -> None:
    accounts, tonight = _night(
        FINAL,
        table(a=gate(SILENT, 2, 1)),
        [_after_start(seg(D, "a", 1, DONE, [0.6])), seg(D, "a", 2, DONE, [0.6])],
    )
    assert (accounts["a", 1].bucket, accounts["a", 1].result, accounts["a", 1].counted) == (
        Bucket.SAID,
        Result.UNCOUNTED,
        False,
    )
    assert (accounts["a", 2].bucket, accounts["a", 2].counted) == (Bucket.DAILY_LIMIT, False)
    assert tonight == table(a=gate(SILENT, 2, 1))


def test_the_fact_defaults_to_not_after_start() -> None:
    assert seg(D, "a", 1, DONE, [0.6], said=True).said_after_start is False


def test_remind_in_the_morning_not_taken_with_unknown_answer() -> None:
    accounts, tonight = _night(FINAL, starting_table(FINAL), [seg(D, "a", 1, UNKNOWN, [0.6], said=False)])
    assert (
        accounts["a", 1].bucket,
        accounts["a", 1].result,
        accounts["a", 1].counted,
        tonight.line,
        tonight.words,
    ) == (
        Bucket.NOT_TAKEN,
        Result.UNCOUNTED,
        False,
        0.55,
        {},
    )


# ---- 规矩、边界、输入 ----


@pytest.mark.parametrize(
    "bad",
    [
        {"step": math.nan},
        {"step": math.inf},
        {"target": 0.30},
        {"target": math.nan},
        {"start": math.nan},
        {"floor": -math.inf},
        {"start": 0.40},
        {"ceiling": 1.0},
        {"floor": 0.0},
        {"floor": 0.6, "start": 0.55},
        {"start": 0.96},
        {"step": -0.01},
        {"min_occurrences": -1},
        {"misses_to_silence": 0},
        {"hits_to_resume": 0},
        {"daily_limit": 0},
    ],
)
def test_bad_rules_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(WeightsError):
        rules(**bad)


@pytest.mark.parametrize(
    "good",
    [
        {"target": 0.15},
        {"target": 0.25},
        {"min_occurrences": 0},
        {"misses_to_silence": 1},
        {"hits_to_resume": 1},
        {"daily_limit": 2},
        {"daily_limit": None},
        {"step": 0},
        {"floor": 0.55, "start": 0.55, "ceiling": 0.55},
    ],
)
def test_good_rules_are_accepted(good: dict[str, Any]) -> None:
    rules(**good)


def test_starting_table_records_the_target_and_starts_the_line() -> None:
    assert starting_table(rules(target=0.25, start=0.67)) == GateTable(target=0.25, line=0.67, words={})


def test_gate_zero_one_miss_one_hit_two_a_day() -> None:
    loose = rules(min_occurrences=0, misses_to_silence=1, hits_to_resume=1, daily_limit=2)
    segments = [seg(D, "a", k, DONE, [0.6], natural=0) for k in (1, 2, 3)] + [
        seg(D, "b", 1, NOT_DONE, [0.6], natural=0)
    ]
    records, tonight = replay_day_by_key(loose, starting_table(loose), segments)
    assert [records["a", k].verdict for k in (1, 2, 3)] == [Verdict.SAY, Verdict.SAY, Verdict.DAILY_LIMIT]
    assert tonight.words["b"] == gate(SILENT, 1, 0)  # 一次说错就进静默
    records, tonight = replay_day_by_key(loose, tonight, [seg(E, "b", 1, DONE, [0.6], natural=0)])
    assert (records["b", 1].account.result, tonight.words["b"]) == (Result.PREDICTED, gate(REMIND, 0, 0))


def test_empty_inputs() -> None:
    start = starting_table(FINAL)
    assert judge_open_segment(FINAL, start, "a", 10, (), 0).verdict is Verdict.BELOW_LINE
    night = settle_gate_day(FINAL, start, [])
    assert (night.accounts, night.table) == ((), start)
    assert replay_day(FINAL, start, []) == ([], start)
    assert replay(FINAL, []) == ([], {}, {})


def test_confidence_equal_to_the_line_reaches_it_and_the_first_reach_wins() -> None:
    moments = ((at(1.0), 0.54), (at(2.0), 0.55), (at(3.0), 0.9))
    verdict = judge_open_segment(FINAL, starting_table(FINAL), "a", 10, moments, 0)
    assert (verdict.verdict, verdict.reached_at, verdict.confidence) == (Verdict.SAY, at(2.0), 0.55)


def test_the_account_carries_the_first_moment_at_or_above_last_nights_line() -> None:
    """账里的到线时刻和把握 = 按上一晚的线第一个不低于它的时刻（正好等于线也算）；没到线都是 ``None``；一开段就结束的段照算。"""

    segments = [
        seg(D, "a", 1, DONE, [0.54, 0.55, 0.9]),
        seg(D, "b", 1, NOT_DONE, [0.3, 0.7, 0.8], natural=2),
        seg(D, "c", 1, DONE, [0.4, 0.5]),
        seg(D, "d", 1, DONE, [0.6], zero=True),
    ]
    accounts, _ = _night(FINAL, table(0.55), segments)
    first = accounts["a", 1]
    assert (first.reached_at, first.confidence, first.before) == (at(101.0), 0.55, True)
    assert (accounts["b", 1].reached_at, accounts["b", 1].confidence) == (at(101.0), 0.7)
    assert accounts["b", 1].bucket is Bucket.TOO_FEW
    assert (accounts["c", 1].reached_at, accounts["c", 1].confidence, accounts["c", 1].before) == (None, None, None)
    assert (accounts["d", 1].reached_at, accounts["d", 1].confidence) == (at(100.0), 0.6)
    assert accounts["d", 1].bucket is Bucket.NEVER_OPEN
    higher, _ = _night(FINAL, table(0.85), segments)
    assert (higher["a", 1].reached_at, higher["a", 1].confidence) == (at(102.0), 0.9)


def test_daytime_checks_in_the_order_one_two_four_three() -> None:
    silent = table(a=gate(SILENT, 2, 0))
    moments = ((at(1.0), 0.6),)
    assert judge_open_segment(FINAL, silent, "a", 4, moments, 1).verdict is Verdict.TOO_FEW
    assert judge_open_segment(FINAL, silent, "a", 5, ((at(1.0), 0.5),), 1).verdict is Verdict.BELOW_LINE
    limited = judge_open_segment(FINAL, silent, "a", 5, moments, 1)
    assert (limited.verdict, limited.reached_at, limited.confidence) == (Verdict.DAILY_LIMIT, at(1.0), 0.6)
    assert judge_open_segment(FINAL, silent, "a", 5, moments, 0).verdict is Verdict.SILENT
    assert judge_open_segment(FINAL, silent, "b", 5, moments, 0).verdict is Verdict.SAY


def test_segment_numbers_out_of_order_give_the_same_result() -> None:
    segments = [seg(D, "a", k, DONE if k < 3 else NOT_DONE, [0.6]) for k in (1, 2, 3)]
    assert replay_day_by_key(EACH, starting_table(EACH), segments) == replay_day_by_key(
        EACH, starting_table(EACH), segments[::-1]
    )


def test_duplicate_word_and_number_in_a_day_is_refused() -> None:
    with pytest.raises(WeightsError):
        settle_gate_day(FINAL, starting_table(FINAL), [seg(D, "a", 1, DONE, [0.6]), seg(D, "a", 1, NOT_DONE, [0.6])])


def test_segments_from_more_than_one_day_are_refused() -> None:
    with pytest.raises(WeightsError):
        settle_gate_day(FINAL, starting_table(FINAL), [seg(D, "a", 1, DONE, [0.6]), seg(E, "b", 1, NOT_DONE, [0.6])])


def test_tonights_table_records_tonights_target_and_the_line_carries_on() -> None:
    lower = rules(target=0.15)
    _, tonight = replay_day_by_key(lower, starting_table(FINAL), [seg(D, "a", 1, NOT_DONE, [0.6])])
    assert (tonight.target, tonight.line) == (0.15, 0.55 + 0.02 * (1.0 - 0.15))


def test_settling_never_changes_what_it_was_given() -> None:
    last_night = table(a=gate(REMIND, 1), b=gate(SILENT, 2, 1))
    before = table_to_plain(last_night)
    segments = [seg(D, "a", 1, NOT_DONE, [0.6], said=True), seg(D, "b", 1, DONE, [0.6])]
    kept = list(segments)
    night = settle_gate_day(FINAL, last_night, segments)
    assert table_to_plain(last_night) == before
    assert segments == kept
    assert night.table.words["a"] == gate(SILENT, 2, 0)
    with pytest.raises(FrozenInstanceError):
        last_night.line = 0.9  # type: ignore[misc]
    with pytest.raises(TypeError):
        last_night.words["c"] = gate()  # type: ignore[index]


def test_table_refuses_bad_values() -> None:
    cases: list[dict[str, Any]] = [
        {"target": 0.3, "line": 0.55, "words": {}},
        {"target": 0.2, "line": math.nan, "words": {}},
        {"target": 0.2, "line": 0.55, "words": {"": gate()}},
    ]
    for bad in cases:
        with pytest.raises(WeightsError):
            GateTable(**bad)
    with pytest.raises(WeightsError):
        WordGate(mode=REMIND, misses=-1, hits=0)


def test_segment_moments_are_frozen_inside_too() -> None:
    """时刻传进来是列表套列表也冻结成元组套元组：构造以后改不了把握。"""

    raw: Any = [[at(100.0), 0.6]]
    item = replace(seg(D, "a", 1, NOT_DONE, [0.6]), moments=raw)
    assert item.moments == ((at(100.0), 0.6),)
    with pytest.raises(TypeError):
        item.moments[0][1] = 0.4  # type: ignore[index]
    assert settle_gate_day(FINAL, starting_table(FINAL), [item]).accounts[0].bucket is Bucket.NOT_TAKEN


# ---- P7a（D4_P7a_spec）：显式用户反馈解耦状态机 ----


def test_p7a_ce1_explicit_reject_with_later_natural_done_is_wrong_and_raises_line() -> None:
    """CE1：用户明确拒绝「负」后当天自然做了 → 门禁仍判 WRONG、推高 line、累加 misses，且非撞车。"""

    s = replace(
        seg(D, "a", 1, DONE, [0.6], starts=500.0, said=True),
        feedback=(SaidFeedback("负", "option", at(105.0)),),
    )
    accounts, tonight = _night(FINAL, table(0.55, a=gate(REMIND, 1)), [s])
    acc = accounts["a", 1]
    assert (acc.result, acc.counted, acc.said_after_start) == (Result.WRONG, True, False)
    assert tonight.line == pytest.approx(0.55 + 0.02 * (1.0 - 0.20))
    assert tonight.words["a"] == gate(SILENT, 2, 0)


def test_p7a_ce2_already_done_offline_is_uncounted_without_moving_line_or_flagging_collision() -> None:
    """CE2：用户回应「已做」（无论行为侧 NOT_DONE 还是后续 DONE）→ UNCOUNTED、不动 line/misses、绝不记撞车。"""

    for answer in (NOT_DONE, DONE):
        s = replace(
            seg(D, "a", 1, answer, [0.6], starts=500.0, said=True),
            feedback=(SaidFeedback("已做", "option", at(105.0)),),
        )
        accounts, tonight = _night(FINAL, table(0.55, a=gate(REMIND, 1)), [s])
        acc = accounts["a", 1]
        assert (acc.result, acc.counted, acc.said_after_start) == (Result.UNCOUNTED, False, False)
        assert tonight.line == 0.55 and tonight.words["a"] == gate(REMIND, 1)


def test_p7a_ce4_option_overrides_model_regardless_of_timestamp_order() -> None:
    """CE4：固定选项 ``option`` 严格优先于模型判出 ``model``，忽略「中」，同档按 UTC 取最早。"""

    # model="正" 更早 vs option="负" 更晚 -> option="负" 胜出（推高 line）
    s1 = replace(
        seg(D, "a", 1, DONE, [0.6], starts=500.0, said=True),
        feedback=(SaidFeedback("正", "model", at(105.0)), SaidFeedback("负", "option", at(106.0))),
    )
    accounts, tonight = _night(FINAL, table(0.55), [s1])
    assert accounts["a", 1].result is Result.WRONG and tonight.line > 0.55

    # model="负" 更早 vs option="已做" 更晚 -> option="已做" 胜出（UNCOUNTED，不动 line）
    s2 = replace(
        seg(D, "a", 1, NOT_DONE, [0.6], starts=500.0, said=True),
        feedback=(SaidFeedback("负", "model", at(105.0)), SaidFeedback("已做", "option", at(106.0))),
    )
    accounts, tonight = _night(FINAL, table(0.55), [s2])
    assert accounts["a", 1].result is Result.UNCOUNTED and tonight.line == 0.55

    # 「中」忽略；同档按最早时刻胜出
    eff = resolve_feedback(
        (
            SaidFeedback("中", "option", at(101.0)),
            SaidFeedback("正", "option", at(109.0)),
            SaidFeedback("负", "option", at(104.0)),
        ),
        behavior_done=DONE,
        ended_at=at(500.0),
    )
    assert eff is not None and (eff.source, eff.polarity, eff.at) == ("option", "负", at(104.0))


def test_p7a_ce5_response_at_or_after_behavior_start_is_ignored_and_true_collision_is_explicit() -> None:
    """CE5：DONE 行为开始及之后到达的晚回应被忽略（保持 timely RIGHT 降线）；真撞车显式记 ``said_after_start=True``。"""

    for late_polarity in ("负", "已做"):
        for late_at in (at(500.0), at(520.0)):
            s = replace(
                seg(D, "a", 1, DONE, [0.6], starts=500.0, said=True),
                feedback=(SaidFeedback(late_polarity, "option", late_at),),
            )
            accounts, tonight = _night(FINAL, table(0.55, a=gate(REMIND, 1)), [s])
            acc = accounts["a", 1]
            assert (acc.result, acc.counted, acc.said_after_start) == (Result.RIGHT, True, False)
            assert tonight.line < 0.55 and tonight.words["a"] == gate(REMIND, 0)

    # 真撞车（即使带着晚回应）：UNCOUNTED、不动 line、显式 said_after_start=True
    coll = replace(
        seg(D, "a", 1, DONE, [0.6], starts=500.0, said=True),
        said_after_start=True,
        feedback=(SaidFeedback("负", "option", at(520.0)),),
    )
    accounts, tonight = _night(FINAL, table(0.55, a=gate(REMIND, 1)), [coll])
    acc = accounts["a", 1]
    assert (acc.result, acc.counted, acc.said_after_start) == (Result.UNCOUNTED, False, True)
    assert tonight.line == 0.55 and tonight.words["a"] == gate(REMIND, 1)
