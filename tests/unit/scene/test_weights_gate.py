"""极简门禁（v2，G7_Fixed70_SoftOff + P7a「负」独立冷却）单元测试：
- 校准基准门槛 ``base = 0.90 - target``（0.15→0.75、0.20→0.70、0.25→0.65），无全局棘轮、词间零串联污染；
- 逐词行为软偏移 ``offset ∈ [0, offset_cap]``：说了且说错加 ``offset_step``（上限 ``offset_cap``，生效门槛 ``min(ceiling, line + offset)``）；
  说了且说对或未说但自然事前预测达基准线（``first_reach(moments, base) < ended_at``）减 ``offset_step`` 回落，永不锁死；
- 未说段 ``NOT_DONE`` / ``UNKNOWN`` 绝不抬高任何词的软偏移；
- 显式 P7a「负」独立冷却 ``muted_until = day + reject_cooldown_days``：冷却期内白天判第 3 关、自然完成绝不缩短冷却也不削减
  ``offset``，冷却期满当晚自动清除过期 ``muted_until``；撞车与「已做」不算、不动任何状态。
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from habitus.scene.weights import WeightsError
from habitus.scene.weights.gate import judge_open_segment, settle_gate_day
from habitus.scene.weights.gate_model import (
    Bucket,
    GateSegment,
    GateTable,
    Result,
    SaidFeedback,
    Verdict,
    WordGate,
    base_threshold_for,
    resolve_feedback,
    starting_table,
)
from tests.unit.scene.gate_fixtures import (
    DONE,
    NOT_DONE,
    UNKNOWN,
    D,
    E,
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


def _walk(start: WordGate, segments: list[Any], gate_rules: Any = EACH, line: float = 0.70) -> tuple[Any, WordGate]:
    records, tonight = replay_day_by_key(gate_rules, table(line, a=start), segments)
    return records, tonight.gate_of("a")


def _night(gate_rules: Any, last_night: GateTable, segments: list[Any], *, day: date | None = None) -> tuple[dict[tuple[str, int], Any], GateTable]:
    result = settle_gate_day(gate_rules, last_night, segments, day=day)
    return {(item.word, item.number): item for item in result.accounts}, result.table


# ---- 校准基准线与逐词软偏移 ----


def test_calibrated_base_threshold_maps_all_three_targets() -> None:
    assert (base_threshold_for(0.15), base_threshold_for(0.20), base_threshold_for(0.25)) == (0.75, 0.70, 0.65)
    assert starting_table(rules(target=0.15)) == GateTable(target=0.15, line=0.75, words={})
    assert starting_table(rules(target=0.20)) == GateTable(target=0.20, line=0.70, words={})
    assert starting_table(rules(target=0.25)) == GateTable(target=0.25, line=0.65, words={})


def test_said_wrong_raises_word_offset_only_and_caps_at_offset_cap() -> None:
    # a 说错 1 次：offset 0 -> 0.08；b 完全不受影响
    records, tonight = replay_day_by_key(
        FINAL, starting_table(FINAL), [seg(D, "a", 1, NOT_DONE, [0.75]), seg(D, "b", 1, DONE, [0.75])]
    )
    assert (records["a", 1].verdict, records["a", 1].account.result, records["a", 1].account.counted) == (
        Verdict.SAY,
        Result.WRONG,
        True,
    )
    assert tonight.line == 0.70
    assert tonight.gate_of("a") == gate(0.08)
    assert "b" not in tonight.words  # 默认状态不占表项

    # 连错 4 次封顶在 offset_cap=0.30（0 -> 0.08 -> 0.16 -> 0.24 -> 0.30），生效门槛夹在 ceiling=0.95
    cur = starting_table(FINAL)
    for k in range(5):
        day = D + timedelta(days=k)
        _, cur = replay_day_by_key(FINAL, cur, [seg(day, "a", 1, NOT_DONE, [0.96])])
    assert cur.gate_of("a") == gate(0.30)
    assert cur.threshold_of("a", ceiling=FINAL.ceiling) == 0.95


def test_elevated_offset_filters_low_confidence_and_recovers_on_pre_action_natural_done() -> None:
    # a 偏移 0.16 → 生效门槛 0.86：白天 0.78 不过第 2 关（不打扰），但 >= 基准线 0.70 且在动作前 → 晚上自动回调 0.16 -> 0.08
    last = table(0.70, a=gate(0.16))
    records, tonight = replay_day_by_key(FINAL, last, [seg(D, "a", 1, DONE, [0.50, 0.78])])
    item = records["a", 1]
    assert item.verdict is Verdict.BELOW_LINE
    assert (item.account.bucket, item.account.said, item.account.counted) == (Bucket.BELOW_LINE, False, False)
    assert tonight.gate_of("a") == gate(0.08)

    # 再来一天事前自然命中 >= 0.70 → 回调到 0.0 并从 words 清理
    _, tonight2 = replay_day_by_key(FINAL, tonight, [seg(E, "a", 1, DONE, [0.72])])
    assert tonight2.gate_of("a") == gate(0.0) and "a" not in tonight2.words


def test_unsaid_done_reached_only_at_or_after_start_does_not_recover_offset() -> None:
    last = table(0.70, a=gate(0.16))
    _, tonight = replay_day_by_key(FINAL, last, [seg(D, "a", 1, DONE, [0.50, 0.78], reach_at=1)])
    assert tonight.gate_of("a") == gate(0.16)


def test_said_right_decays_offset_by_one_step() -> None:
    records, after = _walk(gate(0.16), [seg(D, "a", 1, DONE, [0.88])])
    assert records["a", 1].verdict is Verdict.SAY
    assert records["a", 1].account.result is Result.RIGHT
    assert after == gate(0.08)


def test_unsaid_not_done_and_switch_off_never_pollute_offset_or_line() -> None:
    # 开关关闭（全部未说）时，即使大量 NOT_DONE 过线也不抬高任何词的偏移或基准线
    records, tonight = replay_day_by_key(
        FINAL,
        starting_table(FINAL),
        [seg(D, "a", 1, NOT_DONE, [0.85]), seg(D, "b", 1, NOT_DONE, [0.90])],
        switch=False,
    )
    assert all(item.account.bucket is Bucket.NOT_TAKEN and not item.account.counted for item in records.values())
    assert tonight == starting_table(FINAL)


def test_daytime_uses_last_nights_offset_whatever_happened_earlier_today() -> None:
    records, tonight = replay_day_by_key(
        EACH, starting_table(EACH), [seg(D, "a", k, NOT_DONE, [0.75]) for k in (1, 2, 3)]
    )
    assert [records["a", k].verdict for k in (1, 2, 3)] == [Verdict.SAY] * 3
    assert tonight.gate_of("a") == gate(0.24)


# ---- P7a 显式反馈：独立 7 天「负」冷却、「已做」屏蔽、撞车最高优先 ----


def test_p7a_reject_sets_independent_seven_day_cooldown_not_shortened_by_natural_done() -> None:
    """点击 P7a「负」后，立即抬高 offset 一步并设置 muted_until = D + 7d；
    第 D+1..D+7 天即便用户天天自然完成，也绝不缩短冷却或削减 offset；第 D+7 晚自动清除到期冷却，D+8 恢复可提醒。"""

    # Day D: 说了 + 自然做了，但在动作前点了「负」→ WRONG, offset=0.08, muted_until=D+7
    s_neg = replace(seg(D, "a", 1, DONE, [0.80], said=True), feedback=(SaidFeedback("负", "option", at(100.5)),))
    accounts, cur = _night(FINAL, starting_table(FINAL), [s_neg], day=D)
    assert (accounts["a", 1].result, accounts["a", 1].counted, accounts["a", 1].said_after_start) == (
        Result.WRONG,
        True,
        False,
    )
    until = D + timedelta(days=7)
    assert cur.gate_of("a") == gate(0.08, until)

    # Day D+1 .. D+6：天天自然完成（高置信 0.90），白天一律第 3 关（SILENT），晚上冷却与偏移纹丝不动
    for offset_days in range(1, 7):
        day = D + timedelta(days=offset_days)
        recs, cur = replay_day_by_key(FINAL, cur, [seg(day, "a", 1, DONE, [0.90])])
        assert recs["a", 1].verdict is Verdict.SILENT
        assert recs["a", 1].account.bucket is Bucket.SILENT
        assert recs["a", 1].account.result is Result.UNCOUNTED
        assert cur.gate_of("a") == gate(0.08, until)

    # Day D+7（muted_until 当日）：白天仍在冷却期（第 3 关）；当晚结算后 muted_until <= D+7 到期自动清零，保留 offset=0.08
    recs7, cur7 = replay_day_by_key(FINAL, cur, [seg(until, "a", 1, DONE, [0.90])])
    assert recs7["a", 1].verdict is Verdict.SILENT
    assert cur7.gate_of("a") == gate(0.08, None)

    # Day D+8：解冻！把握 0.78 >= 0.70 + 0.08 可正常 SAY
    day8 = until + timedelta(days=1)
    recs8, cur8 = replay_day_by_key(FINAL, cur7, [seg(day8, "a", 1, DONE, [0.80])])
    assert recs8["a", 1].verdict is Verdict.SAY
    assert recs8["a", 1].account.result is Result.RIGHT
    assert cur8.gate_of("a") == gate(0.0, None)


def test_p7a_reject_auto_expires_even_if_machine_was_off_for_ten_days() -> None:
    """离线 10 天没有跑换代：手里还是 D 当晚的表（muted_until = D+7），D+10 白天直接判断 day <= muted_until 为假，自动解冻。"""

    muted = table(0.70, a=gate(0.08, D + timedelta(days=7)))
    assert judge_open_segment(FINAL, muted, "a", 10, ((at(1.0), 0.85),), 0, day=D + timedelta(days=7)).verdict is Verdict.SILENT
    assert judge_open_segment(FINAL, muted, "a", 10, ((at(1.0), 0.85),), 0, day=D + timedelta(days=8)).verdict is Verdict.SAY
    assert judge_open_segment(FINAL, muted, "a", 10, ((at(1.0), 0.85),), 0, day=D + timedelta(days=10)).verdict is Verdict.SAY


def test_p7a_already_done_and_collision_precedence() -> None:
    """显式撞车 > 「负」/「已做」 > 行为答案；「已做」与撞车均不算、不动 offset 也不设冷却。"""

    last = table(0.70, a=gate(0.08))
    # 已做 + NOT_DONE → UNCOUNTED，不动 offset
    already_miss = replace(seg(D, "a", 1, NOT_DONE, [0.85], said=True), feedback=(SaidFeedback("已做", "option", at(100.5)),))
    acc, tonight = _night(FINAL, last, [already_miss], day=D)
    assert (acc["a", 1].result, acc["a", 1].counted, acc["a", 1].said_after_start) == (Result.UNCOUNTED, False, False)
    assert tonight.gate_of("a") == gate(0.08)

    # 撞车 + 负 → 撞车优先，UNCOUNTED 且显式 said_after_start=True，不设冷却、不抬 offset
    collision = replace(
        seg(D, "a", 1, DONE, [0.85], said=True),
        said_after_start=True,
        feedback=(SaidFeedback("负", "option", at(100.5)),),
    )
    acc2, tonight2 = _night(FINAL, last, [collision], day=D)
    assert (acc2["a", 1].result, acc2["a", 1].counted, acc2["a", 1].said_after_start) == (Result.UNCOUNTED, False, True)
    assert tonight2.gate_of("a") == gate(0.08, None)

    # 晚于行为开始的「负」被忽略，按 DONE 算 RIGHT
    late_neg = replace(seg(D, "a", 1, DONE, [0.85], said=True), feedback=(SaidFeedback("负", "option", at(105.0)),))
    acc3, tonight3 = _night(FINAL, last, [late_neg], day=D)
    assert (acc3["a", 1].result, acc3["a", 1].counted) == (Result.RIGHT, True)
    assert tonight3.gate_of("a") == gate(0.0, None)


def test_p7a_reject_with_zero_cooldown_raises_offset_without_muting() -> None:
    no_cd = rules(reject_cooldown_days=0)
    s_neg = replace(seg(D, "a", 1, DONE, [0.80], said=True), feedback=(SaidFeedback("负", "option", at(100.5)),))
    _, tonight = _night(no_cd, starting_table(no_cd), [s_neg], day=D)
    assert tonight.gate_of("a") == gate(0.08, None)


# ---- 一天上限、开段就结束、事实优先、边界与序列化 ----


def test_daily_limit_and_never_open_segments() -> None:
    segments = [seg(D, "a", 1, DONE, [0.95], zero=True), seg(D, "a", 2, DONE, [0.80]), seg(D, "a", 3, NOT_DONE, [0.80])]
    records, tonight = replay_day_by_key(FINAL, starting_table(FINAL), segments)
    assert records["a", 1].daytime is None and records["a", 1].account.bucket is Bucket.NEVER_OPEN
    assert records["a", 2].verdict is Verdict.SAY and records["a", 2].account.result is Result.RIGHT
    assert records["a", 3].verdict is Verdict.DAILY_LIMIT and records["a", 3].account.bucket is Bucket.DAILY_LIMIT
    assert tonight.gate_of("a") == gate(0.0)


def test_muted_in_morning_but_said_goes_by_fact_and_keeps_active_cooldown() -> None:
    until = D + timedelta(days=5)
    last = table(0.70, a=gate(0.08, until))
    # 说了但行为 DONE：不削减 offset，不打破冷却
    acc_r, t_r = _night(FINAL, last, [seg(D, "a", 1, DONE, [0.85], said=True)], day=D)
    assert acc_r["a", 1].result is Result.RIGHT and t_r.gate_of("a") == gate(0.08, until)
    # 说了但行为 NOT_DONE：照常抬 offset，保留冷却
    acc_w, t_w = _night(FINAL, last, [seg(D, "a", 1, NOT_DONE, [0.85], said=True)], day=D)
    assert acc_w["a", 1].result is Result.WRONG and t_w.gate_of("a") == gate(0.16, until)


def test_daytime_checks_in_the_order_one_two_four_three() -> None:
    muted = table(0.70, a=gate(0.08, D + timedelta(days=3)))
    # a 生效门槛 = 0.78
    assert judge_open_segment(FINAL, muted, "a", 4, ((at(1.0), 0.90),), 1, day=D).verdict is Verdict.TOO_FEW
    assert judge_open_segment(FINAL, muted, "a", 5, ((at(1.0), 0.75),), 1, day=D).verdict is Verdict.BELOW_LINE
    limited = judge_open_segment(FINAL, muted, "a", 5, ((at(1.0), 0.78),), 1, day=D)
    assert (limited.verdict, limited.reached_at, limited.confidence) == (Verdict.DAILY_LIMIT, at(1.0), 0.78)
    assert judge_open_segment(FINAL, muted, "a", 5, ((at(1.0), 0.78),), 0, day=D).verdict is Verdict.SILENT
    assert judge_open_segment(FINAL, muted, "b", 5, ((at(1.0), 0.70),), 0, day=D).verdict is Verdict.SAY


def test_target_change_takes_effect_in_tonights_table() -> None:
    strict = rules(target=0.15)
    _, tonight = replay_day_by_key(strict, starting_table(FINAL), [seg(D, "a", 1, DONE, [0.72])])
    assert (tonight.target, tonight.line) == (0.15, 0.75)


@pytest.mark.parametrize(
    "bad",
    [
        {"target": 0.30},
        {"target": math.nan},
        {"ceiling": 0.69},
        {"ceiling": 1.0},
        {"offset_step": -0.01},
        {"offset_step": 1.0},
        {"offset_cap": -0.01},
        {"offset_cap": 1.0},
        {"min_occurrences": -1},
        {"reject_cooldown_days": -1},
        {"daily_limit": 0},
    ],
)
def test_bad_rules_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(WeightsError):
        rules(**bad)


def test_empty_duplicate_multi_day_and_immutability() -> None:
    start = starting_table(FINAL)
    assert judge_open_segment(FINAL, start, "a", 10, (), 0, day=D).verdict is Verdict.BELOW_LINE
    night = settle_gate_day(FINAL, start, [], day=D)
    assert (night.accounts, night.table) == ((), start)
    with pytest.raises(WeightsError):
        settle_gate_day(FINAL, start, [seg(D, "a", 1, DONE, [0.8]), seg(D, "a", 1, NOT_DONE, [0.8])])
    with pytest.raises(WeightsError):
        settle_gate_day(FINAL, start, [seg(D, "a", 1, DONE, [0.8]), seg(E, "b", 1, NOT_DONE, [0.8])])
    with pytest.raises(FrozenInstanceError):
        start.line = 0.8  # type: ignore[misc]


def test_resolve_feedback_priority_and_cutoff() -> None:
    t1, t2, t3 = at(10), at(20), at(30)
    assert resolve_feedback([SaidFeedback("中", "option", t1)], behavior_done=NOT_DONE, ended_at=t3) is None
    picked = resolve_feedback(
        [SaidFeedback("正", "model", t1), SaidFeedback("负", "option", t2)], behavior_done=NOT_DONE, ended_at=t3
    )
    assert picked is not None and picked.polarity == "负" and picked.source == "option"
    assert resolve_feedback([SaidFeedback("负", "option", t3)], behavior_done=DONE, ended_at=t3) is None


def _random_history() -> list[Any]:
    rnd = random.Random(7)
    every = []
    for offset in range(30):
        day = date(2026, 1, 1) + timedelta(days=offset)
        for word in "abcd":
            count = rnd.randint(1, 3)
            for number in range(1, count + 1):
                answer = rnd.choice([DONE, DONE, NOT_DONE, UNKNOWN]) if number == count else DONE
                confidences = [round(rnd.uniform(0.4, 0.96), 3) for _ in range(rnd.randint(1, 4))]
                reach = len(confidences) - 1 if rnd.random() < 0.1 and answer is DONE else None
                zero = number == 1 and answer is DONE and rnd.random() < 0.1
                every.append(
                    seg(day, word, number, answer, confidences, natural=max(0, offset - 2), reach_at=reach, zero=zero)
                )
    return every


@pytest.mark.parametrize(
    ("gate_rules", "switch"),
    [(FINAL, True), (EACH, True), (rules(target=0.15), True), (FINAL, False)],
    ids=["final", "each", "t015", "off"],
)
def test_the_table_survives_a_round_trip_through_plain_dicts_every_night(gate_rules: Any, switch: bool) -> None:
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
                    gate_rules,
                    last_night,
                    item.word,
                    item.natural_count,
                    item.moments,
                    taken.get(item.word, 0),
                    day=item.day,
                )
            said = verdict is not None and verdict.verdict is Verdict.SAY
            taken[item.word] = taken.get(item.word, 0) + int(said)
            verdicts.append(verdict)
            with_said.append(replace(item, said=said))
        night = settle_gate_day(gate_rules, last_night, with_said, day=day)
        _, tonight = replay_day(gate_rules, last_night, by_day[day], switch)
        assert night.table == tonight
        assert night.table.words == states[day]
        again += [(verdict, account) for verdict, account in zip(verdicts, night.accounts, strict=True)]
        stored = json.dumps(table_to_plain(night.table))
    assert again == [(item.daytime, item.account) for item in records]


# ── 4 模型复核发现的门禁边界回归（Helium #2、Codex P0-2/P1-4/P1-5/P1-6、浮点漂移） ──


def test_same_day_unsaid_done_never_cancels_same_day_said_wrong_or_reject() -> None:
    """回归 Helium #2：同日第 1 段说错（或无冷却「负」）抬高 offset 后，第 2 段未说自然 DONE 绝不抵消当晚惩罚。"""

    no_cd = rules(reject_cooldown_days=0)
    s1_neg = replace(seg(D, "a", 1, DONE, [0.80], said=True), feedback=(SaidFeedback("负", "option", at(100.5)),))
    s2_unsaid = seg(D, "a", 2, DONE, [0.85], said=False)
    _, tonight = _night(no_cd, starting_table(no_cd), [s1_neg, s2_unsaid], day=D)
    assert tonight.gate_of("a") == gate(0.08, None)

    s1_miss = seg(D, "b", 1, NOT_DONE, [0.80], said=True)
    s2_done = seg(D, "b", 2, DONE, [0.85], said=False)
    _, tonight2 = _night(FINAL, starting_table(FINAL), [s1_miss, s2_done], day=D)
    assert tonight2.gate_of("b") == gate(0.08, None)


def test_g7_parity_behavioral_offset_requires_min_occurrences_and_pre_action_base_hit() -> None:
    """回归 Codex P1-4：与 G7 实验一致，行为偏移更新要求自然次数达标且事前概率达基准线；显式「负」仍无条件生效。"""

    last = table(0.70, a=gate(0.16), b=gate(0.16), c=gate(0.0))
    # a: SAID + DONE 但夜间重建事前最高概率仅 0.50 < 0.70 → 记账 RIGHT，但不回调 offset
    s_low = seg(D, "a", 1, DONE, [0.50], said=True)
    # b: 自然次数 4 < 5，SAID + NOT_DONE → 记账 WRONG，但不抬高行为 offset
    s_few = seg(D, "b", 1, NOT_DONE, [0.80], natural=4, said=True)
    # c: 自然次数 4 < 5，但收到显式 P7a「负」→ 必须抬高 offset 并设 7 天冷却
    s_neg = replace(seg(D, "c", 1, DONE, [0.50], natural=4, said=True), feedback=(SaidFeedback("负", "option", at(100.5)),))
    acc, tonight = _night(FINAL, last, [s_low, s_few, s_neg], day=D)
    assert (acc["a", 1].result, acc["b", 1].result, acc["c", 1].result) == (Result.RIGHT, Result.WRONG, Result.WRONG)
    assert tonight.gate_of("a") == gate(0.16)
    assert tonight.gate_of("b") == gate(0.16)
    assert tonight.gate_of("c") == gate(0.08, D + timedelta(days=7))


def test_unplaced_reject_feedback_still_applies_offset_and_cooldown() -> None:
    """回归 Codex P0-2：未挂段（如 0 宽末段）的有效显式「负」反馈仍写入 offset 与 7 天冷却。"""

    z_seg = seg(D, "a", 2, NOT_DONE, [0.80], zero=True, said=False)
    night = settle_gate_day(
        FINAL,
        starting_table(FINAL),
        [z_seg],
        day=D,
        unplaced_feedback=[("a", (SaidFeedback("负", "option", at(200.5)),))],
    )
    assert night.accounts[0].bucket is Bucket.NEVER_OPEN
    assert night.table.gate_of("a") == gate(0.08, D + timedelta(days=7))


def test_shrinking_offset_cap_clamps_immediately_and_near_one_cap_never_overflows() -> None:
    """回归 Helium + Codex P1-5：调小 ``offset_cap`` 当晚即夹紧历史偏移；接近 1 的步长/上限舍入绝不溢出至 1.0。"""

    last = table(0.70, a=gate(0.16))
    zero_cap = rules(offset_cap=0.0)
    assert _night(zero_cap, last, [], day=D)[1].words == {}
    assert _night(zero_cap, last, [seg(D, "a", 1, DONE, [0.85], said=True)], day=D)[1].words == {}
    assert _night(zero_cap, last, [seg(D, "a", 1, NOT_DONE, [0.85], said=True)], day=D)[1].words == {}

    near_one = rules(offset_step=0.99999999999, offset_cap=0.99999999999)
    _, tonight = _night(near_one, starting_table(near_one), [seg(D, "a", 1, NOT_DONE, [0.80], said=True)], day=D)
    assert tonight.gate_of("a").offset == 0.99999999999


def test_threshold_of_avoids_ieee754_drift_and_reject_never_shortens_cooldown_and_dst_fallback_opens() -> None:
    """回归浮点漂移（0.7+0.08==0.78）、SAID+UNKNOWN、重复「负」不缩短冷却、option 早于 model 及 DST 回拨段。"""

    assert table(0.70, a=gate(0.08)).threshold_of("a") == 0.78
    # SAID + UNKNOWN 不改 offset
    acc_u, t_u = _night(FINAL, table(0.70, a=gate(0.08)), [seg(D, "a", 1, UNKNOWN, [0.80], said=True)], day=D)
    assert (acc_u["a", 1].result, acc_u["a", 1].counted, t_u.gate_of("a")) == (Result.UNCOUNTED, False, gate(0.08))
    # 已有更晚冷却截止日时，较短冷却天的「负」绝不缩短原冷却
    far_until = D + timedelta(days=10)
    short_cd = rules(reject_cooldown_days=3)
    s_neg = replace(seg(D, "a", 1, DONE, [0.80], said=True), feedback=(SaidFeedback("负", "option", at(100.5)),))
    _, t_keep = _night(short_cd, table(0.70, a=gate(0.08, far_until)), [s_neg], day=D)
    assert t_keep.gate_of("a") == gate(0.16, far_until)
    # option 早于 model 也按 option 胜出
    picked = resolve_feedback(
        [SaidFeedback("负", "option", at(10)), SaidFeedback("正", "model", at(20))], behavior_done=NOT_DONE, ended_at=at(30)
    )
    assert picked is not None and picked.source == "option" and picked.polarity == "负"

    # DST 回拨小时（America/New_York 2026-11-01 01:40 fold=0 -> 01:10 fold=1，真实 30 分钟）：绝不误判为 NEVER_OPEN
    ny = ZoneInfo("America/New_York")
    fall_day = date(2026, 11, 1)
    t0 = datetime(2026, 11, 1, 1, 40, tzinfo=ny, fold=0)
    t1 = datetime(2026, 11, 1, 1, 10, tzinfo=ny, fold=1)
    dst_seg = GateSegment("a", fall_day, 1, t0, t1, DONE, 10, ((t0, 0.80),), said=True)
    acc_dst, _ = _night(FINAL, starting_table(FINAL), [dst_seg], day=fall_day)
    assert (acc_dst["a", 1].bucket, acc_dst["a", 1].result) == (Bucket.SAID, Result.RIGHT)


def test_two_pass_same_day_penalty_isolation_for_unplaced_reject_and_order_symmetry() -> None:
    """回归 Helium + Hydrogen P0：未挂段 0 宽「负」与同日后段未说 DONE、以及前段未说 DONE + 后段 SAID+WRONG 均绝不抵消同日惩罚。"""

    # 1. Seg 1 0 宽未挂段「负」+ Seg 2 未说 DONE（cd=0 与 cd=7）：0.16 → 0.24（不回落）
    z1 = seg(D, "a", 1, UNKNOWN, [0.80], zero=True, said=False)
    s2 = seg(D, "a", 2, DONE, [0.85], said=False)
    for cd in (0, 7):
        r = rules(reject_cooldown_days=cd)
        night = settle_gate_day(
            r, table(0.70, a=gate(0.16)), [z1, s2], day=D, unplaced_feedback=[("a", (SaidFeedback("负", "option", at(100.5)),))]
        )
        assert night.table.gate_of("a").offset == 0.24
    # 即使已在 offset_cap=0.30 且后续有 2 段未说 DONE，也死守 0.30 不掉到 0.22
    s3 = seg(D, "a", 3, DONE, [0.85], said=False)
    at_cap = settle_gate_day(
        FINAL, table(0.70, a=gate(0.30)), [z1, s2, s3], day=D, unplaced_feedback=[("a", (SaidFeedback("负", "option", at(100.5)),))]
    )
    assert at_cap.table.gate_of("a") == gate(0.30, D + timedelta(days=7))

    # 2. Seg 1 未说 DONE + Seg 2 SAID+WRONG（与先错后未说对称）：0.16 → 0.24
    u1 = seg(D, "a", 1, DONE, [0.85], said=False)
    w2 = seg(D, "a", 2, NOT_DONE, [0.85], said=True)
    _, tonight = _night(FINAL, table(0.70, a=gate(0.16)), [u1, w2], day=D)
    assert tonight.gate_of("a") == gate(0.24)


def test_same_day_said_right_and_reject_are_order_symmetric_and_direct_never_open_reject_applies() -> None:
    """回归 Helium Bug 5/6 + Codex Block 41：
    1. 同日 SAID+RIGHT 与显式「负」（无论先后、无论挂段或未挂段、无论 cd=0 或 cd=7）不产生顺序偏移膨胀或误抵消；
    2. 直接调用 settle_gate_day 传入 NEVER_OPEN + said=True + 「负」不丢冷却与偏移。"""

    s1_right = seg(D, "a", 1, DONE, [0.85], said=True)
    s2_neg = replace(seg(D, "a", 2, DONE, [0.85], said=True), feedback=(SaidFeedback("负", "option", at(200.5)),))
    s1_neg = replace(seg(D, "a", 1, DONE, [0.85], said=True), feedback=(SaidFeedback("负", "option", at(100.5)),))
    s2_right = seg(D, "a", 2, DONE, [0.85], said=True)
    until = D + timedelta(days=7)

    # 挂段前后对称（起始 offset=0.08）：先「负」后对 == 先对后「负」 == (0.08, D+7)
    assert _night(EACH, table(0.70, a=gate(0.08)), [s1_neg, s2_right], day=D)[1].gate_of("a") == gate(0.08, until)
    assert _night(EACH, table(0.70, a=gate(0.08)), [s1_right, s2_neg], day=D)[1].gate_of("a") == gate(0.08, until)

    # 挂段 SAID+RIGHT + 未挂段「负」：cd=7 从 0.08 -> 0.0 -> 0.08；cd=0 从 0.0 -> 0.0 -> 0.08（不被 Seg 1 抵消回 0）
    z2 = seg(D, "a", 2, NOT_DONE, [0.85], zero=True, said=False)
    unplaced = [("a", (SaidFeedback("负", "option", at(200.5)),))]
    n7 = settle_gate_day(EACH, table(0.70, a=gate(0.08)), [s1_right, z2], day=D, unplaced_feedback=unplaced)
    assert n7.table.gate_of("a") == gate(0.08, until)
    no_cd = rules(reject_cooldown_days=0, daily_limit=None)
    n0 = settle_gate_day(no_cd, starting_table(no_cd), [s1_right, z2], day=D, unplaced_feedback=unplaced)
    assert n0.table.gate_of("a") == gate(0.08, None)

    # 直接调用者传入 NEVER_OPEN 且 said=True 带「负」：仍记 NEVER_OPEN 且生效冷却与偏移
    direct_zero = replace(seg(D, "b", 1, NOT_DONE, [0.80], zero=True, said=True), feedback=(SaidFeedback("负", "option", at(100.5)),))
    acc_z, t_z = _night(FINAL, starting_table(FINAL), [direct_zero], day=D)
    assert acc_z["b", 1].bucket is Bucket.NEVER_OPEN
    assert t_z.gate_of("b") == gate(0.08, until)
