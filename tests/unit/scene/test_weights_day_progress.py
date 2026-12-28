"""全段 6 桶经验贝叶斯尾生存曲线（``O3_Seg2Surv``）与日夜同构 6 桶推理拨钟：

- ``hour_bucket`` 把一天 24 小时均匀切成 ``n_buckets`` 桶（默认 6 桶、每桶 4 小时），``< 0`` 夹到 0、跨午夜 ``>= 24`` 夹到最后一桶；
- ``tail_survival`` 自右向左单调非增累加并夹在 ``[1e-8, 1.0]``；
- 第 1 段（``survival``）与第 2+ 段（``survival_repeat``）各自独立估计、均向用户共享自然先验 ``π_user`` 收缩；
  被提醒触发的完成（``reminded=True``）绝不计入尾生存曲线，阻断提醒自激反馈环；
- 推理拨钟日夜严格同构：训练端（``advance_progress=False``）绝不插入纯时钟时刻；日间 ``open_segments`` / ``read_moment``
  与夜间 ``cut_day``（``advance_progress=True``）在重复旧词、表外事或跨段陈旧交叠事件跨入更晚的生存桶时，在全段（第 1 段及
  第 2+ 段）统一补记 ``new=()`` 纯时钟时刻，且绝不注入陈旧 ``今天做过``。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from habitus.scene.weights import (
    Answer,
    DayCalendar,
    Event,
    LaneHistory,
    Unseen,
    WeightsConfig,
    cut_day,
    lane_segments,
    open_segments,
    read_moment,
    train_table,
)
from habitus.scene.weights.gate_facts import gate_moments
from habitus.scene.weights.moments import WordPrior, cut_word_day, day_occurrences
from habitus.scene.weights.progress import SURVIVAL_FLOOR, finish_hour, hour_bucket, hour_of, tail_survival

CST = timezone(timedelta(hours=8))
LANE = "session"
D1 = date(2026, 3, 2)
CONFIG = WeightsConfig()


def nth(k: int) -> date:
    return D1 + timedelta(days=k)


def T(clock: str, day: date) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=CST)


def E(word: str | None, start: str, end: str | None = None, *, day: date, reminded: bool = False) -> Event:
    begin, finish = T(start, day), T(end or start, day)
    if finish < begin:
        finish += timedelta(days=1)
    return Event(word=word, lane=LANE, day=day, started_at=begin, last_seen=finish, reminded=reminded)


def history(events: Sequence[Event]) -> LaneHistory:
    days = sorted({event.day for event in events})
    calendars = {nth(k): DayCalendar(nth(k), "工作日") for k in range((days[-1] - D1).days + 2)}
    return LaneHistory(lane=LANE, events=tuple(events), unseen=(), calendars=calendars)


# ── 分桶与尾生存纯算术 ──


def test_hour_bucket_maps_six_four_hour_buckets_and_clamps_extremes() -> None:
    day = D1
    assert hour_bucket(T("0:00", day), day, 6) == 0
    assert hour_bucket(T("3:59", day), day, 6) == 0
    assert hour_bucket(T("4:00", day), day, 6) == 1
    assert hour_bucket(T("8:00", day), day, 6) == 2
    assert hour_bucket(T("12:00", day), day, 6) == 3
    assert hour_bucket(T("16:00", day), day, 6) == 4
    assert hour_bucket(T("20:00", day), day, 6) == 5
    assert hour_bucket(T("23:59", day), day, 6) == 5
    # 跨午夜与早于当日零点安全夹紧
    assert hour_bucket(T("0:30", day + timedelta(days=1)), day, 6) == 5
    assert hour_bucket(T("23:30", day - timedelta(days=1)), day, 6) == 0
    assert abs(finish_hour(E("w", "0:20", day=day + timedelta(days=1))) - 1 / 3) < 1e-12
    assert abs(hour_of(T("0:20", day + timedelta(days=1)), day) - (24 + 1 / 3)) < 1e-12
    with pytest.raises(ValueError):
        hour_bucket(T("8:00", day), day, 0)


def test_tail_survival_is_monotone_and_clamped_to_floor_and_one() -> None:
    curve = tail_survival([0.1, 0.2, 0.5, 0.2, 0.0, 0.0])
    assert curve[0] == pytest.approx(1.0)
    assert curve[2] == pytest.approx(0.7)
    assert curve[3] == pytest.approx(0.2)
    assert curve[4] == SURVIVAL_FLOOR and curve[5] == SURVIVAL_FLOOR
    assert all(earlier >= later for earlier, later in zip(curve, curve[1:], strict=False))
    with pytest.raises(ValueError):
        tail_survival([])


# ── 全段经验贝叶斯尾生存曲线（第 1 段 vs 第 2+ 段独立估计，晚间显著降分） ──


def test_morning_habit_decays_in_evening_and_seg2_uses_independent_repeat_curve() -> None:
    # 10 天：每天 A 07:00，m（上午习惯）09:00（桶 2）做第 1 次、17:00（桶 4）做第 2 次；A 21:00 收尾
    events = []
    for k in range(10):
        d = nth(k)
        events += [
            E("A", "7:00", day=d),
            E("m", "9:00", day=d),
            E("B", "13:00", day=d),
            E("m", "17:00", day=d),
            E("C", "21:00", day=d),
        ]
    table = train_table(history(events), CONFIG, through=nth(9))
    entry = table.words["m"]
    assert len(entry.survival) == 6 and len(entry.survival_repeat) == 6
    # 第 1 段集中在桶 2（08:00-12:00），故桶 4（16:00-20:00）的 R1 明显低于桶 2，也低于第 2 段的 R2（集中在桶 4）
    assert entry.survival[2] > entry.survival[4]
    assert entry.survival_repeat[4] > entry.survival[4]

    # 同一在场信号下，第 1 段在 21:00 的把握显著低于 09:00；第 2 段走 survival_repeat 而非 survival
    day10 = nth(10)
    morning_p = entry.confidence((), at=T("9:00", day10), day=day10, segment_number=1, survival_beta=0.6)
    evening_p = entry.confidence((), at=T("21:00", day10), day=day10, segment_number=1, survival_beta=0.6)
    seg2_17 = entry.confidence((), at=T("17:00", day10), day=day10, segment_number=2, survival_beta=0.6)
    seg1_17 = entry.confidence((), at=T("17:00", day10), day=day10, segment_number=1, survival_beta=0.6)
    assert morning_p > evening_p
    assert seg2_17 > seg1_17


def test_survival_beta_zero_disables_survival_adjustment() -> None:
    events = [E("A", "7:00", day=nth(k)) for k in range(5)] + [E("m", "9:00", day=nth(k)) for k in range(5)]
    table = train_table(history(events), replace(CONFIG, survival_beta=0.0), through=nth(4))
    entry = table.words["m"]
    day5 = nth(5)
    assert entry.confidence((), at=T("9:00", day5), day=day5, segment_number=1, survival_beta=0.0) == entry.confidence(
        (), at=T("22:00", day5), day=day5, segment_number=1, survival_beta=0.0
    )


def test_reminded_occurrences_never_pollute_survival_curves() -> None:
    """自然生存曲线只统计 ``not segment.reminded``：即便把大量被提醒完成塞进晚间桶，``survival`` 也不向晚间偏移。"""

    base_events = []
    reminded_events = []
    for k in range(8):
        d = nth(k)
        base_events += [E("A", "7:00", day=d), E("m", "9:00", day=d), E("B", "22:00", day=d)]
        # 第 0-3 天自然 9:00；第 4-7 天晚间 21:00 全是被提醒触发
        if k < 4:
            reminded_events += [E("A", "7:00", day=d), E("m", "9:00", day=d), E("B", "22:00", day=d)]
        else:
            reminded_events += [E("A", "7:00", day=d), E("m", "21:00", day=d, reminded=True), E("B", "22:00", day=d)]
    # 对照：把第 4-7 天晚间 21:00 改成自然发生，尾生存桶 5 必然大幅拉高
    natural_late_events = [replace(ev, reminded=False) for ev in reminded_events]
    t_rem = train_table(history(reminded_events), CONFIG, through=nth(7))
    t_nat_late = train_table(history(natural_late_events), CONFIG, through=nth(7))
    assert t_rem.words["m"].survival[5] < t_nat_late.words["m"].survival[5]
    # 无自然第 1 段的词退回用户先验，所有桶值合法在 (0, 1]
    assert all(0.0 < value <= 1.0 for value in t_rem.words["m"].survival)


# ── 日夜同构 6 桶拨钟（训练零纯时钟刻；推理与夜间全段同步跨桶拨钟） ──


def test_serve_only_bucket_clock_adds_zero_training_moments_and_matches_day_and_night() -> None:
    seed = [item for k in range(5) for item in (E("A", "7:00", day=nth(k)), E("w", "9:00", day=nth(k)))]
    day5 = nth(5)
    today = [
        E("A", "9:00", "9:05", day=day5),   # 桶 2：注入 今天做过 A
        E("A", "10:00", "10:05", day=day5), # 重复旧词 A，仍在桶 2：绝不补时刻
        E("A", "13:00", "13:05", day=day5), # 重复旧词 A，跨入桶 3（12:00-16:00）：补记纯时钟刻
        E(None, "17:00", "17:05", day=day5), # 表外事，跨入桶 4（16:00-20:00）：补记纯时钟刻
        E("w", "18:00", "18:05", day=day5), # 结束第 1 段、开第 2 段（18:05，桶 4）
        E("A", "21:00", "21:05", day=day5), # 第 2 段新词 A（桶 5）
        E(None, "22:00", "22:05", day=day5), # 第 2 段表外事，仍在桶 5：绝不补时刻
    ]
    whole = history([*seed, *today])
    table = train_table(whole, CONFIG, through=nth(4))
    calendar = DayCalendar(day5, "工作日")

    # 1. 训练端：零纯时钟刻插入（第 1 段仅有 09:00 开段 + 09:05 今天做过 A）
    trained = [s for s in lane_segments(whole, CONFIG, through=day5)["w"] if s.day == day5]
    assert [m.at.strftime("%H:%M") for m in trained[0].moments] == ["09:00", "09:05"]
    assert [m.at.strftime("%H:%M") for m in trained[1].moments] == ["18:05", "21:05"]

    # 2. 夜间 cut_day：第 1 段在 13:05（桶 3）与 17:05（桶 4）各补记一条 new=() 纯时钟刻
    nightly = cut_day(table, today, calendar, (), CONFIG)["w"]
    assert [(m.at.strftime("%H:%M"), m.new) for m in nightly[0].moments] == [
        ("09:00", nightly[0].moments[0].new),
        ("09:05", (("今天做过", "A"),)),
        ("13:05", ()),
        ("17:05", ()),
    ]
    # 13:05 和 17:05 的 present 不变，但因为桶从 2 -> 3 -> 4，把握随尾生存曲线单调下降
    gm = gate_moments(table.words["w"], nightly[0], survival_beta=table.survival_beta)
    assert gm[1][1] > gm[2][1] > gm[3][1]

    # 3. 日间 open_segments / read_moment 与夜间逐检查点 100% 同构
    entry = table.words["w"]
    for upto_count, expected_moments in ((2, 2), (3, 3), (4, 4)):
        prefix_events = today[:upto_count]
        seg_live = open_segments(table, prefix_events, calendar, CONFIG)["w"]
        assert seg_live.moments == nightly[0].moments[:expected_moments]
        reading = read_moment(table, prefix_events, calendar, CONFIG, "w")
        assert reading is not None
        last = seg_live.moments[-1]
        assert (reading.at, reading.new, reading.present) == (last.at, last.new, last.present)
        assert reading.confidence == entry.confidence(
            last.present, at=last.at, day=day5, segment_number=1, survival_beta=table.survival_beta
        )
        assert reading.without_new == entry.confidence(
            last.without_new, at=last.at, day=day5, segment_number=1, survival_beta=table.survival_beta
        )


def test_stale_cross_segment_overlap_ticks_bucket_clock_without_injecting_today_did() -> None:
    """``NoLeak_B`` + 全段 6 桶拨钟：跨段陈旧交叠事件 ``LONG_X``（09:00–13:00）在第 2 段（11:30，桶 2）完成于桶 3 时，
    绝不注入 ``今天做过 LONG_X``；训练端不拨钟，推理端与夜间 ``cut_day`` 均在 13:00 补记一条 ``new=()`` 纯时钟刻。"""

    seed = [item for k in range(3) for item in (E("A", "7:00", day=nth(k)), E("w", "9:00", day=nth(k)))]
    day3 = nth(3)
    table = train_table(history(seed), CONFIG, through=nth(2))
    calendar = DayCalendar(day3, "工作日")
    today = [E("LONG_X", "9:00", "13:00", day=day3), E("w", "11:20", "11:30", day=day3)]
    ordered = day_occurrences(LANE, today, day3, CONFIG)
    prior = WordPrior.of(table.words["w"])

    # 训练端（advance_progress=False）：第 2 段仅开段 11:30，无 LONG_X 也无 13:00 时钟刻
    train_seg2 = cut_word_day(
        "w", ordered, prior, calendar, (), CONFIG, closed=True, survival_buckets=0, advance_progress=False
    )[1]
    assert [m.at.strftime("%H:%M") for m in train_seg2.moments] == ["11:30"]
    assert ("今天做过", "LONG_X") not in train_seg2.signals

    # 夜间与日间：不注入 LONG_X，但 13:00（桶 3 > 桶 2）补记纯时钟刻
    night_seg2 = cut_day(table, today, calendar, (), CONFIG)["w"][1]
    live_seg2 = open_segments(table, today, calendar, CONFIG)["w"]
    reading = read_moment(table, today, calendar, CONFIG, "w")
    assert live_seg2.moments == night_seg2.moments
    assert [(m.at.strftime("%H:%M"), m.new) for m in night_seg2.moments] == [
        ("11:30", night_seg2.moments[0].new),
        ("13:00", ()),
    ]
    assert ("今天做过", "LONG_X") not in night_seg2.signals
    assert reading is not None and reading.new == () and ("今天做过", "LONG_X") not in reading.present
    assert math.isclose(reading.confidence, reading.without_new)


def test_same_instant_new_word_and_clock_event_share_one_moment() -> None:
    """同一完成时刻既有新词 B 又有重复旧词/表外事跨入新桶时，只记新词那一条，不重复补纯时钟刻。"""

    seed = [item for k in range(3) for item in (E("A", "7:00", day=nth(k)), E("w", "9:00", day=nth(k)))]
    day3 = nth(3)
    table = train_table(history(seed), CONFIG, through=nth(2))
    calendar = DayCalendar(day3, "工作日")
    today = [
        E("A", "8:00", "8:05", day=day3),
        E("A", "12:50", "13:00", day=day3),
        E(None, "12:55", "13:00", day=day3),
        E("B", "12:58", "13:00", day=day3),
    ]
    seg = cut_day(table, today, calendar, (), CONFIG)["w"][0]
    assert [(m.at.strftime("%H:%M"), m.new) for m in seg.moments] == [
        ("08:00", seg.moments[0].new),
        ("08:05", (("今天做过", "A"),)),
        ("13:00", (("今天做过", "B"),)),
    ]
    assert open_segments(table, today, calendar, CONFIG)["w"].moments == seg.moments


# ── 手算精确经验贝叶斯尾生存、长期提醒不冲刷、beta=0 零拨钟、excluded_segments、非整除分桶与 DST ──


def test_hand_calculated_eb_survival_and_seg3_repeat_and_reminded_only_fallback() -> None:
    """严格手算核对 π_user、R_{w,1}、R_{w,2} 数值到 1e-12；验证仅被提醒词回退 π_user、第 3 段复用 survival_repeat。"""

    # Day 0: 首次自然发生（不进训练段）；Day 1 & Day 2: m 第 1 段 09:00(桶2)、第 2 段 17:00(桶4)；r 只有被提醒完成
    events = [
        E("A", "7:00", day=nth(0)),
        E("m", "9:00", day=nth(0)),
        E("r", "9:30", day=nth(0)),
        E("B", "21:00", day=nth(0)),
        # Day 1
        E("A", "7:00", day=nth(1)),
        E("m", "9:00", day=nth(1)),
        E("m", "17:00", day=nth(1)),
        E("r", "13:00", day=nth(1), reminded=True),
        E("B", "21:00", day=nth(1)),
        # Day 2
        E("A", "7:00", day=nth(2)),
        E("m", "9:00", day=nth(2)),
        E("m", "17:00", day=nth(2)),
        E("r", "13:00", day=nth(2), reminded=True),
        E("B", "21:00", day=nth(2)),
    ]
    cfg = WeightsConfig(decay_gamma=0.9, survival_buckets=6, survival_prior_strength=5.0, survival_dirichlet_eps=0.05)
    tbl = train_table(history(events), cfg, through=nth(2))
    # 贡献自然第 1 段 DONE 的词：A(桶1, 100%)、B(桶5, 100%)、m(桶2, 100%)；r 全是 reminded 不贡献
    # 3 个词等权平均：avg = [0, 1/3, 1/3, 0, 0, 1/3]
    denom_u = 1.0 + 6 * 0.05
    avg = [0.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 1.0 / 3.0]
    pi_u = [(a + 0.05) / denom_u for a in avg]
    prior_curve = tail_survival(pi_u)
    assert tbl.words["r"].survival == pytest.approx(prior_curve, abs=1e-12)
    assert tbl.words["r"].survival_repeat == pytest.approx(prior_curve, abs=1e-12)

    # m 第 1 段有效计数：Day 1 权重 0.9 + Day 2 权重 1.0 = 1.9 全在桶 2
    # m 第 2 段有效计数：Day 1 权重 0.9 + Day 2 权重 1.0 = 1.9 全在桶 4
    w_tot = 0.9 + 1.0
    pi_m1 = [((w_tot if b == 2 else 0.0) + 5.0 * pi_u[b]) / (w_tot + 5.0) for b in range(6)]
    pi_m2 = [((w_tot if b == 4 else 0.0) + 5.0 * pi_u[b]) / (w_tot + 5.0) for b in range(6)]
    assert tbl.words["m"].survival == pytest.approx(tail_survival(pi_m1), abs=1e-12)
    assert tbl.words["m"].survival_repeat == pytest.approx(tail_survival(pi_m2), abs=1e-12)
    # segment_number >= 3 与 segment_number == 2 共用 survival_repeat
    d3 = nth(3)
    assert tbl.words["m"].confidence((), at=T("17:00", d3), day=d3, segment_number=3) == tbl.words["m"].confidence(
        (), at=T("17:00", d3), day=d3, segment_number=2
    )


def test_long_run_reminded_days_never_decay_natural_survival_and_are_invariant_to_learn_reminded() -> None:
    """回归 Carbon #2：15 天自然 09:00 + 后续 45 天每天被提醒 09:00，``learn_reminded=True/False`` 下的自然尾生存曲线逐位相等且不被衰减冲刷。"""

    events = []
    for k in range(60):
        d = nth(k)
        events += [E("A", "7:00", day=d), E("m", "9:00", day=d, reminded=k >= 15), E("B", "22:00", day=d)]
    hist = history(events)
    t_on = train_table(hist, replace(CONFIG, learn_reminded=True), through=nth(59))
    t_off = train_table(hist, replace(CONFIG, learn_reminded=False), through=nth(59))
    assert t_on.words["m"].survival == t_off.words["m"].survival
    assert t_on.words["m"].survival_repeat == t_off.words["m"].survival_repeat
    # 晚间桶 5 仍保持低尾生存（< 0.20），绝不会退化回用户先验（> 0.30）
    assert t_on.words["m"].survival[5] < 0.20


def test_survival_beta_zero_emits_no_phantom_clock_moments_day_or_night() -> None:
    """回归 Helium/Carbon #6：``survival_beta=0.0`` 停用生存项时，``cut_day`` / ``open_segments`` / ``read_moment`` 均不插入 ``new=()`` 纯时钟刻。"""

    seed = [item for k in range(4) for item in (E("A", "7:00", day=nth(k)), E("w", "9:00", day=nth(k)))]
    day4 = nth(4)
    table = train_table(history(seed), replace(CONFIG, survival_beta=0.0), through=nth(3))
    today = [
        E("A", "9:00", "9:05", day=day4),
        E("A", "13:00", "13:05", day=day4),
        E(None, "17:00", "17:05", day=day4),
    ]
    cal = DayCalendar(day4, "工作日")
    night_seg = cut_day(table, today, cal, (), CONFIG)["w"][0]
    live_seg = open_segments(table, today, cal, CONFIG)["w"]
    reading = read_moment(table, today, cal, CONFIG, "w")
    assert [m.at.strftime("%H:%M") for m in night_seg.moments] == ["09:00", "09:05"]
    assert live_seg.moments == night_seg.moments
    assert reading is not None and reading.at == T("9:05", day4) and reading.new == (("今天做过", "A"),)


def test_hour_bucket_exact_integer_boundaries_and_validation() -> None:
    """回归 Codex P2-1 / Carbon #5：15/30 桶精确整点边界无浮点漂移，拒绝 naive datetime 与非法 pmf。"""

    assert hour_bucket(T("4:48", D1), D1, 15) == 3
    assert hour_bucket(T("2:24", D1), D1, 30) == 3
    with pytest.raises(ValueError):
        hour_of(datetime(2026, 3, 2, 8, 0), D1)
    with pytest.raises(ValueError):
        tail_survival([float("nan"), 0.5])
    with pytest.raises(ValueError):
        tail_survival([-0.1, 0.5])


def test_excluded_segments_mask_training_only_without_changing_cut_day() -> None:
    events = []
    for k in range(4):
        d = nth(k)
        events += [E("A", "8:00", day=d), E("w", "10:00", day=d), E("B", "14:00", day=d)]
    base = history(events)
    masked = replace(base, excluded_segments=frozenset({(nth(2), "w", 1)}))
    segs_base = lane_segments(base, CONFIG, through=nth(3))["w"]
    segs_masked = lane_segments(masked, CONFIG, through=nth(3))["w"]
    assert next(s for s in segs_base if s.day == nth(2) and s.number == 1).answer is Answer.DONE
    assert next(s for s in segs_masked if s.day == nth(2) and s.number == 1).answer is Answer.UNKNOWN
    assert train_table(base, CONFIG, through=nth(3)).words["w"].bias != train_table(masked, CONFIG, through=nth(3)).words["w"].bias


def test_dst_fall_back_and_spring_forward_use_true_utc_durations() -> None:
    """回归 DST 夏令时回拨与春季跳变：真实经过时长、合并窗口、事件校验与未完成段空白判定均按真实 UTC 时刻。"""

    ny = ZoneInfo("America/New_York")
    # 2026-11-01 回拨：01:50 EDT(fold=0, 05:50Z) -> 01:10 EST(fold=1, 06:10Z) 真实经过 20 分钟
    fall_day = date(2026, 11, 1)
    t_start = datetime(2026, 11, 1, 1, 50, tzinfo=ny, fold=0)
    t_end = datetime(2026, 11, 1, 1, 10, tzinfo=ny, fold=1)
    ev = Event("w", LANE, fall_day, t_start, t_end)
    assert ev.started_at == t_start and ev.last_seen == t_end
    # 01:50 fold=0 (05:50Z) 与 01:40 fold=1 (06:40Z) 真实相隔 50 分钟 > 45 分钟，不应错误合并
    t_later = datetime(2026, 11, 1, 1, 40, tzinfo=ny, fold=1)
    merged = day_occurrences(LANE, [Event("w", LANE, fall_day, t_start, t_start), Event("w", LANE, fall_day, t_later, t_later)], fall_day, CONFIG)
    assert len(merged) == 2 and merged[0].started_at == t_start and merged[1].started_at == t_later

    # 2026-03-08 春季跳变：01:30 EST(06:30Z) -> 03:30 EDT(07:30Z) 真实 60 分钟；空白 [01:40, 03:20] 真实仅 40 分钟 → 仍是在场 NOT_DONE
    spring_day = date(2026, 3, 8)
    s0 = datetime(2026, 3, 8, 1, 30, tzinfo=ny)
    s1 = datetime(2026, 3, 8, 3, 30, tzinfo=ny)
    gap = Unseen(LANE, datetime(2026, 3, 8, 1, 40, tzinfo=ny), datetime(2026, 3, 8, 3, 20, tzinfo=ny))
    prior = WordPrior((spring_day - timedelta(days=1),), spring_day - timedelta(days=1), 1.0, spring_day - timedelta(days=5))
    ordered = day_occurrences(LANE, [Event("A", LANE, spring_day, s0, s0), Event("B", LANE, spring_day, s1, s1)], spring_day, CONFIG)
    seg = cut_word_day("w", ordered, prior, DayCalendar(spring_day, "休息日"), [gap], CONFIG, closed=True)[0]
    assert seg.answer is Answer.NOT_DONE


def test_bucket_clock_tracks_current_bucket_after_wall_clock_drop_and_huge_dir_eps_never_overflows() -> None:
    """回归 Carbon #1 与 #3：跨时区偏移西移（+09:00→+08:00）导致桶号从 3 降到 2 再回到 3 时仍补记时钟刻；极端 ``dir_eps=1e308`` 不溢出。"""

    seed = [item for k in range(3) for item in (E("A", "7:00", day=nth(k)), E("w", "9:00", day=nth(k)))]
    day3 = nth(3)
    tbl = train_table(history(seed), CONFIG, through=nth(2))
    tz9, tz8 = timezone(timedelta(hours=9)), timezone(timedelta(hours=8))
    # 12:10+09:00 (03:10Z, 桶3) → 11:30+08:00 (03:30Z, 桶2) → 12:20+08:00 (04:20Z, 桶3, 表外事)
    ev_shift = [
        Event("A", LANE, day3, datetime(2026, 3, 5, 12, 5, tzinfo=tz9), datetime(2026, 3, 5, 12, 10, tzinfo=tz9)),
        Event("B", LANE, day3, datetime(2026, 3, 5, 11, 25, tzinfo=tz8), datetime(2026, 3, 5, 11, 30, tzinfo=tz8)),
        Event(None, LANE, day3, datetime(2026, 3, 5, 12, 15, tzinfo=tz8), datetime(2026, 3, 5, 12, 20, tzinfo=tz8)),
    ]
    cal = DayCalendar(day3, "工作日")
    night_seg = cut_day(tbl, ev_shift, cal, (), CONFIG)["w"][0]
    live_seg = open_segments(tbl, ev_shift, cal, CONFIG)["w"]
    assert live_seg.moments == night_seg.moments
    assert night_seg.moments[-1].at == datetime(2026, 3, 5, 12, 20, tzinfo=tz8)
    assert night_seg.moments[-1].new == ()

    huge_tbl = train_table(history(seed), replace(CONFIG, survival_dirichlet_eps=1e308), through=nth(2))
    assert huge_tbl.words["w"].survival[0] == pytest.approx(1.0)


def test_reminded_dst_fallback_zero_width_already_done_and_simultaneous_utc_bucket_advance() -> None:
    """回归 Carbon Bug 1/4 + Codex Block 39：
    1. DST 回拨歧义小时（fold=0 自然 vs fold=1 被提醒）下 ``mark_reminded`` 按 UTC 区分绝不错标或吞标；
    2. 0 宽末段收到显式「已做」反馈时 ``already_done_segments`` 正确屏蔽训练段为 UNKNOWN；
    3. 同一 UTC 结束时刻多条非目标完成事件存在东移时区偏移时，拨钟取最大桶号不丢桶进位。"""

    from habitus.scene.weights.gate_model import SaidFeedback
    from habitus.scene.weights.reminded import already_done_segments, mark_reminded

    # 1. PEP 495 DST 回拨：01:30 EDT(05:30Z, 自然) vs 01:30 EST(06:30Z, 05:50Z 提醒后)
    ny = ZoneInfo("America/New_York")
    fall_day = date(2026, 11, 1)
    t0 = datetime(2026, 11, 1, 1, 30, tzinfo=ny, fold=0)
    t1 = datetime(2026, 11, 1, 1, 30, tzinfo=ny, fold=1)
    said_dst = {
        fall_day: {
            "w": [
                (
                    datetime(2026, 11, 1, 1, 50, tzinfo=ny, fold=0),
                    datetime(2026, 11, 1, 1, 51, tzinfo=ny, fold=0),
                )
            ]
        }
    }
    marked = mark_reminded([Event("w", LANE, fall_day, t0, t0), Event("w", LANE, fall_day, t1, t1)], said_dst, window_seconds=2700)
    assert [ev.reminded for ev in marked] == [False, True]

    # 2. 0 宽末段（当天最后事件为 w 10:00..10:10）在 10:10 发出提醒并收到「已做」→ 屏蔽 (d, 'w', 2)
    d = nth(2)
    evs_zero = [Event("A", LANE, d, T("8:00", d), T("8:10", d)), Event("w", LANE, d, T("10:00", d), T("10:10", d))]
    said_z = {d: {"w": [(T("10:10", d), T("10:10", d))]}}
    fb_z = {d: {"w": [(SaidFeedback("已做", "option", T("10:11", d)),)]}}
    assert already_done_segments(evs_zero, said_z, fb_z, window_seconds=2700) == frozenset({(d, "w", 2)})

    # 3. 同一 UTC 05:00Z：重复词 A（+00:00 桶 1）与表外事件（+08:00 13:00 桶 3）同时完成，必须补记桶 3 纯时钟刻
    tz0, tz8 = UTC, timezone(timedelta(hours=8))
    seed = [item for k in range(3) for item in (E("A", "7:00", day=nth(k)), E("w", "9:00", day=nth(k)))]
    tbl = train_table(history(seed), CONFIG, through=nth(2))
    d3 = nth(3)
    same_utc = [
        Event("A", LANE, d3, datetime(2026, 3, 5, 4, 10, tzinfo=tz0), datetime(2026, 3, 5, 4, 20, tzinfo=tz0)),
        Event("A", LANE, d3, datetime(2026, 3, 5, 4, 55, tzinfo=tz0), datetime(2026, 3, 5, 5, 0, tzinfo=tz0)),
        Event(None, LANE, d3, datetime(2026, 3, 5, 12, 58, tzinfo=tz8), datetime(2026, 3, 5, 13, 0, tzinfo=tz8)),
    ]
    seg_out = cut_day(tbl, same_utc, DayCalendar(d3, "工作日"), (), CONFIG)["w"][0]
    assert seg_out.moments[-1].at == datetime(2026, 3, 5, 13, 0, tzinfo=tz8) and seg_out.moments[-1].new == ()
