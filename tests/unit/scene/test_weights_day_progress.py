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


def test_morning_habit_decays_in_evening_and_seg2_uses_independent_repeat_curve() -> None:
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
    assert entry.survival[2] > entry.survival[4]
    assert entry.survival_repeat[4] > entry.survival[4]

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
    base_events = []
    reminded_events = []
    for k in range(8):
        d = nth(k)
        base_events += [E("A", "7:00", day=d), E("m", "9:00", day=d), E("B", "22:00", day=d)]
        if k < 4:
            reminded_events += [E("A", "7:00", day=d), E("m", "9:00", day=d), E("B", "22:00", day=d)]
        else:
            reminded_events += [E("A", "7:00", day=d), E("m", "21:00", day=d, reminded=True), E("B", "22:00", day=d)]
    natural_late_events = [replace(ev, reminded=False) for ev in reminded_events]
    t_rem = train_table(history(reminded_events), CONFIG, through=nth(7))
    t_nat_late = train_table(history(natural_late_events), CONFIG, through=nth(7))
    assert t_rem.words["m"].survival[5] < t_nat_late.words["m"].survival[5]
    assert all(0.0 < value <= 1.0 for value in t_rem.words["m"].survival)


def test_serve_only_bucket_clock_adds_zero_training_moments_and_matches_day_and_night() -> None:
    seed = [item for k in range(5) for item in (E("A", "7:00", day=nth(k)), E("w", "9:00", day=nth(k)))]
    day5 = nth(5)
    today = [
        E("A", "9:00", "9:05", day=day5),
        E("A", "10:00", "10:05", day=day5),
        E("A", "13:00", "13:05", day=day5),
        E(None, "17:00", "17:05", day=day5),
        E("w", "18:00", "18:05", day=day5),
        E("A", "21:00", "21:05", day=day5),
        E(None, "22:00", "22:05", day=day5),
    ]
    whole = history([*seed, *today])
    table = train_table(whole, CONFIG, through=nth(4))
    calendar = DayCalendar(day5, "工作日")

    trained = [s for s in lane_segments(whole, CONFIG, through=day5)["w"] if s.day == day5]
    assert [m.at.strftime("%H:%M") for m in trained[0].moments] == ["09:00", "09:05"]
    assert [m.at.strftime("%H:%M") for m in trained[1].moments] == ["18:05", "21:05"]

    nightly = cut_day(table, today, calendar, (), CONFIG)["w"]
    assert [(m.at.strftime("%H:%M"), m.new) for m in nightly[0].moments] == [
        ("09:00", nightly[0].moments[0].new),
        ("09:05", (("今天做过", "A"),)),
        ("13:05", ()),
        ("17:05", ()),
    ]
    gm = gate_moments(table.words["w"], nightly[0], survival_beta=table.survival_beta)
    assert gm[1][1] > gm[2][1] > gm[3][1]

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
    seed = [item for k in range(3) for item in (E("A", "7:00", day=nth(k)), E("w", "9:00", day=nth(k)))]
    day3 = nth(3)
    table = train_table(history(seed), CONFIG, through=nth(2))
    calendar = DayCalendar(day3, "工作日")
    today = [E("LONG_X", "9:00", "13:00", day=day3), E("w", "11:20", "11:30", day=day3)]
    ordered = day_occurrences(LANE, today, day3, CONFIG)
    prior = WordPrior.of(table.words["w"])

    train_seg2 = cut_word_day(
        "w", ordered, prior, calendar, (), CONFIG, closed=True, survival_buckets=0, advance_progress=False
    )[1]
    assert [m.at.strftime("%H:%M") for m in train_seg2.moments] == ["11:30"]
    assert ("今天做过", "LONG_X") not in train_seg2.signals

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


def test_hand_calculated_eb_survival_and_seg3_repeat_and_reminded_only_fallback() -> None:
    events = [
        E("A", "7:00", day=nth(0)),
        E("m", "9:00", day=nth(0)),
        E("r", "9:30", day=nth(0)),
        E("B", "21:00", day=nth(0)),
        E("A", "7:00", day=nth(1)),
        E("m", "9:00", day=nth(1)),
        E("m", "17:00", day=nth(1)),
        E("r", "13:00", day=nth(1), reminded=True),
        E("B", "21:00", day=nth(1)),
        E("A", "7:00", day=nth(2)),
        E("m", "9:00", day=nth(2)),
        E("m", "17:00", day=nth(2)),
        E("r", "13:00", day=nth(2), reminded=True),
        E("B", "21:00", day=nth(2)),
    ]
    cfg = WeightsConfig(decay_gamma=0.9, survival_buckets=6, survival_prior_strength=5.0, survival_dirichlet_eps=0.05)
    tbl = train_table(history(events), cfg, through=nth(2))
    denom_u = 1.0 + 6 * 0.05
    avg = [0.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 1.0 / 3.0]
    pi_u = [(a + 0.05) / denom_u for a in avg]
    prior_curve = tail_survival(pi_u)
    assert tbl.words["r"].survival == pytest.approx(prior_curve, abs=1e-12)
    assert tbl.words["r"].survival_repeat == pytest.approx(prior_curve, abs=1e-12)

    w_tot = 0.9 + 1.0
    pi_m1 = [((w_tot if b == 2 else 0.0) + 5.0 * pi_u[b]) / (w_tot + 5.0) for b in range(6)]
    pi_m2 = [((w_tot if b == 4 else 0.0) + 5.0 * pi_u[b]) / (w_tot + 5.0) for b in range(6)]
    assert tbl.words["m"].survival == pytest.approx(tail_survival(pi_m1), abs=1e-12)
    assert tbl.words["m"].survival_repeat == pytest.approx(tail_survival(pi_m2), abs=1e-12)
    d3 = nth(3)
    assert tbl.words["m"].confidence((), at=T("17:00", d3), day=d3, segment_number=3) == tbl.words["m"].confidence(
        (), at=T("17:00", d3), day=d3, segment_number=2
    )


def test_long_run_reminded_days_never_decay_natural_survival_and_are_invariant_to_learn_reminded() -> None:
    events = []
    for k in range(60):
        d = nth(k)
        events += [E("A", "7:00", day=d), E("m", "9:00", day=d, reminded=k >= 15), E("B", "22:00", day=d)]
    hist = history(events)
    t_on = train_table(hist, replace(CONFIG, learn_reminded=True), through=nth(59))
    t_off = train_table(hist, replace(CONFIG, learn_reminded=False), through=nth(59))
    assert t_on.words["m"].survival == t_off.words["m"].survival
    assert t_on.words["m"].survival_repeat == t_off.words["m"].survival_repeat
    assert t_on.words["m"].survival[5] < 0.20


def test_survival_beta_zero_emits_no_phantom_clock_moments_day_or_night() -> None:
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
    ny = ZoneInfo("America/New_York")
    fall_day = date(2026, 11, 1)
    t_start = datetime(2026, 11, 1, 1, 50, tzinfo=ny, fold=0)
    t_end = datetime(2026, 11, 1, 1, 10, tzinfo=ny, fold=1)
    ev = Event("w", LANE, fall_day, t_start, t_end)
    assert ev.started_at == t_start and ev.last_seen == t_end
    t_later = datetime(2026, 11, 1, 1, 40, tzinfo=ny, fold=1)
    merged = day_occurrences(LANE, [Event("w", LANE, fall_day, t_start, t_start), Event("w", LANE, fall_day, t_later, t_later)], fall_day, CONFIG)
    assert len(merged) == 2 and merged[0].started_at == t_start and merged[1].started_at == t_later

    spring_day = date(2026, 3, 8)
    s0 = datetime(2026, 3, 8, 1, 30, tzinfo=ny)
    s1 = datetime(2026, 3, 8, 3, 30, tzinfo=ny)
    gap = Unseen(LANE, datetime(2026, 3, 8, 1, 40, tzinfo=ny), datetime(2026, 3, 8, 3, 20, tzinfo=ny))
    prior = WordPrior((spring_day - timedelta(days=1),), spring_day - timedelta(days=1), 1.0, spring_day - timedelta(days=5))
    ordered = day_occurrences(LANE, [Event("A", LANE, spring_day, s0, s0), Event("B", LANE, spring_day, s1, s1)], spring_day, CONFIG)
    seg = cut_word_day("w", ordered, prior, DayCalendar(spring_day, "休息日"), [gap], CONFIG, closed=True)[0]
    assert seg.answer is Answer.NOT_DONE


def test_bucket_clock_tracks_current_bucket_after_wall_clock_drop_and_huge_dir_eps_never_overflows() -> None:
    seed = [item for k in range(3) for item in (E("A", "7:00", day=nth(k)), E("w", "9:00", day=nth(k)))]
    day3 = nth(3)
    tbl = train_table(history(seed), CONFIG, through=nth(2))
    tz9, tz8 = timezone(timedelta(hours=9)), timezone(timedelta(hours=8))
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
    from habitus.scene.weights.gate_model import SaidFeedback
    from habitus.scene.weights.reminded import already_done_segments, mark_reminded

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

    d = nth(2)
    evs_zero = [Event("A", LANE, d, T("8:00", d), T("8:10", d)), Event("w", LANE, d, T("10:00", d), T("10:10", d))]
    said_z = {d: {"w": [(T("10:10", d), T("10:10", d))]}}
    fb_z = {d: {"w": [(SaidFeedback("已做", "option", T("10:11", d)),)]}}
    assert already_done_segments(evs_zero, said_z, fb_z, window_seconds=2700) == frozenset({(d, "w", 2)})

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
