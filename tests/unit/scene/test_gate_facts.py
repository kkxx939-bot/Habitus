"""切出来的段 + 那天的权重表 → 门禁"一段的事实"（裁定 128、130）：每个时刻的把握、自然做过几次、答案（被提醒才做的段是
"做了"）、表里没有的词只数段数；
"说了"按到线时刻落到这件事"开段不晚于它的最后一段"，落不进、落进一开段就结束的段、同一段落进第二条的都数进 ``unplaced``。

造的一天（线以外的数不重要）：A 8:00、w 10:00（一开始就做完）、B 11:00。w 切成两段：第 1 段 8:00–10:00 做了，第 2 段
10:00–11:00 没做（第 2 段从 w 做完那一刻开，正好等于第 1 段的结束）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from habitus.scene.weights import (
    Answer,
    DayCalendar,
    Event,
    Segment,
    WeightsConfig,
    WeightTable,
    WordEntry,
    cut_day,
)
from habitus.scene.weights.gate_facts import DayFacts, gate_facts_of_day, gate_moments, landing
from habitus.scene.weights.gate_model import SaidFeedback, SaidMoment

CST = timezone(timedelta(hours=8))
LANE = "session"
D1 = date(2026, 3, 2)  # 周一
D0 = D1 - timedelta(days=1)
CONFIG = WeightsConfig(
    merge_window_seconds=2700,
    gap_bands=(1, 8, 17, 33),
    learn_reminded=True,
)
#: 常数项 1.0 的把握（≈ 0.731），不低于默认校准基准线 0.70。
HIGH = 1.0 / (1.0 + math.exp(-1.0))


def T(clock: str, day: date = D1) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=CST)


def E(
    word: str,
    clock: str,
    last: str | None = None,
    *,
    reminded: bool = False,
    parents: tuple[str, ...] = (),
) -> Event:
    return Event(
        word=word,
        lane=LANE,
        day=D1,
        started_at=T(clock),
        last_seen=T(last or clock),
        reminded=reminded,
        parents=parents,
    )


def entry(
    word: str, *, bias: float = 0.0, weights: Mapping[tuple[str, ...], float] | None = None, natural: int = 20
) -> WordEntry:
    """一个早就自然发生过、昨天也做过的词。"""

    return WordEntry(
        word=word,
        bias=bias,
        weights=dict(weights or {}),
        presence={},
        natural_count=natural,
        usual_per_day=1.0,
        last_day=D0,
        recent_days=(D0,),
        first_natural=D0 - timedelta(days=30),
    )


def table(*entries: WordEntry, through: date = D0) -> WeightTable:
    return WeightTable(
        lane=LANE,
        through=through,
        l2=4.0,
        bias_l2=0.25,
        decay_gamma=0.93,
        ccd_sweeps=30,
        survival_buckets=6,
        survival_beta=0.6,
        words={item.word: item for item in entries},
    )


CALENDAR = DayCalendar(day=D1, day_type="工作日")


def cut_of(weights: WeightTable, events: Sequence[Event]) -> Mapping[str, tuple[Segment, ...]]:
    return cut_day(weights, events, CALENDAR, (), CONFIG)


def facts(
    weights: WeightTable, events: Sequence[Event], said: Mapping[str, Sequence[SaidMoment]] | None = None
) -> DayFacts:
    return gate_facts_of_day(weights, cut_of(weights, events), said or {})


DAY = [E("A", "8:00"), E("w", "10:00"), E("B", "11:00")]


def _said_numbers(found: DayFacts, word: str = "w") -> list[int]:
    return [item.number for item in found.segments if item.word == word and item.said]


# ── 每一栏的来源 ─────────────────────────────────────────────────────


def test_each_moment_confidence_is_the_entry_confidence_of_what_is_present() -> None:
    w = entry("w", bias=-0.5, weights={("今天做过", "A"): 1.5})
    weights = table(w)
    cut = cut_of(weights, DAY)
    found = gate_facts_of_day(weights, cut, {})
    for segment in cut["w"]:
        expected = tuple(
            (
                moment.at,
                w.confidence(
                    moment.present,
                    at=moment.at,
                    day=segment.day,
                    segment_number=segment.number,
                    survival_beta=weights.survival_beta,
                ),
            )
            for moment in segment.moments
        )
        assert gate_moments(w, segment, survival_beta=weights.survival_beta) == expected
        (fact,) = [item for item in found.segments if item.number == segment.number]
        assert fact.moments == expected
        assert len(fact.moments) == len(segment.moments)  # 全部时刻，不压缩
    first = next(item for item in found.segments if item.number == 1)
    assert len({confidence for _, confidence in first.moments}) > 1


def test_the_segment_fields_come_from_the_cut_and_the_count_from_that_days_table() -> None:
    weights = table(entry("w", natural=7))
    cut = cut_of(weights, DAY)
    found = gate_facts_of_day(weights, cut, {})
    assert [(item.word, item.number) for item in found.segments] == [("w", 1), ("w", 2)]
    for fact, segment in zip(found.segments, cut["w"], strict=True):
        assert (fact.day, fact.number, fact.opened_at, fact.ended_at, fact.answer) == (
            D1,
            segment.number,
            segment.started_at,
            segment.ended_at,
            segment.answer,
        )
        assert fact.natural_count == 7
        assert fact.said is False
    assert [item.answer for item in found.segments] == [Answer.DONE, Answer.NOT_DONE]
    assert (found.segments[0].opened_at, found.segments[0].ended_at) == (T("8:00"), T("10:00"))
    assert (found.segments[1].opened_at, found.segments[1].ended_at) == (T("10:00"), T("11:00"))


@pytest.mark.parametrize("learn", [True, False])
def test_a_reminded_segment_is_done_for_the_gate_whatever_the_switch_and_below_done_stays_unknown(learn: bool) -> None:
    """裁定 130：门禁的"做了"不管有没有被提醒——段上的事实 ``reminded`` 为真就给"做了"，开关两种取值都一样；下级做了的段
    仍是段的答案"不知道"。"""

    config = replace(CONFIG, learn_reminded=learn)
    weights = table(entry("w"))
    events = [E("A", "8:00"), E("w", "10:00", reminded=True), E("B", "11:00")]
    cut = cut_day(weights, events, CALENDAR, (), config)
    assert (cut["w"][0].answer, cut["w"][0].reminded) == (Answer.DONE if learn else Answer.UNKNOWN, True)
    reminded = gate_facts_of_day(weights, cut, {})
    assert reminded.segments[0].answer is Answer.DONE
    below_events = [E("A", "8:00"), E("c", "9:00", "9:10", parents=("w",)), E("B", "10:20")]
    below = gate_facts_of_day(weights, cut_day(weights, below_events, CALENDAR, (), config), {})
    assert below.segments[0].answer is Answer.UNKNOWN
    assert (below.segments[0].opened_at, below.segments[0].ended_at) == (T("8:00"), T("9:00"))


def test_words_not_in_the_table_are_only_counted() -> None:
    found = facts(table(entry("w")), DAY)
    assert {item.word for item in found.segments} == {"w"}
    # A、B 不在表里，各切出一段（今天做过的词的第一次自然发生那天，到第一次做完为止的段不要）
    assert found.unlisted == 2
    assert found.unplaced == 0
    empty = facts(table(), DAY)
    # w 也不在表里：今天是它第一次自然发生，第 1 段不要，剩第 2 段
    assert (empty.segments, empty.unlisted) == ((), 3)


# ── "说了"落到哪一段 ─────────────────────────────────────────────────


def test_a_said_moment_inside_a_segment_lands_there() -> None:
    found = facts(table(entry("w")), DAY, {"w": [(T("9:00"), T("9:00"))]})
    assert (_said_numbers(found), found.unplaced) == ([1], 0)


def test_a_said_moment_exactly_at_the_opening_lands_in_that_segment() -> None:
    found = facts(table(entry("w")), DAY, {"w": [(T("8:00"), T("8:00"))]})
    assert (_said_numbers(found), found.unplaced) == ([1], 0)


def test_a_moment_that_ends_one_segment_and_opens_the_next_lands_in_the_next() -> None:
    found = facts(table(entry("w")), DAY, {"w": [(T("10:00"), T("10:00"))]})
    assert (_said_numbers(found), found.unplaced) == ([2], 0)


def test_a_moment_at_the_end_of_the_last_segment_still_lands_in_it() -> None:
    """当天最后一段的结束 = 当天最后所见；那一刻到线说了的落回这一段（"开段 ≤ t < 结束"会落不进）。"""

    found = facts(table(entry("w")), DAY, {"w": [(T("11:00"), T("11:00"))]})
    assert (_said_numbers(found), found.unplaced) == ([2], 0)


def test_a_moment_before_any_segment_opens_cannot_land() -> None:
    found = facts(table(entry("w")), DAY, {"w": [(T("7:00"), T("7:00"))]})
    assert (_said_numbers(found), found.unplaced) == ([], 1)


def test_a_moment_landing_in_a_segment_that_ends_as_it_opens_is_unplaced() -> None:
    """w 9:00 做完、下级 c 9:00 开始（9:10 做完）：w 第 2 段 9:00 开、9:00 就结束，第 3 段 9:10 才开。"""

    events = [E("A", "8:00"), E("w", "9:00"), E("c", "9:00", "9:10", parents=("w",)), E("B", "10:20")]
    weights = table(entry("w"))
    spans = [(item.number, item.started_at, item.ended_at) for item in cut_of(weights, events)["w"]]
    assert spans == [(1, T("8:00"), T("9:00")), (2, T("9:00"), T("9:00")), (3, T("9:10"), T("10:20"))]
    found = facts(weights, events, {"w": [(T("9:00"), T("9:00")), (T("9:05"), T("9:05"))]})
    assert (_said_numbers(found), found.unplaced) == ([], 2)


def test_a_second_moment_landing_in_the_same_segment_is_unplaced() -> None:
    found = facts(table(entry("w")), DAY, {"w": [(T("9:30"), T("9:30")), (T("8:30"), T("8:30"))]})
    assert (_said_numbers(found), found.unplaced) == ([1], 1)


def test_a_said_word_without_listed_segments_is_unplaced() -> None:
    found = facts(table(entry("w")), DAY, {"A": [(T("9:00"), T("9:00"))], "z": [(T("9:00"), T("9:00"))]})
    assert (found.unplaced, [item for item in found.segments if item.said]) == (2, [])


def test_landing_picks_the_last_segment_opened_no_later_than_the_moment() -> None:
    spans = [(1, T("8:00")), (2, T("10:00")), (3, T("10:00")), (4, T("12:00"))]
    assert landing(spans, T("7:59")) is None
    assert landing(spans, T("8:00")) == 1
    assert landing(spans, T("9:59")) == 1
    assert landing(spans, T("10:00")) == 3
    assert landing(spans, T("23:00")) == 4
    assert landing(spans[::-1], T("10:30")) == 3
    assert landing([], T("10:00")) is None


# ── "说了"带取走时刻：落段照旧按到线时刻，取走时刻只定"取走时他已经开口去做了"（规格第 24a 条） ─────


def _flags(found: DayFacts, word: str = "w") -> dict[int, bool]:
    return {item.number: item.said_after_start for item in found.segments if item.word == word and item.said}


def test_taken_before_the_segment_ends_is_not_after_start() -> None:
    found = facts(table(entry("w")), DAY, {"w": [(T("9:00"), T("9:59"))]})
    assert (_flags(found), found.unplaced) == ({1: False}, 0)


def test_taken_exactly_when_he_starts_is_after_start() -> None:
    found = facts(table(entry("w")), DAY, {"w": [(T("9:00"), T("10:00"))]})
    assert (_flags(found), found.unplaced) == ({1: True}, 0)


def test_taken_later_than_the_end_still_lands_by_the_reach_moment_and_is_after_start() -> None:
    """取走时刻 10:30 落在第 2 段里，但落段只看到线时刻 9:00：仍是第 1 段。"""

    found = facts(table(entry("w")), DAY, {"w": [(T("9:00"), T("10:30"))]})
    assert (_flags(found), found.unplaced) == ({1: True}, 0)


def test_a_segment_he_never_did_is_not_after_start_however_late_it_is_taken() -> None:
    """第 2 段没做，结束是当天最后所见 11:00；23:00 才取走也不是这一格。"""

    found = facts(table(entry("w")), DAY, {"w": [(T("10:30"), T("23:00"))]})
    assert (_flags(found), found.unplaced) == ({2: False}, 0)


def test_a_segment_with_an_unknown_answer_is_not_after_start() -> None:
    """下级 c 9:00 开始做（9:10 做完），w 的第 1 段被它结束、答案不知道；10:30 才取走也不是这一格。"""

    events = [E("A", "8:00"), E("c", "9:00", "9:10", parents=("w",)), E("B", "11:00")]
    found = facts(table(entry("w")), events, {"w": [(T("8:30"), T("10:30"))]})
    assert found.segments[0].answer is Answer.UNKNOWN
    assert _flags(found) == {1: False}


def test_unsaid_segments_are_not_after_start() -> None:
    found = facts(table(entry("w")), DAY)
    assert [item.said_after_start for item in found.segments] == [False, False]


def test_each_said_segment_hands_out_the_reach_moment_that_landed_in_it() -> None:
    """落进来的那一条的到线时刻按（词，段号）交出来；挂不上的不交。"""

    found = facts(
        table(entry("w")),
        DAY,
        {"w": [(T("9:30"), T("9:31")), (T("9:40"), T("9:41")), (T("7:00"), T("7:01")), (T("10:20"), T("10:21"))]},
    )
    assert found.reached == {("w", 1): T("9:30"), ("w", 2): T("10:20")}
    assert found.unplaced == 2
    assert facts(table(entry("w")), DAY).reached == {}


def test_feedback_aligns_by_said_index_ignoring_unplaced_moments() -> None:
    """显式反馈按 ``said`` 下标挂到实际落段的段上；挂不上的条目对应的反馈不串位。"""

    fb0 = (SaidFeedback("负", "option", T("9:35")),)
    fb_unplaced = (SaidFeedback("正", "option", T("9:45")),)
    fb_early = (SaidFeedback("正", "model", T("7:05")),)
    fb2 = (SaidFeedback("已做", "option", T("10:25")),)
    found = gate_facts_of_day(
        table(entry("w")),
        cut_of(table(entry("w")), DAY),
        {"w": [(T("9:30"), T("9:31")), (T("9:40"), T("9:41")), (T("7:00"), T("7:01")), (T("10:20"), T("10:21"))]},
        feedback={"w": [fb0, fb_unplaced, fb_early, fb2]},
    )
    by_num = {item.number: item for item in found.segments}
    assert by_num[1].feedback == fb0
    assert by_num[2].feedback == fb2


def test_unlisted_word_unplaced_feedback_enforces_collision_and_late_cutoff() -> None:
    """回归 Helium P1：不在权重表但出现在 ``cut`` 里的词，未挂段显式「负」仍必须受撞车（取走>=结束）与晚到回应（at>=结束）约束。"""

    # 表为空，但 cut 中有 w 的第 2 段：w 第一次在 08:00（首次自然段丢弃），第 2 段 08:00-10:00 DONE
    events = [E("w", "8:00"), E("A", "9:00"), E("w", "10:00"), E("B", "11:00")]
    cut = cut_of(table(), events)
    assert len(cut["w"]) == 2 and cut["w"][0].answer is Answer.DONE and cut["w"][0].ended_at == T("10:00")
    # 正常事前「负」保留
    ok = gate_facts_of_day(
        table(), cut, {"w": [(T("9:00"), T("9:20"))]}, feedback={"w": [(SaidFeedback("负", "option", T("9:25")),)]}
    )
    assert len(ok.unplaced_feedback) == 1
    # 撞车（取走 10:05 >= 10:00）：必须滤掉
    coll = gate_facts_of_day(
        table(), cut, {"w": [(T("9:00"), T("10:05"))]}, feedback={"w": [(SaidFeedback("负", "option", T("10:06")),)]}
    )
    assert coll.unplaced_feedback == ()
    # 晚到「负」（at 10:05 >= 10:00 on DONE）：必须滤掉
    late = gate_facts_of_day(
        table(), cut, {"w": [(T("9:00"), T("9:20"))]}, feedback={"w": [(SaidFeedback("负", "option", T("10:05")),)]}
    )
    assert late.unplaced_feedback == ()
