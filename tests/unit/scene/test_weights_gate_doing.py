"""白天判的"他正在做的不挂"（裁定 131）：这个词自己、或它的下级（``parents`` 里有它）在 ``events`` 或 ``active`` 里有一条
此刻已开始（``started_at <= now``）且最后所见距此刻不超过窗口秒（两头都含，覆盖进行中与刚结束在窗口内；未来开始的不算）；
统一换成 UTC 按真实经过的秒数比。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from habitus.scene.weights import Event, WeightsError
from habitus.scene.weights.gate import ActiveSpan, doing_now

CST = timezone(timedelta(hours=8))
X, Y, Z = "s-k0005", "s-k0002", "s-k0004"
WINDOW = 45 * 60


def at(clock: str, day: int = 2) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(2026, 3, day, hour, minute, tzinfo=CST)


def event(word: str | None, start: str, end: str, *, parents: tuple[str, ...] = (), day: int = 2) -> Event:
    return Event(word, "session", at(start, day).date(), at(start, day), at(end, day), parents=parents)


def span(word: str, start: str, end: str, *, parents: tuple[str, ...] = (), day: int = 2) -> ActiveSpan:
    return ActiveSpan(word, at(start, day), at(end, day), parents=parents)


def test_the_word_itself_started_inside_the_window_is_being_done() -> None:
    assert doing_now([event(X, "10:00", "10:05")], X, at("10:20"), WINDOW)


def test_a_long_turn_whose_last_seen_is_inside_the_window_is_still_being_done() -> None:
    long = event(X, "9:00", "10:15")
    assert doing_now([long], X, at("10:20"), WINDOW)
    assert doing_now([long], X, at("10:00"), WINDOW)  # 进行中
    assert doing_now([long], X, at("11:00"), WINDOW)  # 距结束正好 45 分钟
    assert not doing_now([long], X, at("11:01"), WINDOW)  # 距结束 46 分钟：窗口外


def test_a_child_started_inside_the_window_counts() -> None:
    assert doing_now([event(Y, "10:10", "10:12", parents=(X,))], X, at("10:20"), WINDOW)


def test_another_word_does_not_count() -> None:
    assert not doing_now([event(Z, "10:10", "10:12"), event(None, "10:15", "10:16")], X, at("10:20"), WINDOW)


def test_the_parent_being_done_does_not_make_the_child_being_done() -> None:
    assert not doing_now([event(X, "10:10", "10:12")], Y, at("10:20"), WINDOW)


def test_a_window_of_zero_counts_during_the_span_and_at_its_end_but_not_after() -> None:
    ongoing = event(X, "10:19", "10:20")
    assert doing_now([ongoing], X, at("10:19"), 0)  # 开始瞬间
    assert doing_now([ongoing], X, at("10:19") + timedelta(seconds=30), 0)  # 区间内
    assert doing_now([ongoing], X, at("10:20"), 0)  # 结束瞬间
    assert not doing_now([ongoing], X, at("10:20") + timedelta(seconds=1), 0)  # 结束后一瞬


def test_the_edge_of_the_window() -> None:
    now = at("10:45")
    assert not doing_now([event(X, "9:58", "9:59")], X, now, WINDOW)  # 结束于 46 分钟前：窗口外
    assert doing_now([event(X, "9:59", "10:00")], X, now, WINDOW)  # 结束于正好 45 分钟前：两头都含
    assert doing_now([event(X, "10:45", "10:46")], X, now, WINDOW)  # 正好此刻开始（进行中）


def test_a_start_after_now_does_not_count() -> None:
    assert not doing_now([event(X, "10:30", "10:35")], X, at("10:20"), WINDOW)


def test_yesterday_late_counts_across_midnight() -> None:
    late = event(X, "23:50", "23:55", day=1)
    assert doing_now([late], X, at("0:10"), WINDOW)
    assert doing_now([late], X, at("0:40"), WINDOW)
    assert not doing_now([late], X, at("0:41"), WINDOW)
    spanning = Event(X, "session", at("23:50", 1).date(), at("23:50", 1), at("0:05", 2))
    assert doing_now([spanning], X, at("0:50"), WINDOW)
    assert not doing_now([spanning], X, at("0:51"), WINDOW)


def test_now_in_another_zone_compares_the_same_moment() -> None:
    now_utc = at("10:20").astimezone(UTC)
    assert doing_now([event(X, "10:00", "10:05")], X, now_utc, WINDOW)


def test_the_hour_repeated_when_daylight_saving_ends_counts_real_seconds() -> None:
    zone = ZoneInfo("America/New_York")
    started = datetime(2026, 11, 1, 1, 50, tzinfo=zone)  # 第一次 1:50（UTC−4）
    ended = started + timedelta(minutes=5)  # 第一次 1:55（UTC−4）
    now_in = datetime(2026, 11, 1, 1, 10, fold=1, tzinfo=zone)  # 回拨后的 1:10（UTC−5），距结束 15 分钟
    now_out = datetime(2026, 11, 1, 1, 50, fold=1, tzinfo=zone)  # 回拨后的 1:50（UTC−5），距结束 55 分钟
    late = Event(X, "session", started.date(), started, ended)
    assert doing_now([late], X, now_in, WINDOW)
    assert not doing_now([late], X, now_out, WINDOW)
    active = ActiveSpan(X, started, ended)
    assert doing_now((), X, now_in, WINDOW, active=[active])
    assert not doing_now((), X, now_out, WINDOW, active=[active])


def test_active_span_matches_self_and_child_to_parent_and_ignores_future_start() -> None:
    assert doing_now((), X, at("10:20"), WINDOW, active=[span(X, "9:00", "10:15")])
    assert doing_now((), X, at("10:20"), WINDOW, active=[span(Y, "10:10", "10:12", parents=(X,))])
    assert not doing_now((), Y, at("10:20"), WINDOW, active=[span(X, "10:10", "10:12")])
    assert not doing_now((), X, at("10:20"), WINDOW, active=[span(X, "10:30", "10:35")])
    assert not doing_now((), X, at("11:01"), WINDOW, active=[span(X, "9:00", "10:15")])


def test_active_span_across_the_daylight_saving_fall_back_is_ordered_by_real_time() -> None:
    zone = ZoneInfo("America/New_York")
    first = datetime(2026, 11, 1, 1, 50, tzinfo=zone)  # 第一次 1:50（UTC−4）
    second = datetime(2026, 11, 1, 1, 10, fold=1, tzinfo=zone)  # 回拨后的 1:10（UTC−5），真实时间晚 20 分钟
    forward = ActiveSpan(X, first, second)
    assert doing_now((), X, second.astimezone(UTC) + timedelta(minutes=10), WINDOW, active=[forward])
    with pytest.raises(WeightsError, match="last_seen"):
        ActiveSpan(X, second, first)  # 钟面上往后、真实时间往前：逆序


def test_active_span_validates_fields() -> None:
    with pytest.raises(WeightsError, match="word"):
        ActiveSpan("", at("10:00"), at("10:05"))
    with pytest.raises(WeightsError, match="local offset"):
        ActiveSpan(X, at("10:00").replace(tzinfo=None), at("10:05"))
    with pytest.raises(WeightsError, match="local offset"):
        ActiveSpan(X, at("10:00"), at("10:05").replace(tzinfo=None))
    with pytest.raises(WeightsError, match="last_seen"):
        ActiveSpan(X, at("10:10"), at("10:05"))
    with pytest.raises(WeightsError, match="parents"):
        ActiveSpan(X, at("10:00"), at("10:05"), parents=("",))
    with pytest.raises(WeightsError, match="parents"):
        ActiveSpan(X, at("10:00"), at("10:05"), parents=(Y, Y))
    with pytest.raises(WeightsError, match="own parent"):
        ActiveSpan(X, at("10:00"), at("10:05"), parents=(X,))
