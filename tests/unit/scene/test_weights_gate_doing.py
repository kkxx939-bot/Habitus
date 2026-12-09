"""白天判的"他正在做的不挂"：这个词自己、或它的下级（``Event.parents`` 里有它），有一条事的开始时刻在此刻往前窗口秒之内
（两头都含）。按开始时刻比，不按最后所见；按真实经过的秒数比。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from habitus.scene.weights import Event
from habitus.scene.weights.gate import doing_now

CST = timezone(timedelta(hours=8))
X, Y, Z = "s-k0005", "s-k0002", "s-k0004"
WINDOW = 45 * 60


def at(clock: str, day: int = 2) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(2026, 3, day, hour, minute, tzinfo=CST)


def event(word: str | None, start: str, end: str, *, parents: tuple[str, ...] = (), day: int = 2) -> Event:
    return Event(word, "session", at(start, day).date(), at(start, day), at(end, day), parents=parents)


def test_the_word_itself_started_inside_the_window_is_being_done() -> None:
    assert doing_now([event(X, "10:00", "10:05")], X, at("10:20"), WINDOW)


def test_started_before_the_window_is_not_being_done_even_if_last_seen_inside() -> None:
    long = event(X, "9:00", "10:15")  # 最后所见在窗口里，开始不在：按开始比
    assert not doing_now([long], X, at("10:20"), WINDOW)


def test_a_child_started_inside_the_window_counts() -> None:
    assert doing_now([event(Y, "10:10", "10:12", parents=(X,))], X, at("10:20"), WINDOW)


def test_another_word_does_not_count() -> None:
    assert not doing_now([event(Z, "10:10", "10:12"), event(None, "10:15", "10:16")], X, at("10:20"), WINDOW)


def test_the_parent_being_done_does_not_make_the_child_being_done() -> None:
    assert not doing_now([event(X, "10:10", "10:12")], Y, at("10:20"), WINDOW)


def test_a_window_of_zero_counts_only_a_start_at_this_very_moment() -> None:
    assert not doing_now([event(X, "10:19", "10:20")], X, at("10:20"), 0)
    assert doing_now([event(X, "10:20", "10:20")], X, at("10:20"), 0)


def test_the_edge_of_the_window() -> None:
    now = at("10:45")
    assert not doing_now([event(X, "9:59", "10:01")], X, now, WINDOW)  # 46 分钟前：窗口外
    assert doing_now([event(X, "10:00", "10:01")], X, now, WINDOW)  # 正好 45 分钟前：和并成一次同一个口径，算在窗口里
    assert doing_now([event(X, "10:45", "10:46")], X, now, WINDOW)  # 正好此刻开始


def test_a_start_after_now_does_not_count() -> None:
    assert not doing_now([event(X, "10:30", "10:35")], X, at("10:20"), WINDOW)


def test_yesterday_late_counts_across_midnight() -> None:
    late = event(X, "23:50", "23:55", day=1)
    assert doing_now([late], X, at("0:10"), WINDOW)


def test_now_in_another_zone_compares_the_same_moment() -> None:
    now_utc = at("10:20").astimezone(UTC)
    assert doing_now([event(X, "10:00", "10:05")], X, now_utc, WINDOW)


def test_the_hour_repeated_when_daylight_saving_ends_counts_real_seconds() -> None:
    zone = ZoneInfo("America/New_York")
    started = datetime(2026, 11, 1, 1, 50, tzinfo=zone)  # 第一次 1:50（UTC−4）
    now = datetime(2026, 11, 1, 1, 10, fold=1, tzinfo=zone)  # 回拨后的 1:10（UTC−5），真实过了 20 分钟
    late = Event(X, "session", started.date(), started, started + timedelta(minutes=5))
    assert doing_now([late], X, now, WINDOW)
