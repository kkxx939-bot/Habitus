"""白天记到线（裁定 128，只记不说）：每记下一轮，对表里每个词看它还开着的那一段现在有没有第一次到线；到了、这一段今天
还没记过就落一行。线取日子早于那一天的最晚一份提醒表记录当晚算完的线，没有就用起步的线 0.55；不判"说"、不往出口写。
表手工造，钟点是那一天的本地时刻；z = 1.0 时把握约 0.731，z = 0 时 0.5。"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.kinds.ids import Lane, continued_token, missing_token, not_event_token, pending_token
from habitus.scene.weights import WordEntry
from tests.unit.runtime.daytime_site import (
    DAY,
    MISSING,
    NONE,
    TODAY_DID,
    YESTERDAY,
    A,
    B,
    C,
    DaytimeSite,
    V,
    W,
    at,
    entry,
)
from tests.unit.word_pick.site import Continue

HIGH = 1 / (1 + math.exp(-1.0))  # z = 1.0


@pytest.fixture
def site(tmp_path: Path) -> Any:
    built = DaytimeSite(tmp_path)
    yield built
    built.close()


def test_another_thing_finishing_pushes_the_word_to_the_line(site: DaytimeSite) -> None:
    site.table(entry(W, weights={(TODAY_DID, A): 1.0}))
    site.record(at("8:00"), at("8:05"), B)
    assert site.lines() == []

    turn, outcome = site.record(at("9:00"), at("9:10"), A)

    (line,) = site.lines()
    assert line["word"] == W and line["reached_at"] == at("9:10").isoformat()
    assert line["confidence"] == pytest.approx(HIGH)
    assert line["key"] == turn.key and line["judgement_id"] == outcome.judgement_id
    assert line["day"] == DAY.isoformat() and line["segment"] == 1
    assert line["table_through"] == YESTERDAY.isoformat()
    assert line["enough"] is True and line["gate_day"] is None  # 还没有提醒表：起步的线
    assert set(line) == {
        "schema", "seen_at", "key", "judgement_id", "word", "day", "segment", "reached_at", "confidence",
        "enough", "table_through", "gate_day",
    }  # fmt: skip
    assert datetime.fromisoformat(line["seen_at"]).utcoffset() is not None


def test_a_word_at_the_line_from_the_start_of_the_day(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))

    site.record(at("8:00"), at("8:05"), A)

    (line,) = site.lines()
    assert (line["word"], line["reached_at"]) == (W, at("8:00").isoformat())


# ── 线从哪一份提醒表来 ────────────────────────────────────────────────


def test_without_a_gate_record_the_starting_line_is_used(site: DaytimeSite) -> None:
    site.table(entry(W, bias=0.25), entry(V, bias=0.15))  # 0.562 / 0.537

    site.record(at("8:00"), at("8:05"), A)

    assert [(line["word"], line["gate_day"]) for line in site.lines()] == [(W, None)]


def test_the_line_of_the_record_of_the_day_before_is_used(site: DaytimeSite) -> None:
    site.table(entry(W, bias=0.25), entry(V, bias=0.15))
    site.gate(YESTERDAY, 0.52)

    site.record(at("8:00"), at("8:05"), A)

    assert sorted((line["word"], line["gate_day"]) for line in site.lines()) == [
        (V, YESTERDAY.isoformat()),
        (W, YESTERDAY.isoformat()),
    ]


def test_a_record_not_earlier_than_the_day_is_not_used(site: DaytimeSite) -> None:
    site.table(entry(W, bias=0.3))  # 0.574
    site.gate(YESTERDAY, 0.5)
    site.gate(DAY, 0.6)  # 算完这一天以后的线：不能拿来判这一天

    site.record(at("8:00"), at("8:05"), A)

    assert [(line["word"], line["gate_day"]) for line in site.lines()] == [(W, YESTERDAY.isoformat())]


def test_a_new_record_written_by_the_generation_changes_the_line_on_the_next_turn(site: DaytimeSite) -> None:
    site.table(entry(W, bias=0.25), entry(V, bias=0.15))
    site.record(at("8:00"), at("8:05"), A)
    assert [line["word"] for line in site.lines()] == [W]

    site.gate(YESTERDAY, 0.52)  # 换代下午才跑，写出昨天那份
    site.record(at("14:00"), at("14:05"), B)

    assert [(line["word"], line["gate_day"]) for line in site.of(V)] == [(V, YESTERDAY.isoformat())]


def test_the_cache_follows_the_day_so_a_late_turn_uses_the_record_before_its_own_day(site: DaytimeSite) -> None:
    site.table(entry(W, bias=0.3))  # 0.574
    site.gate(YESTERDAY, 0.5)
    site.gate(DAY, 0.6)
    tomorrow = DAY + timedelta(days=1)
    site.record(at("9:00", tomorrow), at("9:05", tomorrow), A, conversation="conv-t")
    assert site.lines(tomorrow) == []  # 第二天用记录(DAY) 的线 0.6

    site.record(at("10:00"), at("10:05"), B, conversation="conv-late")  # 晚到的、开口在 DAY 的一轮

    assert [(line["word"], line["gate_day"]) for line in site.lines()] == [(W, YESTERDAY.isoformat())]


def test_enough_is_whether_the_first_gate_is_passed(site: DaytimeSite) -> None:
    few = WordEntry(V, 1.0, {}, {}, 4, 1.0, YESTERDAY, (YESTERDAY,), YESTERDAY - timedelta(30))
    site.table(entry(W, bias=1.0), few)

    site.record(at("8:00"), at("8:05"), A)

    assert sorted((line["word"], line["enough"]) for line in site.lines()) == [(V, False), (W, True)]


def test_the_hook_never_judges_nor_writes_to_the_outlet(site: DaytimeSite, monkeypatch: pytest.MonkeyPatch) -> None:
    from habitus.runtime import daytime_gate
    from habitus.runtime.foresight_outlet import ReminderOutlet

    assert not hasattr(daytime_gate, "judge_open_segment")
    published: list[object] = []
    monkeypatch.setattr(ReminderOutlet, "publish", lambda *args, **kwargs: published.append(args))
    site.table(entry(W, bias=1.0))

    site.record(at("8:00"), at("8:05"), A)

    assert len(site.lines()) == 1 and published == []


def test_the_word_itself_just_done_opens_a_new_segment_over_the_line(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), A)

    site.record(at("10:00"), at("10:20"), W)

    first, second = site.of(W)
    assert first["segment"] == 1
    assert (second["reached_at"], second["segment"]) == (at("10:20").isoformat(), 2)


def test_a_segment_is_recorded_once(site: DaytimeSite) -> None:
    site.table(entry(W, weights={(TODAY_DID, A): 1.0}))
    site.record(at("8:00"), at("8:05"), B)
    site.record(at("9:00"), at("9:10"), A)

    site.record(at("10:00"), at("10:05"), C)

    assert len(site.lines()) == 1


def test_a_first_turn_without_a_word_still_starts_the_day(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("7:50"), at("7:55"), MISSING)
    assert site.lines() == []

    turn, _outcome = site.record(at("8:00"), at("8:05"), A)

    (line,) = site.lines()
    assert (line["reached_at"], line["key"]) == (at("7:50").isoformat(), turn.key)


def test_a_late_turn_that_started_earlier_does_not_record_the_segment_again(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("8:10"), at("8:15"), A, conversation="conv-a")
    assert len(site.lines()) == 1

    site.record(at("8:00"), at("8:30"), B, conversation="conv-b")

    assert len(site.lines()) == 1


def test_after_a_restart_a_recorded_segment_is_not_recorded_again(tmp_path: Path) -> None:
    first = DaytimeSite(tmp_path)
    first.table(entry(W, bias=1.0))
    first.record(at("8:00"), at("8:05"), A)
    assert len(first.lines()) == 1
    first.close()

    again = DaytimeSite(tmp_path)
    try:
        again.record(at("9:00"), at("9:05"), C, conversation="conv-c")
        assert len(again.lines()) == 1
    finally:
        again.close()


def test_the_same_word_done_twice_within_the_window_stays_one_segment(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("9:00"), at("9:05"), W)
    assert [line["segment"] for line in site.of(W)] == [2]

    site.record(at("9:30"), at("9:35"), W)

    assert [line["segment"] for line in site.of(W)] == [2]


def test_turns_without_a_real_word_and_retried_turns_record_nothing(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), MISSING)
    site.record(at("8:02"), at("8:04"), NONE, conversation="conv-n")
    site.script(Continue(number=1))
    asyncio.run(site.lane.consume((site.turn("conv-a", at("8:10"), at("8:15")),)))
    # 出错的一轮（描述两次都不是 JSON），重试成功
    from tests.unit.word_pick.site import Raw

    site.router.describes += [Raw("不是 JSON"), Raw("还不是 JSON")]
    failing = site.turn("conv-a", at("8:20"), at("8:25"))
    (error,) = asyncio.run(site.lane.consume((failing,)))
    assert error.disposition.value == "error"
    site.script(A)
    retried = asyncio.run(site.lane.retry(failing))
    assert retried.disposition.value == "recorded"

    assert site.lines() == []


@pytest.mark.parametrize(
    "token",
    [
        missing_token(Lane.SESSION),
        pending_token(Lane.SESSION),
        continued_token(Lane.SESSION),
        not_event_token(Lane.SESSION),
    ],
)
def test_the_hook_does_nothing_for_a_marker(site: DaytimeSite, token: str) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), MISSING)

    asyncio.run(
        site.hook.recorded(
            key="conv-x#0-1",
            conversation="conv-x",
            kind_token=token,
            instructed_at=at("8:10"),
            completed_at=at("8:15"),
            judgement_id="j" * 64,
        )
    )

    assert site.lines() == []


def test_an_unexpected_error_in_the_hook_leaves_the_turn_recorded(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    site.table(entry(W, bias=1.0))

    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("读表时没料到的错")

    monkeypatch.setattr(site.hook.weights, "days", broken)
    with caplog.at_level(logging.WARNING):
        turn, outcome = site.record(at("8:00"), at("8:05"), A)

    assert outcome.disposition.value == "recorded"
    assert site.lane.recorder.is_recorded(turn)
    (stored,) = [item for item in site.session.judgements.list() if item["behavior"] is not None]
    assert stored["status_basis"] != "error"
    assert site.lines() == []
    assert any("读表时没料到的错" in record.getMessage() or record.exc_info for record in caplog.records)


def test_a_judgement_disappearing_while_reduction_deletes_it_is_read_again(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    from habitus.behavior.fusion.errors import BehaviorFusionError

    site.table(entry(W, weights={(TODAY_DID, A): 1.0}))
    site.record(at("8:00"), at("8:05"), B)
    bridge = site.hook.unsealed
    original = bridge.worded
    raised: list[int] = []

    def racing() -> Any:
        if not raised:
            raised.append(1)
            raise BehaviorFusionError("judgement disappeared during enumeration")
        return original()

    monkeypatch.setattr(bridge, "worded", racing)

    site.record(at("9:00"), at("9:10"), A)

    assert raised == [1]
    assert [line["word"] for line in site.lines()] == [W]


def test_reduction_between_the_two_reads_loses_nothing(site: DaytimeSite, monkeypatch: pytest.MonkeyPatch) -> None:
    """先读还没落树的、再读树：两次读之间归约把 A 那一轮落了树，它照样在（反过来读，它两边都不在）。"""

    site.table(entry(W, weights={(TODAY_DID, A): 1.0}))
    reader = site.hook.reader
    original = reader.read_days

    def then_reduce(days: Any) -> Any:
        found = original(days)
        asyncio.run(site.session.reduction_runner.run_once())
        return found

    monkeypatch.setattr(reader, "read_days", then_reduce)

    site.record(at("9:00"), at("9:10"), A)

    assert [line["word"] for line in site.lines()] == [W]


def test_the_day_before_is_read_so_a_chain_across_midnight_belongs_to_it(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("23:50", YESTERDAY), at("23:55", YESTERDAY), W)
    site.reduce()
    site.record(at("0:20"), at("0:25"), W)
    assert site.lines() == []

    turn, _outcome = site.record(at("9:00"), at("9:05"), A)

    (line,) = site.of(W)
    assert (line["segment"], line["key"]) == (1, turn.key)


def test_the_day_is_the_local_day_of_the_opening_moment(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    start = datetime(2026, 3, 1, 16, 30, tzinfo=UTC)  # 本地 3 月 2 日 0:30

    site.record(start, start + timedelta(minutes=5), A)

    (line,) = site.lines(DAY)
    assert line["day"] == DAY.isoformat()
    assert site.lines(YESTERDAY) == []


def test_no_table_or_a_table_too_new_records_nothing(site: DaytimeSite, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="habitus.daytime_gate"):
        site.record(at("8:00"), at("8:05"), A)
        assert site.lines() == [] and not site.path().exists()

        site.table(entry(W, bias=1.0), through=DAY)
        site.record(at("9:00"), at("9:05"), A)
        assert site.lines() == []
    assert [record for record in caplog.records if record.name == "habitus.daytime_gate"] == []  # 也不报错


def test_words_outside_the_table_get_no_line(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))

    site.record(at("8:00"), at("8:05"), C)

    assert [line["word"] for line in site.lines()] == [W]


def test_two_conversations_arriving_together_write_whole_lines_once(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0), entry(V, bias=1.0))
    site.script(A)
    site.script(B)
    first = site.turn("conv-a", at("8:00"), at("8:05"))
    second = site.turn("conv-b", at("8:01"), at("8:06"))

    async def both() -> None:
        await asyncio.gather(site.lane.consume((first,)), site.lane.consume((second,)))

    asyncio.run(both())

    lines = site.lines()
    assert sorted(line["word"] for line in lines) == sorted([W, V])
    assert len(site.path().read_text(encoding="utf-8").splitlines()) == 2


def test_appends_from_many_threads_stay_whole_lines(site: DaytimeSite) -> None:
    log = site.hook.log
    from tests.unit.runtime.test_daytime_log import a_line

    threads = [threading.Thread(target=log.append, args=(a_line(segment=index),)) for index in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    read = log.read(DAY)
    assert read.unreadable == 0 and sorted(line.segment for line in read.lines) == list(range(40))
