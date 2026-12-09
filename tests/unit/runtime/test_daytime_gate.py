"""白天判（裁定 128、129）：每记下一轮，对表里每个词看它还开着的那一段此刻在不在线上（他正在做的不看）；在线上就用门禁判（第 1 → 2 → 4
→ 3 关），这一段今天还没记过就落一行（带判定）；判成"说"的整份写进出口（这一支此刻该挂着的全部，没有也发一份空的）。线和
状态取日子早于那一天的最晚一份提醒表记录，没有就用起步的线 0.55、全是"提醒"；"今天已经占了几次"数"说了"的流水。
表手工造，钟点是那一天的本地时刻；z = 1.0 时把握约 0.731，z = 0 时 0.5，z = −1 时约 0.269。"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.kinds.ids import Lane, continued_token, missing_token, not_event_token, pending_token
from habitus.runtime.foresight_outlet import OpenRequest
from habitus.scene.weights import WordEntry
from habitus.scene.weights.gate_model import Mode, WordGate
from tests.unit.runtime.daytime_site import (
    DAY,
    HOST,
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
    assert line["verdict"] == "说" and line["gate_day"] is None  # 还没有提醒表：起步的线
    assert line["schema"] == "habitus.daytime_gate/v2"
    assert set(line) == {
        "schema", "seen_at", "key", "judgement_id", "word", "day", "segment", "reached_at", "confidence",
        "verdict", "table_through", "gate_day",
    }  # fmt: skip
    assert datetime.fromisoformat(line["seen_at"]).utcoffset() is not None


def test_a_word_at_the_line_from_the_start_of_the_day(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))

    site.record(at("8:00"), at("8:05"), A)

    (line,) = site.lines()
    assert (line["word"], line["reached_at"]) == (W, at("8:05").isoformat())  # 此刻在线上：这一段最后一个时刻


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


def test_the_verdict_of_a_segment_held_back_by_the_first_gate_is_recorded(site: DaytimeSite) -> None:
    few = WordEntry(V, 1.0, {}, {}, 4, 1.0, YESTERDAY, (YESTERDAY,), YESTERDAY - timedelta(30))
    site.table(entry(W, bias=1.0), few)

    site.record(at("8:00"), at("8:05"), A)

    assert sorted((line["word"], line["verdict"]) for line in site.lines()) == [(V, "第1关"), (W, "说")]
    assert [row["kind_token"] for row in site.rows()] == [W]  # 第 1 关的段照记一行、不写进出口


# ── 判成"说"的写进出口（裁定 129）────────────────────────────────────────

ID1 = "session.20260302.s-k0005.1"


def rising(last: date = YESTERDAY, *, word: str = W, natural: int = 20) -> WordEntry:
    """W：一天开始时在线下（z = −1），A 做完那一刻到线（z = 1，把握约 0.731）；他做完 W 以后新开的一段只有"自己今天
    做过"，又在线下。``last`` 是表里它最近一次做的那一天（表要用在它之后的日子），``natural`` 是自然做过几次。"""

    return WordEntry(word, -1.0, {(TODAY_DID, A): 2.0}, {}, natural, 1.0, last, (last,), last - timedelta(30))


def _say(site: DaytimeSite) -> None:
    site.table(rising())
    site.record(at("8:00"), at("8:05"), A)


def test_a_say_puts_one_request_with_every_field_into_the_outlet(site: DaytimeSite) -> None:
    site.table(rising())
    site.record(at("7:00"), at("7:05"), B)
    assert site.lines() == [] and site.rows() == []

    site.record(at("8:00"), at("8:05"), A)

    (line,) = site.lines()
    assert (line["word"], line["segment"], line["verdict"], line["reached_at"]) == (W, 1, "说", at("8:05").isoformat())
    assert site.rows() == [
        {
            "request_id": ID1,
            "kind_token": W,
            "text": "该写报告了",
            "deadline": at("0:00", DAY + timedelta(days=1)).isoformat(),
            "formed_at": at("8:05").isoformat(),
            "level": 1,
            "day": DAY.isoformat(),
            "lane": "session",
        }
    ]
    assert site.claimed() == {} and site.said() == []  # 写进出口不是说了


def test_until_it_is_claimed_each_turn_rewrites_the_same_request(site: DaytimeSite) -> None:
    _say(site)
    before = site.rows()

    site.record(at("9:00"), at("9:05"), B)

    # 同一条（身份、话、时限不变），形成时刻跟着这一段最后一个时刻走
    assert site.rows() == [{**before[0], "formed_at": at("9:05").isoformat()}]
    assert len(site.lines()) == 1  # 这一段只在第一次被看到此刻在线上那一轮记一行


def test_once_claimed_the_next_turn_hits_the_daily_limit_and_no_other_session_gets_it(site: DaytimeSite) -> None:
    _say(site)
    (got,) = site.claim("c1", at("8:10"))
    assert (got.request_id, got.text) == (ID1, "该写报告了")
    assert [(item["request_id"], item["reached_at"]) for item in site.said()] == [(ID1, at("8:05").isoformat())]

    site.record(at("9:00"), at("9:05"), B, conversation="conv-b")

    assert site.rows() == []  # 第 4 关：这一轮不该挂它
    assert list(site.claimed()) == [ID1]  # 取走记录留到时限
    assert site.claim("c2", at("9:10")) == ()
    assert site.claim("c1", at("9:11")) == ()  # 清单里没有了，同一会话也不再取到
    assert len(site.said()) == 1


def test_when_he_does_it_the_request_is_taken_back_on_the_next_turn(site: DaytimeSite) -> None:
    _say(site)
    assert [row["request_id"] for row in site.rows()] == [ID1]

    site.record(at("10:00"), at("10:20"), W)

    assert site.rows() == []  # 新开的一段在线下：整份重写成空的
    assert [line["segment"] for line in site.of(W)] == [1]


def test_with_nothing_at_the_line_an_empty_list_is_still_published(site: DaytimeSite) -> None:
    site.table(rising())
    stale = OpenRequest("session.20260302.s-k0005.9", W, "该写报告了", at("23:00"), at("6:00"), 1, DAY, "session")
    site.outlet.publish("session", [stale], now=at("6:00"))
    assert len(site.rows()) == 1

    site.record(at("7:00"), at("7:05"), B)

    assert site.open_path().exists() and site.rows() == []


def test_at_the_daily_limit_a_later_segment_is_recorded_and_not_published(site: DaytimeSite) -> None:
    _say(site)
    site.claim("c1", at("8:10"))
    site.record(at("10:00"), at("10:20"), W)

    site.record(at("11:00"), at("11:10"), A)

    assert [(line["segment"], line["verdict"]) for line in site.of(W)] == [(1, "说"), (2, "第4关")]
    assert site.rows() == []


def test_a_word_silent_last_night_is_held_back_by_the_third_gate(site: DaytimeSite) -> None:
    site.gate(YESTERDAY, 0.55, {W: WordGate(Mode.SILENT, 2, 0)})

    _say(site)

    assert [line["verdict"] for line in site.of(W)] == ["第3关"]
    assert site.rows() == []


def test_a_word_without_a_reminder_sentence_is_recorded_and_not_published(site: DaytimeSite) -> None:
    gone = "s-k9999"  # 不在这一支的词表里（换代删了词、新权重表还没写出的那几分钟）
    site.table(entry(gone, bias=1.0), rising())

    site.record(at("8:00"), at("8:05"), A)

    assert sorted((line["word"], line["verdict"]) for line in site.lines()) == [(W, "说"), (gone, "说")]
    assert [row["kind_token"] for row in site.rows()] == [W]


def test_a_late_turn_of_an_earlier_day_does_not_rewrite_the_outlet(site: DaytimeSite) -> None:
    site.table(rising(YESTERDAY - timedelta(days=1)), through=YESTERDAY - timedelta(days=1))
    site.record(at("8:00"), at("8:05"), A)
    today = site.rows()
    assert [row["request_id"] for row in today] == [ID1]

    # 开口在前一天 23:00、过了零点才记下的一轮（口的钟是今天）
    site.record(at("23:00", YESTERDAY), at("23:10", YESTERDAY), A, conversation="conv-late", seen_at=at("8:30"))

    assert [(line["word"], line["verdict"]) for line in site.lines(YESTERDAY)] == [(W, "说")]
    assert site.rows() == today


def test_with_two_a_day_a_said_segment_is_not_rewritten_and_the_next_one_gets_the_second_number(
    tmp_path: Path,
) -> None:
    site = DaytimeSite(tmp_path, gate={"daily_limit": 2})
    try:
        _say(site)
        site.claim("c1", at("8:10"))

        site.record(at("9:00"), at("9:05"), B)
        assert site.rows() == []  # 第 1 段已经说过：仍判"说"，但不再写进出口

        site.record(at("10:00"), at("10:20"), W)
        site.record(at("11:00"), at("11:10"), A)

        assert [(line["segment"], line["verdict"]) for line in site.of(W)] == [(1, "说"), (2, "说")]
        assert [(row["request_id"], row["formed_at"]) for row in site.rows()] == [
            ("session.20260302.s-k0005.2", at("11:10").isoformat())
        ]
    finally:
        site.close()


def test_after_a_restart_the_said_log_still_counts(tmp_path: Path) -> None:
    first = DaytimeSite(tmp_path)
    _say(first)
    first.claim("c1", at("8:10"))
    first.close()

    again = DaytimeSite(tmp_path)
    try:
        again.record(at("9:00"), at("9:05"), B, conversation="conv-b")
        assert again.rows() == []
    finally:
        again.close()


# ── 同一段被反复判：还没被取走时清单跟着表变（设计 3.1 那张表）──────────────


def test_when_the_new_record_raises_the_line_an_unclaimed_request_is_taken_back(site: DaytimeSite) -> None:
    _say(site)  # 起步的线 0.55：把握 0.731 → 说
    assert [row["request_id"] for row in site.rows()] == [ID1]

    site.gate(YESTERDAY, 0.8)  # 那一天的换代跑完，写出昨晚那份：线 0.8
    site.record(at("9:00"), at("9:05"), B)

    assert site.rows() == []  # 到不了新线：这一轮不该挂它
    assert [(line["segment"], line["verdict"], line["gate_day"]) for line in site.of(W)] == [(1, "说", None)]


def test_when_the_new_record_silences_the_word_an_unclaimed_request_is_taken_back(site: DaytimeSite) -> None:
    _say(site)
    assert [row["request_id"] for row in site.rows()] == [ID1]

    site.gate(YESTERDAY, 0.55, {W: WordGate(Mode.SILENT, 2, 0)})  # 新表里这件事静默
    site.record(at("9:00"), at("9:05"), B)

    assert site.rows() == []  # 第3关
    assert [line["verdict"] for line in site.of(W)] == ["说"]  # 白天那一行只记第一次到线那一轮


def test_when_a_new_weight_table_changes_the_first_gate_the_list_follows(site: DaytimeSite) -> None:
    two_back, one_back = YESTERDAY - timedelta(days=2), YESTERDAY - timedelta(days=1)
    site.table(rising(two_back), through=two_back)
    site.record(at("8:00"), at("8:05"), A)
    assert [row["request_id"] for row in site.rows()] == [ID1]

    site.table(rising(one_back, natural=3), through=one_back)  # 换了一张表：自然做过 3 次，第 1 关挡住
    site.record(at("9:00"), at("9:05"), B)
    assert site.rows() == []

    site.table(rising(YESTERDAY), through=YESTERDAY)  # 再换一张：又够了
    site.record(at("10:00"), at("10:05"), B)
    assert [row["request_id"] for row in site.rows()] == [ID1]
    assert [line["verdict"] for line in site.of(W)] == ["说"]


def test_a_turn_where_the_hook_fails_leaves_the_last_list_as_it_was(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    _say(site)
    hung = site.rows()
    assert [row["request_id"] for row in hung] == [ID1]

    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("读事件时没料到的错")

    monkeypatch.setattr(site.hook, "_events", broken)
    site.record(at("10:00"), at("10:20"), W)  # 他做了，但口出错：这一轮不发
    assert site.rows() == hung

    monkeypatch.undo()
    site.record(at("10:30"), at("10:35"), B)  # 下一轮口跑了：收回
    assert site.rows() == []


# ── 今天占了几次：只数这件事被取走的 ─────────────────────────────────────────


def test_a_request_left_hanging_unclaimed_does_not_use_up_the_day(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    """第 1 段那条挂在清单里、没人取，他自己先做了；第 2 段到线的那一轮清单里还挂着第 1 段那条（做的那一轮口出错没发），
    照规格第 24 条（2026-12-02 改）它不占次数，第 2 段照样说。"""

    _say(site)  # 第 1 段挂着，没人取

    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("读事件时没料到的错")

    monkeypatch.setattr(site.hook, "_events", broken)
    site.record(at("10:00"), at("10:20"), W)  # 他自己做了；这一轮口出错，清单里还挂着第 1 段那条
    monkeypatch.undo()
    assert [(row["request_id"], row["formed_at"]) for row in site.rows()] == [(ID1, at("8:05").isoformat())]

    site.record(at("11:00"), at("11:10"), A)  # 第 2 段到线

    assert [(line["segment"], line["verdict"]) for line in site.of(W)] == [(1, "说"), (2, "说")]
    assert [(row["request_id"], row["formed_at"]) for row in site.rows()] == [(ID1, at("11:10").isoformat())]


def test_another_word_being_claimed_does_not_use_up_this_word(site: DaytimeSite) -> None:
    site.table(rising(), rising(word=V))
    site.record(at("8:00"), at("8:05"), A)
    other = "session.20260302.s-k0003.1"
    assert [row["request_id"] for row in site.rows()] == [other, ID1]
    site.outlet.clock = lambda: at("8:10")
    (got,) = site.outlet.claim(HOST, "c1", at("8:10"), 1)  # 只取走 V 那一条
    assert got.request_id == other

    site.record(at("9:00"), at("9:05"), B)

    assert [row["request_id"] for row in site.rows()] == [ID1]  # V 第4关；W 今天还没占


def test_the_hook_holds_the_outlet_the_claim_uses(site: DaytimeSite) -> None:
    assert site.hook.outlet is site.outlet
    assert HOST in {tool.host for tool in site.outlet.tools}


def test_the_word_itself_just_done_opens_a_new_segment_over_the_line(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), A)

    site.record(at("10:00"), at("10:20"), W)
    assert [line["segment"] for line in site.of(W)] == [1]  # 他正在做：这一轮不记

    site.record(at("11:00"), at("11:10"), B)  # W 10:00 开始的，过了 45 分钟

    first, second = site.of(W)
    assert first["segment"] == 1
    assert (second["reached_at"], second["segment"]) == (at("11:10").isoformat(), 2)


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
    assert (line["reached_at"], line["key"]) == (at("8:05").isoformat(), turn.key)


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
    site.record(at("9:30"), at("9:35"), W)
    assert site.of(W) == []  # 他正在做：这两轮都不记

    site.record(at("10:30"), at("10:35"), A)  # 最后一次 9:30 开始，过了 45 分钟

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
