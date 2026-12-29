"""白天判（裁定 128、129）：每记下一轮，对表里每个词看它还开着的那一段此刻在不在线上（他正在做的不看）；在线上就用门禁判（第 1 → 2 → 4
→ 3 关），这一段今天还没记过就落一行（带判定）；判成"说"的整份写进出口（这一支此刻该挂着的全部，没有也发一份空的）。线和
状态取日子早于那一天的最晚一份提醒表记录，没有就用起步表（校准基准线 0.70、零偏移、无冷却）；"今天已经占了几次"数"说了"的流水。
表手工造，钟点是那一天的本地时刻；z = 1.0 时把握约 0.731，z = 0 时 0.5，z = −1 时约 0.269。"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import threading
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from habitus.behavior.fusion.lanes.session import SessionMessage, SessionMessageRole, split_turns
from habitus.behavior.kinds.ids import ClassId, Lane, continued_token, missing_token, not_event_token, pending_token
from habitus.behavior.kinds.model import DeletedWord
from habitus.runtime import daytime_gate
from habitus.runtime.foresight_outlet import OpenRequest
from habitus.scene.concepts.model import ConceptDefinition, ConceptOrigin, ConceptRole, ConceptSource
from habitus.scene.concepts.store import SYNCED_FILENAME
from habitus.scene.weights import WeightTable, WordEntry
from habitus.scene.weights.document import encode_table
from habitus.scene.weights.gate_model import WordGate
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
from tests.unit.word_pick.site import Continue, Raw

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
    site.table(entry(W, bias=0.95), entry(V, bias=0.80))  # 0.721 / 0.690

    site.record(at("8:00"), at("8:05"), A)

    assert [(line["word"], line["gate_day"]) for line in site.lines()] == [(W, None)]


def test_the_line_of_the_record_of_the_day_before_is_used(site: DaytimeSite) -> None:
    site.table(entry(W, bias=0.95), entry(V, bias=0.80))
    site.gate(YESTERDAY, 0.65)

    site.record(at("8:00"), at("8:05"), A)

    assert sorted((line["word"], line["gate_day"]) for line in site.lines()) == [
        (V, YESTERDAY.isoformat()),
        (W, YESTERDAY.isoformat()),
    ]


def test_a_record_not_earlier_than_the_day_is_not_used(site: DaytimeSite) -> None:
    site.table(entry(W, bias=0.95))  # 0.721
    site.gate(YESTERDAY, 0.65)
    site.gate(DAY, 0.75)  # 算完这一天以后的线：不能拿来判这一天

    site.record(at("8:00"), at("8:05"), A)

    assert [(line["word"], line["gate_day"]) for line in site.lines()] == [(W, YESTERDAY.isoformat())]


def test_a_new_record_written_by_the_generation_changes_the_line_on_the_next_turn(site: DaytimeSite) -> None:
    site.table(entry(W, bias=0.95), entry(V, bias=0.80))
    site.record(at("8:00"), at("8:05"), A)
    assert [line["word"] for line in site.lines()] == [W]

    site.gate(YESTERDAY, 0.65)  # 换代下午才跑，写出昨天那份
    site.record(at("14:00"), at("14:05"), B)

    assert [(line["word"], line["gate_day"]) for line in site.of(V)] == [(V, YESTERDAY.isoformat())]


def test_the_cache_follows_the_day_so_a_late_turn_uses_the_record_before_its_own_day(site: DaytimeSite) -> None:
    site.table(entry(W, bias=0.95))  # 0.721
    site.gate(YESTERDAY, 0.65)
    site.gate(DAY, 0.75)
    tomorrow = DAY + timedelta(days=1)
    site.record(at("9:00", tomorrow), at("9:05", tomorrow), A, conversation="conv-t")
    assert site.lines(tomorrow) == []  # 第二天用记录(DAY) 的线 0.75

    site.record(at("10:00"), at("10:05"), B, conversation="conv-late")  # 晚到的、开口在 DAY 的一轮

    assert [(line["word"], line["gate_day"]) for line in site.lines()] == [(W, YESTERDAY.isoformat())]


def test_the_verdict_of_a_segment_held_back_by_the_first_gate_is_recorded(site: DaytimeSite) -> None:
    few = WordEntry(V, 1.0, {}, {}, 4, 1.0, YESTERDAY, (YESTERDAY,), YESTERDAY - timedelta(30))
    site.table(entry(W, bias=1.0), few)

    site.record(at("8:00"), at("8:05"), A)

    assert sorted((line["word"], line["verdict"]) for line in site.lines()) == [(V, "第1关"), (W, "说")]
    assert [row["kind_token"] for row in site.rows()] == [W]  # 第 1 关的段照记一行、不写进出口


# ── 判成"说"的写进出口（裁定 129）────────────────────────────────────────

ID1 = "session.20260302.s-k0005.r1"
ID2 = "session.20260302.s-k0005.r2"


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
            "daily_limit": 1,
            "confidence": pytest.approx(HIGH),
        }
    ]
    assert site.claimed() == {} and site.said() == []  # 写进出口不是说了


def test_until_it_is_claimed_each_turn_rewrites_the_same_request(site: DaytimeSite) -> None:
    _say(site)
    before = site.rows()

    site.record(at("9:00"), at("9:05"), B)

    # 同一条（身份、话、时限、首次到线形成时刻与冻结把握均不变，L4 Score_Init 零漂移）
    assert site.rows() == before
    assert len(site.lines()) == 1  # 这一段只在第一次被看到此刻在线上那一轮记一行


def test_once_claimed_the_next_turn_hits_the_daily_limit_and_no_other_session_gets_it(site: DaytimeSite) -> None:
    _say(site)
    (got,) = site.claim("c1", at("8:10"))
    assert (got.request_id, got.text) == (ID1, "该写报告了")
    assert site.said() == []  # 领取本身不写"说了"（裁定 133）
    assert site.ask("c1", "该写报告了", at("8:12")) == 1
    assert [(item["request_id"], item["reached_at"], item["claimed_at"]) for item in site.said()] == [
        (ID1, at("8:05").isoformat(), at("8:12").isoformat())
    ]

    site.record(at("9:00"), at("9:05"), B, conversation="conv-b")

    assert site.rows() == []  # 第 4 关：这一轮不该挂它
    assert list(site.claimed()) == [ID1]  # 取走记录留到时限 + 补证窗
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
    site.ask("c1", "该写报告了", at("8:12"))
    site.record(at("10:00"), at("10:20"), W)

    site.record(at("11:00"), at("11:10"), A)

    assert [(line["segment"], line["verdict"]) for line in site.of(W)] == [(1, "说"), (2, "第4关")]
    assert site.rows() == []


def test_a_word_silent_last_night_is_held_back_by_the_third_gate(site: DaytimeSite) -> None:
    site.gate(YESTERDAY, 0.70, {W: WordGate(muted_until=DAY)})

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
        site.ask("c1", "该写报告了", at("8:12"))

        site.record(at("9:00"), at("9:05"), B)
        assert site.rows() == []  # 第 1 段已经说过：仍判"说"，但不再写进出口

        site.record(at("10:00"), at("10:20"), W)
        site.record(at("11:00"), at("11:10"), A)

        assert [(line["segment"], line["verdict"]) for line in site.of(W)] == [(1, "说"), (2, "说")]
        assert [(row["request_id"], row["formed_at"]) for row in site.rows()] == [(ID2, at("11:10").isoformat())]
    finally:
        site.close()


def test_after_a_restart_the_said_log_still_counts(tmp_path: Path) -> None:
    first = DaytimeSite(tmp_path)
    _say(first)
    first.claim("c1", at("8:10"))
    first.ask("c1", "该写报告了", at("8:12"))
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

    site.gate(YESTERDAY, 0.75)  # 那一天的换代跑完，写出昨晚那份：基准线 0.75（target=0.15）
    site.record(at("9:00"), at("9:05"), B)

    assert site.rows() == []  # 到不了新线：这一轮不该挂它
    assert [(line["segment"], line["verdict"], line["gate_day"]) for line in site.of(W)] == [(1, "说", None)]


def test_when_the_new_record_silences_the_word_an_unclaimed_request_is_taken_back(site: DaytimeSite) -> None:
    _say(site)
    assert [row["request_id"] for row in site.rows()] == [ID1]

    site.gate(YESTERDAY, 0.70, {W: WordGate(muted_until=DAY)})  # 新表里这件事处于负反馈冷却期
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
    assert [row["request_id"] for row in site.rows()] == [ID2]  # 未领撤回后再挂，单调分配新号不复用（裁定 133）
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
    assert [(row["request_id"], row["formed_at"]) for row in site.rows()] == [(ID2, at("11:10").isoformat())]


def test_another_word_being_claimed_does_not_use_up_this_word(site: DaytimeSite) -> None:
    site.table(rising(), rising(word=V))
    site.record(at("8:00"), at("8:05"), A)
    other = "session.20260302.s-k0003.r1"
    assert [row["request_id"] for row in site.rows()] == [other, ID1]
    site.outlet.clock = lambda: at("8:10")
    (got,) = site.outlet.claim(HOST, "c1", at("8:10"), 1)  # 只取走 V 那一条
    assert got.request_id == other
    site.ask("c1", got.text, at("8:11"))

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
    first_turn, _ = site.record(at("7:50"), at("7:55"), MISSING)
    (line,) = site.lines()
    assert (line["reached_at"], line["key"]) == (at("7:50").isoformat(), first_turn.key)
    assert [(row["kind_token"], row["formed_at"]) for row in site.rows()] == [(W, at("7:50").isoformat())]

    # 下一轮真词进来：第 1 段已经记过不重记，清单保住首次到线锚点（形成时刻与冻结把握不漂移）
    site.record(at("8:00"), at("8:05"), A)

    assert len(site.lines()) == 1
    assert [(row["kind_token"], row["formed_at"]) for row in site.rows()] == [(W, at("7:50").isoformat())]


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


def test_notice_error_and_retried_turns_still_do_not_call_the_hook(site: DaytimeSite) -> None:
    """通知轮、落「错误」、重试成功仍不经 ``turn_recorded`` 回调，不写行也不碰出口。"""

    from tests.unit.word_pick.site import Raw

    site.table(entry(W, bias=1.0))
    # 1. 后台通知轮（只有通知、没有他说的话）
    (notice,) = split_turns(
        "conv-notice",
        (
            SessionMessage(0, at("8:00"), SessionMessageRole.PROMPT, "<task-notification>done</task-notification>"),
            SessionMessage(1, at("8:01"), SessionMessageRole.COMPLETION, "任务完成了。"),
        ),
    )
    (notice_outcome,) = asyncio.run(site.lane.consume((notice,)))
    assert notice_outcome.disposition.value == "recorded"

    # 2. 出错的一轮（描述两次都不是 JSON）以及之后的重试成功
    site.router.describes += [Raw("不是 JSON"), Raw("还不是 JSON")]
    failing = site.turn("conv-a", at("8:20"), at("8:25"))
    (error,) = asyncio.run(site.lane.consume((failing,)))
    assert error.disposition.value == "error"
    site.script(A)
    retried = asyncio.run(site.lane.retry(failing))
    assert retried.disposition.value == "recorded"

    assert site.lines() == [] and not site.path().exists() and not site.open_path().exists()


@pytest.mark.parametrize(
    "token",
    [
        missing_token(Lane.SESSION),
        pending_token(Lane.SESSION),
        continued_token(Lane.SESSION),
        not_event_token(Lane.SESSION),
    ],
)
def test_the_hook_refreshes_for_every_marker_token(site: DaytimeSite, token: str) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), MISSING)
    site.claim("c1", at("8:06"))
    site.ask("c1", "该写报告了", at("8:07"))
    assert [row["request_id"] for row in site.rows()] == [ID1]

    site.hook.clock = lambda: at("8:16")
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

    assert site.rows() == []  # 任何占位标记轮次都能刷新并收回已问出的挂单


# ── B1：无词轮次刷新出口与缓存/并发加固 ──────────────────────────────────


@pytest.mark.parametrize("follow", [Continue(number=1), NONE, MISSING], ids=["continue", "none", "missing"])
def test_claimed_request_is_retracted_immediately_by_a_non_word_turn(site: DaytimeSite, follow: object) -> None:
    _say(site)
    site.claim("c1", at("8:10"))
    site.ask("c1", "该写报告了", at("8:12"))
    assert [row["request_id"] for row in site.rows()] == [ID1]

    site.record(at("8:20"), at("8:25"), follow)

    assert site.rows() == []


def test_expired_doing_now_hangs_immediately_on_a_non_word_turn(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("10:00"), at("10:05"), W)
    assert site.rows() == [] and site.of(W) == []

    # 过了 45 分钟窗口，仅来一轮「非事件」也立刻刷新并挂出 W
    site.record(at("10:55"), at("11:00"), NONE)

    assert [row["kind_token"] for row in site.rows()] == [W]
    assert [line["verdict"] for line in site.of(W)] == ["说"]


def test_first_turn_not_event_publishes_empty_list_without_writing_lines(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    stale = OpenRequest("session.20260302.s-k0005.9", W, "该写报告了", at("23:00"), at("6:00"), 1, DAY, "session")
    site.outlet.publish("session", [stale], now=at("6:00"))
    assert len(site.rows()) == 1

    site.record(at("8:00"), at("8:05"), NONE)

    assert site.lines() == []
    assert site.path().exists() and site.path().read_text(encoding="utf-8") == ""
    assert site.open_path().exists() and site.rows() == []


# ── B2-2：续话短期活跃态、精确目标、异常时间戳、缓存失效与取消并发 ──────────


def test_continuous_continue_turns_keep_doing_now_active_beyond_window(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("10:00"), at("10:05"), W, said="帮我起草第一版报告")
    assert site.rows() == [] and site.of(W) == []

    site.record(at("10:12"), at("10:15"), Continue(said="帮我起草第一版报告"))
    assert site.rows() == [] and site.of(W) == []

    # 此时距原始 W(10:00-10:05) 已超过默认 15 分钟 doing_now 窗口，但再次续话仍保持活跃，不误提醒
    site.record(at("10:22"), at("10:25"), Continue(said="帮我起草第一版报告"))
    assert site.rows() == [] and site.of(W) == []

    # 紧接着一轮别的事（距上次续话结束 10:25 仅 10 分 30 秒）：仍不误提醒
    site.record(at("10:32"), at("10:35"), B)
    assert site.rows() == [] and site.of(W) == []

    # 超过上次续话结束 15 分钟后经无词轮次立即挂出
    site.record(at("10:42"), at("10:45"), NONE)
    assert [row["kind_token"] for row in site.rows()] == [W]


def test_doing_now_uses_independent_15_min_window_without_changing_45_min_merge(site: DaytimeSite) -> None:
    """白天 ``doing_now`` 默认使用 ``foresight.doing_now_minutes = 15``，与 ``temporal.merge_window_minutes = 45`` 独立：
    14 分钟内拦截、17 分钟即解除挂出，而 30 分钟内同类事件仍按 45 分钟合并为同一次（段号不变）。"""

    assert site.hook.doing_now_seconds == 15 * 60
    assert site.hook.config.merge_window_seconds == 45 * 60
    site.table(entry(W, bias=1.0))
    site.record(at("10:00"), at("10:05"), W)
    assert site.rows() == [] and site.of(W) == []

    # 10:19:30 距 10:05 结束 14 分 30 秒 → 仍在 15 分钟保护期内，拦住
    site.record(at("10:16"), at("10:19"), B)
    assert site.rows() == [] and site.of(W) == []

    # 10:22:30 距 10:05 结束 17 分 30 秒 → 超出 15 分钟保护期，立刻挂出第 2 段
    site.record(at("10:20"), at("10:22"), C)
    assert [row["kind_token"] for row in site.rows()] == [W]
    assert [line["segment"] for line in site.of(W)] == [2]

    # 10:30 再做一次 W（距 10:00 开始仅 30 分钟 <= 45 分钟历史合并窗口）：按 45 分钟并入同一次，之后仍是第 2 段而非第 3 段
    site.record(at("10:30"), at("10:35"), W)
    assert site.rows() == []
    site.record(at("10:52"), at("10:55"), NONE)
    assert [row["kind_token"] for row in site.rows()] == [W]
    assert [line["segment"] for line in site.of(W)] == [2]


def test_continue_suppresses_only_its_target_word_without_suppressing_others(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0), entry(V, bias=1.0))
    site.record(at("10:00"), at("10:05"), W, said="写报告第一段")
    site.record(at("10:06"), at("10:10"), V, said="写总结第二段")
    assert site.rows() == []

    # 11:00 时 W 和 V 的原始记录都已超 45 分钟；续话指向 W → 只抑制 W，V 照常挂出
    site.record(at("10:55"), at("11:00"), Continue(said="写报告第一段"))

    assert [row["kind_token"] for row in site.rows()] == [V]
    assert site.of(W) == []
    assert [line["segment"] for line in site.of(V)] == [1, 2]


def test_continue_pointing_to_missing_creates_no_active_span(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("10:00"), at("10:05"), MISSING, said="给猫预约绝育")
    site.claim("c1", at("10:06"))
    site.ask("c1", "该写报告了", at("10:07"))

    site.record(at("10:10"), at("10:15"), Continue(said="给猫预约绝育"))

    assert site.hook._active == []
    assert site.rows() == []


def test_continue_pointing_to_a_deleted_word_resolves_to_its_live_parent(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    gone_id = ClassId(Lane.SESSION, 9001)
    site.session.kind_store.update(
        lambda vocab: replace(
            vocab,
            deleted=(*vocab.deleted, DeletedWord(id=gone_id, parent=ClassId.parse(W), deleted_on=YESTERDAY)),
        )
    )
    site.record(at("8:00"), at("8:05"), A)
    site.claim("c1", at("8:06"))
    site.record(at("9:00"), at("9:05"), W)

    # 10:00 时原始 W 已超窗口，但续话指向已删词 gone_id（上级是 W）→ 换算到 W 并抑制第 2 段
    site.hook.clock = lambda: at("10:05")
    asyncio.run(
        site.hook.recorded(
            key="conv-del#1",
            conversation="conv-del",
            kind_token=continued_token(Lane.SESSION),
            instructed_at=at("10:00"),
            completed_at=at("10:04"),
            judgement_id="d" * 64,
            continued_token=str(gone_id),
        )
    )

    assert [line["segment"] for line in site.of(W)] == [1]
    assert site.rows() == []


def test_active_span_with_invalid_or_future_timestamps_is_rejected(
    site: DaytimeSite, caplog: pytest.LogCaptureFixture
) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), B)
    assert [row["kind_token"] for row in site.rows()] == [W]

    seen = at("9:05")
    site.hook.clock = lambda: seen
    bad_pairs = [
        (at("9:04"), at("9:00")),  # completed_at < instructed_at
        (at("9:10"), at("9:15")),  # instructed_at > seen_at（未来时间）
        (at("9:00"), at("12:00")),  # completed_at > seen_at（未来结束）
    ]
    with caplog.at_level(logging.WARNING, logger="habitus.daytime_gate"):
        for index, (start, end) in enumerate(bad_pairs):
            asyncio.run(
                site.hook.recorded(
                    key=f"bad-ts#{index}",
                    conversation="conv-bad",
                    kind_token=continued_token(Lane.SESSION),
                    instructed_at=start,
                    completed_at=end,
                    judgement_id=f"{index}" * 64,
                    continued_token=W,
                )
            )

    assert site.hook._active == []
    assert len([record for record in caplog.records if record.name == "habitus.daytime_gate"]) == 3
    # 未来时间戳没有污染活跃态，W 仍然正常挂出
    assert [row["kind_token"] for row in site.rows()] == [W]


def test_same_day_rewrites_of_weights_gate_and_concepts_invalidate_cache_immediately(site: DaytimeSite) -> None:
    # 1. 同日重写权重表（同一 cutoff=YESTERDAY）
    site.table(entry(W, bias=-1.0), through=YESTERDAY)
    site.record(at("8:00"), at("8:05"), A)
    assert site.rows() == []

    site.table(entry(W, bias=1.0), through=YESTERDAY)
    site.record(at("8:10"), at("8:15"), B)
    assert [row["kind_token"] for row in site.rows()] == [W]

    # 2. 同日重写提醒表（同一 day=YESTERDAY，抬高门禁线）
    site.gate(YESTERDAY, 0.65)
    site.record(at("8:20"), at("8:25"), C)
    assert [row["kind_token"] for row in site.rows()] == [W]

    site.gate(YESTERDAY, 0.75)
    site.record(at("8:30"), at("8:35"), C)
    assert site.rows() == []

    # 3. 恢复门禁线并先写入无上下级关系的两个概念，再同日覆写 W 的概念把 A 纳入下级并更新词表版本
    site.gate(YESTERDAY, 0.65)
    site.hook.concepts.write(
        ConceptDefinition(
            name=A,
            definition="写周报",
            role=ConceptRole.BEHAVIOR,
            source=ConceptSource(ConceptOrigin.VOCABULARY),
            created_at=at("0:00"),
            classes=(A,),
            lane="session",
            title="写周报",
        )
    )
    site.hook.concepts.write(
        ConceptDefinition(
            name=W,
            definition="写各类报告",
            role=ConceptRole.BEHAVIOR,
            source=ConceptSource(ConceptOrigin.VOCABULARY),
            created_at=at("0:00"),
            classes=(W,),
            lane="session",
            title="写报告",
        )
    )
    site.hook.concepts.write_synced_version(1)
    site.record(at("9:30"), at("9:35"), A)
    assert [row["kind_token"] for row in site.rows()] == [W]  # 此时 A 还不是 W 的下级

    site.hook.concepts.write(
        ConceptDefinition(
            name=W,
            definition="写各类报告",
            role=ConceptRole.BEHAVIOR,
            source=ConceptSource(ConceptOrigin.VOCABULARY),
            created_at=at("0:00"),
            classes=(W, A),
            lane="session",
            title="写报告",
        )
    )
    site.hook.concepts.write_synced_version(2)
    site.record(at("9:40"), at("9:45"), B)  # A 9:30-9:35 仍在 45 分钟窗口内，已成为 W 的下级 → 抑制 W
    assert site.rows() == []


def flat(bias: float, last: date) -> WordEntry:
    """W 只有偏置；``last`` 是表里它最近一次做的那一天（表的截止日不早于它）。"""

    return WordEntry(W, bias, {}, {}, 20, 1.0, last, (last,), last - timedelta(30))


def concept(word: str, classes: tuple[str, ...], title: str) -> ConceptDefinition:
    return ConceptDefinition(
        name=word,
        definition=title,
        role=ConceptRole.BEHAVIOR,
        source=ConceptSource(ConceptOrigin.VOCABULARY),
        created_at=at("0:00"),
        classes=classes,
        lane="session",
        title=title,
    )


def test_rewriting_the_weight_table_fallen_back_to_invalidates_the_cache(site: DaytimeSite) -> None:
    older = YESTERDAY - timedelta(days=1)
    site.table(flat(-1.0, older), through=older)
    site.table(entry(W, bias=1.0), through=YESTERDAY)
    store = site.hook.weights
    store.path(YESTERDAY).write_text("{broken", encoding="utf-8")  # 最新一张坏了：退到前一代
    site.record(at("8:00"), at("8:05"), A)
    assert site.rows() == []

    rewritten = WeightTable("session", older, 4.0, 0.25, 0.93, 30, 6, 0.6, {W: flat(1.0, older)})
    store.path(older).write_text(encode_table(rewritten), encoding="utf-8")  # 退到的那一张被重写
    site.record(at("8:10"), at("8:15"), B)

    assert [row["kind_token"] for row in site.rows()] == [W]


def test_rewriting_the_gate_record_fallen_back_to_invalidates_the_cache(site: DaytimeSite) -> None:
    older = YESTERDAY - timedelta(days=1)
    site.table(entry(W, bias=1.0))  # 把握约 0.731
    site.gate(older, 0.75)
    site.gate(YESTERDAY, 0.65)
    site.hook.gate.path(YESTERDAY).write_text("{broken", encoding="utf-8")  # 最新一份坏了：退到前一份
    site.record(at("8:00"), at("8:05"), A)
    assert site.rows() == []

    site.gate(older, 0.65)  # 退到的那一份被重写
    site.record(at("8:10"), at("8:15"), B)

    assert [row["kind_token"] for row in site.rows()] == [W]


def test_rewriting_only_a_concept_file_invalidates_the_cache(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    concepts = site.hook.concepts
    concepts.write(concept(A, (A,), "写周报"))
    concepts.write(concept(W, (W,), "写报告"))
    version = concepts.directory / SYNCED_FILENAME
    before = version.read_bytes() if version.exists() else None
    site.record(at("9:30"), at("9:35"), A)
    assert [row["kind_token"] for row in site.rows()] == [W]  # A 还不是 W 的下级

    concepts.write(concept(W, (W, A), "写报告"))  # 只改概念文件
    site.record(at("9:40"), at("9:45"), B)

    assert (version.read_bytes() if version.exists() else None) == before
    assert site.rows() == []  # A 9:30 开始、仍在窗口内，已是 W 的下级


def test_without_a_concepts_fingerprint_the_cache_is_not_trusted(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.table(entry(W, bias=1.0))
    concepts = site.hook.concepts
    original = concepts.read_all
    reads: list[int] = []

    def counted() -> Any:
        reads.append(1)
        return original()

    monkeypatch.setattr(daytime_gate, "_concepts_fingerprint", lambda _directory: None)
    monkeypatch.setattr(concepts, "read_all", counted)
    site.record(at("8:00"), at("8:05"), A)
    site.record(at("8:10"), at("8:15"), B)

    assert len(reads) == 2


def test_a_table_file_that_cannot_be_stat_is_read_again_on_every_turn(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.table(entry(W, bias=1.0))
    site.gate(YESTERDAY, 0.65)
    hook = site.hook
    reads = {"weights": 0, "gate": 0}
    weights_latest, gate_latest = hook.weights.latest, hook.gate.latest

    def weights_counted(*args: Any, **kwargs: Any) -> Any:
        reads["weights"] += 1
        return weights_latest(*args, **kwargs)

    def gate_counted(*args: Any, **kwargs: Any) -> Any:
        reads["gate"] += 1
        return gate_latest(*args, **kwargs)

    broken = hook.weights.path(YESTERDAY)

    def _strip_ext(value: Any) -> str:
        text = os.fspath(value)
        if text.startswith("\\\\?\\UNC\\"):
            return "\\\\" + text[len("\\\\?\\UNC\\") :]
        return text.removeprefix("\\\\?\\")

    broken_norm = os.path.normcase(_strip_ext(broken))

    def lstat(path: Any) -> Any:
        if os.path.normcase(_strip_ext(path)) == broken_norm:
            raise OSError("stat failed")
        return os.lstat(path)

    monkeypatch.setattr(hook.weights, "latest", weights_counted)
    monkeypatch.setattr(hook.gate, "latest", gate_counted)
    with monkeypatch.context() as patch:
        patch.setattr(daytime_gate, "os", SimpleNamespace(lstat=lstat, scandir=os.scandir))
        site.record(at("8:00"), at("8:05"), A)
        site.record(at("8:10"), at("8:15"), B)
        assert reads == {"weights": 2, "gate": 2}  # 两轮都不信缓存
        assert [item[1] for item in hook._material.marker[1]] == [-1]

    site.record(at("8:20"), at("8:25"), C)
    site.record(at("8:30"), at("8:35"), C)
    assert reads == {"weights": 3, "gate": 3}  # 取得到指纹以后：重读一次，下一轮命中缓存


def test_a_look_crossing_midnight_while_reading_does_not_publish_the_day_before(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    _say(site)
    hung = site.rows()
    outlet = site.hook.outlet
    original = outlet.publish_opportunities
    published: list[object] = []

    def spy(*args: Any, **kwargs: Any) -> int:
        published.append(kwargs.get("now"))
        return original(*args, **kwargs)

    monkeypatch.setattr(outlet, "publish_opportunities", spy)
    moments = [at("23:59") + timedelta(seconds=59), at("0:00", DAY + timedelta(days=1)) + timedelta(seconds=1)]
    site.hook.clock = lambda: moments.pop(0) if len(moments) > 1 else moments[0]  # 读完表已过午夜
    asyncio.run(
        site.hook.recorded(
            key="conv-late#0-1",
            conversation="conv-late",
            kind_token=not_event_token(Lane.SESSION),
            instructed_at=at("23:50"),
            completed_at=at("23:59"),
            judgement_id="n" * 64,
        )
    )

    assert published == []
    assert site.rows() == hung


def test_the_clock_read_after_the_tables_expires_spans_writes_the_line_and_publishes(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.table(entry(W, bias=1.0))
    hook = site.hook
    hook._note_active("conv-w#0", continued_token(Lane.SESSION), W, at("8:55"), at("9:00"), at("9:00"))
    site.record(at("9:01"), at("9:05"), B)
    assert site.of(W) == [] and site.rows() == []  # 续话 9:00 结束，还在窗口内
    original = hook.outlet.publish_opportunities
    published: list[object] = []

    def spy(*args: Any, **kwargs: Any) -> int:
        published.append(kwargs.get("now"))
        return original(*args, **kwargs)

    monkeypatch.setattr(hook.outlet, "publish_opportunities", spy)
    moments = [at("9:10"), at("9:20")]
    hook.clock = lambda: moments.pop(0) if len(moments) > 1 else moments[0]  # 读盘期间钟从 9:10 走到 9:20
    asyncio.run(
        hook.recorded(
            key="conv-n#0-1",
            conversation="conv-n",
            kind_token=not_event_token(Lane.SESSION),
            instructed_at=at("9:06"),
            completed_at=at("9:09"),
            judgement_id="n" * 64,
        )
    )

    assert hook._active == []  # 按 9:20 过期（按 9:10 还在 15 分钟窗口内）
    (line,) = site.of(W)
    assert datetime.fromisoformat(line["seen_at"]) == at("9:20") and line["key"] == "conv-n#0-1"
    assert published == [at("9:20")]
    assert [row["kind_token"] for row in site.rows()] == [W]


def test_one_look_resolves_the_vocabulary_once_for_the_tree_the_unsealed_and_active_spans(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), A, said="写周报")
    site.reduce()  # A 那一轮真的落了树
    site.record(at("9:00"), at("9:05"), W, said="写报告第一段")  # 这一轮还没落树
    reader = site.hook.reader
    original_kinds, original_read_days = reader.kinds, reader.read_days
    original_today, original_spans = daytime_gate.today_events, daytime_gate._active_spans
    taken: list[object] = []
    used: dict[str, Any] = {}

    def kinds() -> Any:
        resolution = original_kinds()
        taken.append(resolution)  # 读树里再取也算在内
        return resolution

    def read_days(days: Any, **kwargs: Any) -> Any:
        found = original_read_days(days, **kwargs)
        used["tree"], used["on_tree"] = kwargs.get("resolve"), found[0].records
        return found

    def today(rows: Any, *args: Any, **kwargs: Any) -> Any:
        used["unsealed"], used["rows"] = kwargs["resolve"], rows
        return original_today(rows, *args, **kwargs)

    def spans(active: Any, parents: Any, **kwargs: Any) -> Any:
        used["active"], used["spans"] = kwargs["resolve"], list(active)
        return original_spans(active, parents, **kwargs)

    monkeypatch.setattr(reader, "kinds", kinds)
    monkeypatch.setattr(reader, "read_days", read_days)
    monkeypatch.setattr(daytime_gate, "today_events", today)
    monkeypatch.setattr(daytime_gate, "_active_spans", spans)

    site.record(at("9:55"), at("10:00"), Continue(said="写报告第一段"))

    assert len(taken) == 1  # 整轮只取一次
    assert used["tree"] is taken[0] and used["unsealed"] is taken[0] and used["active"] is taken[0]
    assert [record.kind_token for record in used["on_tree"]] == [A]  # 树上真有记录
    assert W in {row["kind_token"] for row in used["rows"]}  # 还没落树的 W 那一轮
    assert [item.word for item in used["spans"]] == [W]  # 续话指向 W
    assert site.rows() == []  # W 9:05 结束已过窗口，靠续话仍算在做


def test_many_continued_turns_of_one_word_do_not_push_out_another_word(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0), entry(V, bias=1.0))
    site.record(at("8:00"), at("8:05"), B)
    assert sorted(row["kind_token"] for row in site.rows()) == sorted([V, W])
    hook, marker = site.hook, continued_token(Lane.SESSION)
    hook._note_active("conv-v#0", marker, V, at("9:48"), at("9:50"), at("9:50"))  # V：距 10:00 十分钟
    for index in range(300):  # W：300 轮更新的续话
        start = at("9:51") + timedelta(seconds=index)
        hook._note_active(f"conv-w#{index}", marker, W, start, start + timedelta(seconds=1), at("10:00"))

    assert len(hook._active) <= 256
    assert sorted(item.word for item in hook._active) == sorted([V, W])  # 同一个词只占一条
    assert [item.last_seen for item in hook._active if item.word == W] == [at("9:56")]

    hook.clock = lambda: at("10:00")
    asyncio.run(
        hook.recorded(
            key="conv-x#0-1",
            conversation="conv-x",
            kind_token=not_event_token(Lane.SESSION),
            instructed_at=at("9:58"),
            completed_at=at("9:59"),
            judgement_id="x" * 64,
        )
    )

    assert V in {item.word for item in hook._active}
    assert site.rows() == []  # V 经续话活跃区间仍算在做，W 也是：都收回


def test_a_late_older_span_of_the_same_word_does_not_replace_the_newer_one(site: DaytimeSite) -> None:
    hook, marker = site.hook, continued_token(Lane.SESSION)
    hook._note_active("conv-w#1", marker, W, at("9:40"), at("9:50"), at("10:00"))
    hook._note_active("conv-w#0", marker, W, at("9:20"), at("9:30"), at("10:00"))  # 晚到的旧区间
    hook._note_active("conv-w#2", marker, W, at("9:45"), at("9:50"), at("10:00"))  # 一样晚、开始更晚

    assert [(item.started_at, item.last_seen) for item in hook._active] == [(at("9:40"), at("9:50"))]


def test_a_continued_child_without_its_own_concept_still_holds_back_its_parent(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.hook.concepts.write(concept(W, (W, A), "写报告"))  # A 只被 W 管着，没有自己的概念
    # BUG-17 ①：9:00–9:05 记录下级 A 时，parents_of 已将 A 归到 W，doing_now 窗口内立刻压住 W
    site.record(at("9:00"), at("9:05"), A, said="写周报第一段")
    assert site.rows() == []

    # 9:30–9:35 过了 15 分钟 doing_now 窗口后，来一轮非事件，W 正常挂出
    site.record(at("9:30"), at("9:35"), NONE)
    assert [row["kind_token"] for row in site.rows()] == [W]

    # 10:00–10:05 续话指向 A：仍经 ActiveSpan 压住 W，且事件与 material.parents 一致归到 W
    site.record(at("10:00"), at("10:05"), Continue(said="写周报第一段"))

    assert site.rows() == []
    material = site.hook._material
    assert material.parents[A] == (W,)
    events = site.hook._events(DAY, material.parents, resolve=None)
    assert [event.parents for event in events if event.word == A] == [(W,)]


def test_a_pick_ending_pending_after_asking_again_takes_back_a_claimed_request(site: DaytimeSite) -> None:
    _say(site)
    site.claim("c1", at("8:10"))
    site.ask("c1", "该写报告了", at("8:12"))
    assert [row["request_id"] for row in site.rows()] == [ID1]
    asked = site.router.count("pick")

    site.router.picks.extend([Raw("我觉得是写报告"), Raw("{坏的")])
    _turn, outcome = site.record(at("8:20"), at("8:25"), Raw("还是不对"))

    assert site.router.count("pick") == asked + 3  # 重问用尽
    assert (outcome.disposition.value, outcome.kind_token) == ("recorded", pending_token(Lane.SESSION))
    assert site.rows() == []


def test_cancellation_never_allows_two_look_threads_to_overlap(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), A)
    entered = threading.Event()
    release = threading.Event()
    counter_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    calls = 0
    original_publish = site.hook.outlet.publish_opportunities

    def guarded_publish(*args: Any, **kwargs: Any) -> int:
        nonlocal in_flight, max_in_flight, calls
        with counter_lock:
            calls += 1
            call_no = calls
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            if call_no == 1:
                entered.set()
                assert release.wait(timeout=5)
            return original_publish(*args, **kwargs)
        finally:
            with counter_lock:
                in_flight -= 1

    monkeypatch.setattr(site.hook.outlet, "publish_opportunities", guarded_publish)
    site.hook.clock = lambda: at("8:20")

    async def scenario() -> None:
        first = asyncio.create_task(
            site.hook.recorded(
                key="cancel#1",
                conversation="conv-c",
                kind_token=not_event_token(Lane.SESSION),
                instructed_at=at("8:10"),
                completed_at=at("8:15"),
                judgement_id="1" * 64,
            )
        )
        await asyncio.to_thread(entered.wait, 5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(
            site.hook.recorded(
                key="cancel#2",
                conversation="conv-c",
                kind_token=not_event_token(Lane.SESSION),
                instructed_at=at("8:16"),
                completed_at=at("8:18"),
                judgement_id="2" * 64,
            )
        )
        await asyncio.sleep(0.05)
        assert max_in_flight == 1
        release.set()
        await second

    asyncio.run(scenario())
    assert calls == 2 and max_in_flight == 1


def test_active_span_never_enters_open_segments_or_mutates_events(site: DaytimeSite) -> None:
    """``ActiveSpan`` 只用于 ``doing_now``，绝不混进 ``open_segments``，也不会改变任何判断与事件。"""

    # W 只有在今天真的出现过 A 事件时才会到线
    site.table(rising())
    site.record(at("23:00", YESTERDAY), at("23:05", YESTERDAY), A, said="昨天写周报")
    site.reduce()

    # 今天只有 B 和一条续话指向昨天 A 的轮次：A 只登记为 ActiveSpan，绝不能触发 ("今天做过", A) 让 W 到线
    site.record(at("8:00"), at("8:05"), B)
    _turn, outcome = site.record(at("8:10"), at("8:15"), Continue(said="昨天写周报"))

    assert (outcome.kind_token, outcome.continued_token) == ("s-续话", A)
    assert len(site.hook._active) == 1 and site.hook._active[0].word == A
    assert site.lines() == [] and site.rows() == []
    stored = [item for item in site.session.judgements.list() if item["judgement_id"] == outcome.judgement_id]
    assert len(stored) == 1 and stored[0]["kind_token"] == "s-续话" and "continued_token" not in stored[0]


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

    def then_reduce(days: Any, **kwargs: Any) -> Any:
        found = original(days, **kwargs)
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
    from concurrent.futures import ThreadPoolExecutor

    from habitus.runtime.daytime_log import DaytimeLog
    from tests.unit.runtime.test_daytime_log import a_line

    log = site.hook.log

    # 多实例 + 多线程同时追加同一日文件，并用 Future.result() 严格回收工作线程异常
    logs = [DaytimeLog(log.root, lane=log.lane) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(logs[index % len(logs)].append, a_line(segment=index)) for index in range(40)]
        for future in futures:
            future.result()

    raw_lines = [line for line in log.path(DAY).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_lines) == 40
    read = log.read(DAY)
    assert read.unreadable == 0 and sorted(line.segment for line in read.lines) == list(range(40))


# ── BUG-25④：续话活跃区间重启持久化、过期清理、坏文件/写失败降级与 60s 时钟抖动容差 ───────


def test_active_span_survives_restart_and_expires_after_doing_now_window(tmp_path: Path) -> None:
    """续话活跃区间原子落盘到 ``DaytimeLog`` 目录下的 ``_active_spans.json``：进程重启后仍在 ``doing_now`` 窗口内
    继续抑制误提醒；超出窗口后自动失效并清理落盘文件，再次重启不会复活。"""

    first = DaytimeSite(tmp_path)
    first.table(entry(W, bias=1.0))
    first.record(at("10:00"), at("10:05"), W, said="起草第一版报告")
    first.record(at("10:12"), at("10:15"), Continue(said="起草第一版报告"))
    active_file = first.hook.log.directory / "_active_spans.json"
    assert active_file.is_file()
    first.close()

    # 重启后：原始 W(10:00-10:05) 已过 15 分钟窗口，但续话(10:12-10:15) 距 10:25:30 仅 10.5 分钟 → 仍挡住 W
    again = DaytimeSite(tmp_path)
    try:
        assert [item.word for item in again.hook._active] == [W]
        again.record(at("10:22"), at("10:25"), B, conversation="conv-after-restart")
        assert again.rows() == [] and again.of(W) == []

        # 10:35:30 距续话结束 10:15 已超过 15 分钟 → 自动失效、清理落盘文件并挂出 W
        again.record(at("10:32"), at("10:35"), NONE, conversation="conv-expired")
        assert [row["kind_token"] for row in again.rows()] == [W]
        assert again.hook._active == [] and not active_file.exists()
    finally:
        again.close()

    third = DaytimeSite(tmp_path)
    try:
        assert third.hook._active == []
    finally:
        third.close()


def test_corrupt_active_spans_file_degrades_safely_on_restart(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """``_active_spans.json`` 损坏或混有非法条目时写 warning 并安全降级，合法条目保留、坏条目跳过且不阻塞主流程。"""

    # 1. 完全损坏的 JSON
    dir_broken = tmp_path / "broken"
    first = DaytimeSite(dir_broken)
    first.table(entry(W, bias=1.0))
    active_file = first.hook.log.directory / "_active_spans.json"
    first.close()
    active_file.parent.mkdir(parents=True, exist_ok=True)
    active_file.write_text("{broken json", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="habitus.daytime_gate"):
        again = DaytimeSite(dir_broken)
    try:
        assert again.hook._active == []
        assert any("unreadable active spans" in rec.getMessage() for rec in caplog.records)
        again.record(at("10:00"), at("10:05"), B)
        assert [row["kind_token"] for row in again.rows()] == [W]
    finally:
        again.close()

    # 2. 混有合法条目与非法条目（非字典、外支词、无时区、倒挂区间）
    caplog.clear()
    dir_partial = tmp_path / "partial"
    second = DaytimeSite(dir_partial)
    second.table(entry(W, bias=1.0))
    partial_file = second.hook.log.directory / "_active_spans.json"
    second.close()
    partial_file.parent.mkdir(parents=True, exist_ok=True)
    partial_file.write_text(
        json.dumps(
            {
                "spans": [
                    "not-a-dict",
                    {"word": "p-k0001", "started_at": at("10:12").isoformat(), "last_seen": at("10:15").isoformat()},
                    {"word": W, "started_at": "2026-03-02T10:12:00", "last_seen": at("10:15").isoformat()},
                    {"word": W, "started_at": at("10:16").isoformat(), "last_seen": at("10:15").isoformat()},
                    {"word": W, "started_at": at("10:12").isoformat(), "last_seen": at("10:15").isoformat()},
                ]
            }
        ),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="habitus.daytime_gate"):
        restarted = DaytimeSite(dir_partial)
    try:
        assert [item.word for item in restarted.hook._active] == [W]
        assert len([rec for rec in caplog.records if "malformed active span entry" in rec.getMessage()]) == 4
        restarted.record(at("10:20"), at("10:25"), B)
        assert restarted.rows() == []  # 保留下来的合法活跃区间仍正常挡住 W
    finally:
        restarted.close()


def test_active_span_save_failure_and_memory_only_log_do_not_block_gate(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """写盘失败时只写 warning、内存活跃态照常生效；``log`` 无磁盘路径时安全降级纯内存。"""

    # 纯内存 log 替身（无 root / directory）安全回退不报错
    mem_log = SimpleNamespace()
    assert daytime_gate._load_active(mem_log, lane="session") == []
    daytime_gate._save_active(mem_log, [daytime_gate._ActiveRecord(W, at("10:00"), at("10:05"))])

    # 真实门禁写盘失败时只记 warning，绝不阻塞主流程（先让 W 挂出，再续话验证内存活跃态确实撤回 W）
    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), B)
    assert [row["kind_token"] for row in site.rows()] == [W]

    def broken_replace(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("read-only filesystem")

    monkeypatch.setattr(daytime_gate, "atomic_replace_bytes", broken_replace)
    site.hook.clock = lambda: at("10:15")
    with caplog.at_level(logging.WARNING, logger="habitus.daytime_gate"):
        asyncio.run(
            site.hook.recorded(
                key="conv-ro#1",
                conversation="conv-ro",
                kind_token=continued_token(Lane.SESSION),
                instructed_at=at("10:12"),
                completed_at=at("10:15"),
                judgement_id="r" * 64,
                continued_token=W,
            )
        )
    assert [item.word for item in site.hook._active] == [W]
    assert site.rows() == []
    assert any("were not saved" in rec.getMessage() for rec in caplog.records)


def test_slight_future_clock_skew_within_60s_is_accepted_and_clamped_while_over_60s_is_rejected(
    site: DaytimeSite, caplog: pytest.LogCaptureFixture
) -> None:
    """``_continued_record`` 容忍 ``<= 60s`` 的轻微未来时钟抖动并安全夹回 ``seen_utc``；超过 ``60s`` 或 ``end < start`` 仍拒绝。"""

    site.table(entry(W, bias=1.0))
    site.record(at("8:00"), at("8:05"), B)
    assert [row["kind_token"] for row in site.rows()] == [W]
    seen = at("9:05")
    seen_utc = seen.astimezone(UTC)
    site.hook.clock = lambda: seen

    # 1. 仅 completed_at 超前 30s（<= 60s）：无 warning，夹回 seen_utc 并压住原本挂着的 W
    with caplog.at_level(logging.WARNING, logger="habitus.daytime_gate"):
        asyncio.run(
            site.hook.recorded(
                key="skew-end#1",
                conversation="conv-skew",
                kind_token=continued_token(Lane.SESSION),
                instructed_at=at("9:04"),
                completed_at=seen + timedelta(seconds=30),
                judgement_id="a" * 64,
                continued_token=W,
            )
        )
    assert caplog.records == []
    assert [(item.word, item.started_at, item.last_seen) for item in site.hook._active] == [(W, at("9:04"), seen_utc)]
    assert site.rows() == []

    # 2. 起止同时超前且恰好踩在 +60s 容差边界：先清活跃态确认 W 重新挂出，再验证起止均夹回 seen_utc 并压住 W
    site.hook._active.clear()
    asyncio.run(
        site.hook.recorded(
            key="skew-reset#1",
            conversation="conv-skew",
            kind_token=not_event_token(Lane.SESSION),
            instructed_at=at("9:04"),
            completed_at=at("9:04"),
            judgement_id="e" * 64,
        )
    )
    assert [row["kind_token"] for row in site.rows()] == [W]
    with caplog.at_level(logging.WARNING, logger="habitus.daytime_gate"):
        asyncio.run(
            site.hook.recorded(
                key="skew-both#2",
                conversation="conv-skew",
                kind_token=continued_token(Lane.SESSION),
                instructed_at=seen + timedelta(seconds=20),
                completed_at=seen + timedelta(seconds=60),
                judgement_id="b" * 64,
                continued_token=W,
            )
        )
    assert caplog.records == []
    assert [(item.word, item.started_at, item.last_seen) for item in site.hook._active] == [(W, seen_utc, seen_utc)]
    assert site.rows() == []

    # 3. 超过 60s（+61s）或容差内倒挂（end < start）：全部拒绝并记录 warning，W 重新正常挂出
    site.hook._active.clear()
    rejected = [
        (at("9:04"), seen + timedelta(seconds=61)),
        (seen + timedelta(seconds=61), seen + timedelta(seconds=62)),
        (seen + timedelta(seconds=20), seen + timedelta(seconds=10)),
    ]
    with caplog.at_level(logging.WARNING, logger="habitus.daytime_gate"):
        for index, (start, end) in enumerate(rejected):
            asyncio.run(
                site.hook.recorded(
                    key=f"skew-bad#{index}",
                    conversation="conv-skew",
                    kind_token=continued_token(Lane.SESSION),
                    instructed_at=start,
                    completed_at=end,
                    judgement_id=f"{index}" * 64,
                    continued_token=W,
                )
            )
    assert site.hook._active == []
    assert len([rec for rec in caplog.records if rec.name == "habitus.daytime_gate"]) == 3
    assert [row["kind_token"] for row in site.rows()] == [W]


# ── P6 (L4 Score_Init)：按首次到线冻结把握排队，消除词号饥饿与 0% 队首翻转 ─────


def test_p6_higher_frozen_confidence_outranks_lexicographically_smaller_word_id(site: DaytimeSite) -> None:
    """同 deadline 多个词过线时按冻结把握降序排队，高分大词号（s-k0005）优先于低分小词号（s-k0002），消除词号饥饿。"""

    low_a = entry(A, bias=1.0)  # sigmoid(1.0) ≈ 0.731 > 0.70
    high_w = entry(W, bias=2.0)  # sigmoid(2.0) ≈ 0.881
    site.table(low_a, high_w)

    site.record(at("8:00"), at("8:05"), C)

    rows = site.rows()
    assert [row["kind_token"] for row in rows] == [W, A]
    assert rows[0]["confidence"] == pytest.approx(1 / (1 + math.exp(-2.0)))
    assert rows[1]["confidence"] == pytest.approx(1 / (1 + math.exp(-1.0)))
    site.outlet.clock = lambda: at("8:10")
    (first,) = site.outlet.claim(HOST, "c1", at("8:10"), 1)
    assert first.request_id == ID1


def test_p6_score_fluctuation_across_turns_causes_zero_head_flips(site: DaytimeSite) -> None:
    """首次到线后冻结 confidence 与 formed_at：后续轮次 live score 倒挂时队首 0% 翻转，且重启后仍保锚。"""

    # Turn 1 (8:05, C)：W z=2.0 (~0.881) > V z=1.0 (~0.731)；
    # Turn 2 (9:05, B)：W live 降到 z=1.0 (~0.731)，V live 升到 z=3.0 (~0.953)，两者均仍过线 0.70。
    w_init = 1 / (1 + math.exp(-2.0))
    v_init = 1 / (1 + math.exp(-1.0))
    site.table(
        entry(W, bias=2.0, weights={(TODAY_DID, B): -1.0}),
        entry(V, bias=1.0, weights={(TODAY_DID, B): 2.0}),
    )

    site.record(at("8:00"), at("8:05"), C)
    before = site.rows()
    assert [row["kind_token"] for row in before] == [W, V]
    assert [row["formed_at"] for row in before] == [at("8:05").isoformat(), at("8:05").isoformat()]
    assert before[0]["confidence"] == pytest.approx(w_init)
    assert before[1]["confidence"] == pytest.approx(v_init)

    # 后续轮次 live score 反转：队首严格保持 W 在前，且 formed_at 与 confidence 均不漂移
    site.record(at("9:00"), at("9:05"), B)
    after = site.rows()
    assert [row["kind_token"] for row in after] == [W, V]
    assert after == before


def test_p6_frozen_anchor_survives_restart_while_unclaimed(tmp_path: Path) -> None:
    """进程重启后未领请求从 open.json 恢复冻结的 formed_at 与 confidence，后续刷新不漂移。"""

    w_init = 1 / (1 + math.exp(-2.0))
    first = DaytimeSite(tmp_path)
    first.table(entry(W, bias=2.0, weights={(TODAY_DID, B): -1.0}))
    first.record(at("8:00"), at("8:05"), C)
    before = first.rows()
    assert before[0]["confidence"] == pytest.approx(w_init)
    first.close()

    again = DaytimeSite(tmp_path)
    try:
        again.record(at("9:00"), at("9:05"), B, conversation="conv-after")
        assert again.rows() == before
    finally:
        again.close()


def test_p0_1_live_survival_decays_across_bucket_on_non_event_and_withdraws_stale_opportunity(site: DaytimeSite) -> None:
    """回归 Codex P0-1：11:55 事件（桶 2，R=1.0，p=0.731）挂出提醒后，12:10 收到不产生新事件的「非事件」或「续话」回调进入桶 3（R=0.1，p=0.406），
    必须按此刻真实本地时间重算尾生存并撤回过时提醒，绝不能用 11:55 过期概率继续挂出。"""

    w_surv = WordEntry(
        W,
        1.0,
        {},
        {},
        20,
        1.0,
        YESTERDAY,
        (YESTERDAY,),
        YESTERDAY - timedelta(30),
        survival=(1.0, 1.0, 1.0, 0.1, 0.1, 0.1),
        survival_repeat=(1.0, 1.0, 1.0, 0.1, 0.1, 0.1),
    )
    site.table(w_surv)
    site.record(at("11:50"), at("11:55"), A)
    assert [row["kind_token"] for row in site.rows()] == [W]

    # 12:10 跨入桶 3，收到「非事件」回调：无新事件推进时刻，但按 12:10 真实时刻 p ≈ 0.406 < 0.70 → 立即撤回
    site.record(at("12:08"), at("12:10"), NONE, conversation="conv-noon")
    assert site.rows() == []

    # 再来一次 12:15 的「续话」回调：仍然不发出过时提醒
    site.record(at("12:14"), at("12:15"), Continue(A), conversation="conv-cont")
    assert site.rows() == []


def test_p0_1_future_completion_event_does_not_leak_future_reached_at(site: DaytimeSite) -> None:
    """回归 Codex P0-1：盘上已有未来完成时刻（09:05）的事件，在 08:30 刷新时绝不偷看未来信号或产出未来 reached_at。"""

    site.table(entry(W, bias=-1.0, weights={(TODAY_DID, A): 2.0}))
    site.record(at("8:00"), at("8:05"), B)
    assert site.rows() == []

    # 模拟 09:00–09:05 的 A 已先落盘，随后一轮晚到的 08:25–08:30 回调以 clock=08:30:30 刷新
    site.record(at("9:00"), at("9:05"), A, conversation="conv-later")
    assert [row["kind_token"] for row in site.rows()] == [W]

    site.record(at("8:25"), at("8:30"), NONE, conversation="conv-earlier", seen_at=at("8:30"))
    assert site.rows() == []


def test_word_soft_offset_and_expired_muted_until_and_legacy_files_on_disk(site: DaytimeSite) -> None:
    """覆盖 Pro 测试盲点：词级软偏移生效门槛、到期冷却自动解冻、盘上旧版 v2 权重表 / v1 门禁记录安全跳过。"""

    # W 把握 0.731（< 0.78 被 offset=0.08 拦住），V 把握 0.881（>= 0.78 放行），C 冷却已于昨天到期自动解冻
    site.table(entry(W, bias=1.0), entry(V, bias=2.0), entry(C, bias=1.0))
    site.gate(
        YESTERDAY,
        0.70,
        {
            W: WordGate(offset=0.08),
            V: WordGate(offset=0.08),
            C: WordGate(offset=0.0, muted_until=YESTERDAY),
        },
    )
    site.record(at("8:00"), at("8:05"), A)
    assert sorted(row["kind_token"] for row in site.rows()) == sorted([C, V])

    # 盘上出现 v1 旧版门禁记录：自动跳过并回退到合法 v2 记录（若无则起步表）
    old_gate_day = YESTERDAY - timedelta(days=1)
    site.hook.gate.path(YESTERDAY).write_text('{"schema":"habitus.scene.gate/v1"}', encoding="utf-8")
    assert not site.hook.gate.path(old_gate_day).exists()
    site.record(at("9:00"), at("9:05"), B)
    # 回退起步表（基准 0.70、零偏移）：W / V / C 全部放行
    assert sorted(row["kind_token"] for row in site.rows()) == sorted([C, V, W])


def test_clock_skew_within_slack_blocks_immediate_self_reminder_and_midnight_late_turn_keeps_bucket(
    site: DaytimeSite,
) -> None:
    """回归 Helium + Hydrogen P1：<=60s 轻微正向时钟抖动下，刚做完 W 立刻被 doing_now 拦截不误提醒、触发词 A 正常触发；
    跨午夜晚到旧轮保持 last.at 所在桶而不被次日钟压到最后一桶。"""

    w_surv = WordEntry(
        W,
        1.0,
        {},
        {},
        20,
        1.0,
        YESTERDAY - timedelta(days=1),
        (YESTERDAY - timedelta(days=1),),
        YESTERDAY - timedelta(30),
        survival=(1.0, 1.0, 1.0, 0.9, 0.8, 0.1),
        survival_repeat=(1.0, 1.0, 1.0, 0.9, 0.8, 0.1),
    )
    site.table(w_surv, through=YESTERDAY - timedelta(days=1))
    # 1. 宿主钟快于服务端 4 秒：W 刚在 10:00:05-10:00:06 做完，clock=10:00:02 → doing_now 必须拦截 W，不挂出提醒
    site.record(at("9:00"), at("9:05"), A)
    assert [row["kind_token"] for row in site.rows()] == [W]
    site.record(
        at("10:00") + timedelta(seconds=5),
        at("10:00") + timedelta(seconds=6),
        W,
        conversation="conv-skew",
        seen_at=at("10:00") + timedelta(seconds=2),
    )
    assert site.rows() == []

    # 2. 跨午夜晚到旧轮（YESTERDAY 10:00 桶 2，R=1.0→p=0.731；若误按次日 00:05 压到桶 5 则 R=0.1→p=0.406 < 0.70 丢行）
    site.record(
        at("10:00", YESTERDAY),
        at("10:05", YESTERDAY),
        A,
        conversation="conv-late-surv",
        seen_at=at("0:05", DAY),
    )
    (late_line,) = site.lines(YESTERDAY)
    assert late_line["word"] == W and late_line["confidence"] == pytest.approx(HIGH)


def test_naive_clock_long_skewed_span_and_dst_fallback_bucket_monotonicity(site: DaytimeSite) -> None:
    """回归 Hydrogen Bug 1/2 + Carbon Bug 5：
    1. ``_look`` 收到无时区 ``clock()`` 时直接拒收不写坏行也不污染 ``_recorded``；
    2. 起点轻微前倾（<=60s）但结束超过 +60s 的长事件仍纳入 ``doing_now`` 拦截；
    3. DST 回拨导致钟面桶号回落（48 桶：01:45 EDT 桶 3 → 01:15 EST 桶 2）时不抬升过线复活提醒。"""

    from zoneinfo import ZoneInfo

    from habitus.runtime.daytime_gate import _skewed_active_spans
    from habitus.scene.weights import Event
    from habitus.scene.weights.gate import doing_now

    # 1. naive clock：不写坏行、不挂出口、后续正常带时区时钟照常记行
    site.table(entry(W, bias=1.0))
    naive_now = datetime(DAY.year, DAY.month, DAY.day, 11, 55, 0)
    site.record(at("8:00"), at("8:05"), A, seen_at=naive_now)
    read_after_naive = site.hook.log.read(DAY)
    assert read_after_naive.lines == () and read_after_naive.unreadable == 0 and site.rows() == []
    site.record(at("8:10"), at("8:15"), B, conversation="conv-aware")
    assert len(site.hook.log.read(DAY).lines) == 1 and [row["kind_token"] for row in site.rows()] == [W]

    # 2. start_utc in (seen_utc, seen_utc+60s] 且 end_utc > seen_utc+60s 仍被 doing_now 拦截
    seen_utc = at("10:00").astimezone(UTC)
    long_ev = Event(W, "session", DAY, seen_utc + timedelta(seconds=10), seen_utc + timedelta(seconds=120))
    skewed = _skewed_active_spans((long_ev,), seen_utc, seen_utc + timedelta(seconds=60))
    assert len(skewed) == 1 and doing_now((long_ev,), W, seen_utc, 900, active=skewed)

    # 3. DST 回拨 48 桶：01:45 EDT（桶 3，p=0.678 < 0.70）后 30 分钟到 01:15 EST（桶 2，真实更晚但桶号更小），绝不复活提醒
    ny = ZoneInfo("America/New_York")
    fall_day = date(2026, 11, 1)
    prev_day = date(2026, 10, 31)
    surv48 = tuple(1.0 if idx <= 2 else 0.70 for idx in range(48))
    w_dst = WordEntry(W, 0.95, {(TODAY_DID, A): 0.01}, {}, 10, 1.0, prev_day, (prev_day,), prev_day, surv48, surv48)
    site.hook.zone = ny
    site.hook.config = replace(site.hook.config, survival_buckets=48)
    site.hook.weights.write(
        WeightTable("session", prev_day, 4.0, 0.25, 0.93, 30, 48, 0.6, {W: w_dst})
    )
    site.record(
        datetime(2026, 11, 1, 1, 40, tzinfo=ny, fold=0),
        datetime(2026, 11, 1, 1, 45, tzinfo=ny, fold=0),
        A,
        conversation="conv-dst-1",
        seen_at=datetime(2026, 11, 1, 1, 46, tzinfo=ny, fold=0),
    )
    assert site.rows() == []
    site.record(
        datetime(2026, 11, 1, 1, 10, tzinfo=ny, fold=1),
        datetime(2026, 11, 1, 1, 15, tzinfo=ny, fold=1),
        NONE,
        conversation="conv-dst-2",
        seen_at=datetime(2026, 11, 1, 1, 15, tzinfo=ny, fold=1),
    )
    assert site.rows() == [] and site.lines(fall_day) == []


def test_win32_fingerprints_use_extended_path_without_touching_monkeypatched_os_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归 Windows CI #6953、_concepts_fingerprint 长路径与 st_ino=0 漏检：
    在非 Windows 机器上也直接验证 win32 分支经 extended_path 调 lstat/scandir、概念条目改走 os.lstat 取真实 inode，
    且绝不访问模块级 os.path/os.fspath。"""

    import sys

    import habitus.infrastructure.store.filesystem as fs_pkg

    target_file = tmp_path / "2026-03-01.json"
    target_file.write_text("{}", encoding="utf-8")
    concepts_dir = tmp_path / "concepts"
    concepts_dir.mkdir()
    concept_file = concepts_dir / "s-k0005.md"
    concept_file.write_text("x", encoding="utf-8")

    seen_lstat: list[str] = []
    seen_scandir: list[str] = []
    real_lstat, real_scandir = os.lstat, os.scandir
    fake_ino: list[int | None] = [None]

    def _fake_ext(p: Any) -> str:
        text = str(p)
        if text.startswith("\\\\?\\"):
            return text
        if text.startswith("\\\\"):
            return "\\\\?\\UNC\\" + text[2:]
        return "\\\\?\\" + text

    def _real_path(text: str) -> str:
        if os.name == "nt":
            return text
        if text.startswith("\\\\?\\UNC\\"):
            return "\\\\" + text[len("\\\\?\\UNC\\") :]
        return text.removeprefix("\\\\?\\")

    def fake_lstat(p: Any) -> Any:
        text = str(p)
        seen_lstat.append(text)
        if fake_ino[0] is not None:
            return SimpleNamespace(st_mtime_ns=12345, st_size=438, st_ino=fake_ino[0])
        return real_lstat(_real_path(text))

    def fake_scandir(p: Any) -> Any:
        text = str(p)
        seen_scandir.append(text)
        return real_scandir(_real_path(text))

    fake_win = SimpleNamespace(extended_path=_fake_ext)
    monkeypatch.setattr(daytime_gate, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(fs_pkg, "windows_api", fake_win, raising=False)
    monkeypatch.setitem(sys.modules, "habitus.infrastructure.store.filesystem.windows_api", fake_win)
    # 故意只放 lstat/scandir（不含 path/fspath），复现 #6953 的 monkeypatch 形态
    monkeypatch.setattr(daytime_gate, "os", SimpleNamespace(lstat=fake_lstat, scandir=fake_scandir))

    fp = daytime_gate._file_fingerprint(target_file)
    cp = daytime_gate._concepts_fingerprint(concepts_dir)
    assert fp[0] == "2026-03-01.json" and fp[1] >= 0
    assert cp is not None and len(cp) == 1 and cp[0][0] == "s-k0005.md"
    expected_entry = _fake_ext(concept_file) if os.name == "nt" else str(concept_file)
    assert seen_lstat == [_fake_ext(target_file), expected_entry]
    assert seen_scandir == [_fake_ext(concepts_dir)]

    # 同名、同字节数、同 mtime 的原子替换（仅 st_ino 变化）：走 os.lstat 必须捕获，绝不被 DirEntry.stat() 的 st_ino=0 漏掉
    fake_ino[0] = 1001
    before_replace = daytime_gate._concepts_fingerprint(concepts_dir)
    fake_ino[0] = 1002
    after_replace = daytime_gate._concepts_fingerprint(concepts_dir)
    assert before_replace == (("s-k0005.md", 12345, 438, 1001),)
    assert after_replace == (("s-k0005.md", 12345, 438, 1002),)
    assert before_replace != after_replace
