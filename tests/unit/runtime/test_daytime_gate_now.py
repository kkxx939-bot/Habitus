"""白天判只看此刻：这一段最后一个时刻在线上才算到线；这个词自己或它的下级有一条事开始在此刻往前 ``merge_window_seconds``
（默认 45 分钟）之内，这一轮不挂、不记。起步的线 0.55；z = 1 时把握约 0.731，z = −1 约 0.269，z = −4 约 0.018。
"看到的时刻"是这一轮结束后 30 秒（``DaytimeSite.record``）。"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.runtime import daytime_gate
from habitus.scene.weights import WordEntry
from habitus.scene.weights.gate_model import Mode, WordGate
from tests.unit.runtime.daytime_site import MISSING, TODAY_DID, YESTERDAY, A, B, C, DaytimeSite, W, at, entry

ID1 = "session.20260302.s-k0005.1"


@pytest.fixture
def site(tmp_path: Path) -> Any:
    built = DaytimeSite(tmp_path)
    yield built
    built.close()


def up_then_down() -> WordEntry:
    """W：一天开始时 z = −1；A 做完到线（z = 1）；B 也做完以后掉下去（z = −2）。"""

    weights: dict[tuple[str, ...], float] = {(TODAY_DID, A): 2.0, (TODAY_DID, B): -3.0}
    return WordEntry(W, -1.0, weights, {}, 20, 1.0, YESTERDAY, (YESTERDAY,), YESTERDAY - timedelta(30))


def rising() -> WordEntry:
    return WordEntry(W, -1.0, {(TODAY_DID, A): 2.0}, {}, 20, 1.0, YESTERDAY, (YESTERDAY,), YESTERDAY - timedelta(30))


# ── 1 把握掉了 ────────────────────────────────────────────────────────────


def test_1_a_segment_that_reached_the_line_and_fell_is_not_hung_or_recorded(site: DaytimeSite) -> None:
    site.table(up_then_down())
    site.record(at("9:00"), at("9:05"), B)
    assert site.of(W) == [] and site.rows() == []

    # 晚到的一轮：A 在 B 之前做完。这一轮第一次看这一段，它的时刻依次是 0.27、0.73（8:05）、0.12（9:05）
    site.record(at("8:00"), at("8:05"), A, conversation="conv-late", seen_at=at("9:10"))

    assert site.of(W) == []
    assert site.rows() == []


# ── 2 先挂后撤 ────────────────────────────────────────────────────────────


def test_2_a_hung_request_is_taken_back_when_the_last_moment_falls(site: DaytimeSite) -> None:
    site.table(up_then_down())
    site.record(at("8:00"), at("8:05"), A)
    assert [row["request_id"] for row in site.rows()] == [ID1]

    site.record(at("9:00"), at("9:05"), B)

    assert site.rows() == []
    assert [(line["segment"], line["verdict"]) for line in site.of(W)] == [(1, "说")]  # 第一轮那一行照旧


# ── 3、4 正在做 ───────────────────────────────────────────────────────────


def _w_done_at_ten_unlooked(site: DaytimeSite, monkeypatch: pytest.MonkeyPatch) -> None:
    """W 10:00–10:05 做了一次；做的那一轮口没看（只看后面那一轮怎么判）。"""

    site.table(entry(W, bias=1.0))

    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("这一轮不看")

    monkeypatch.setattr(site.hook, "_events", broken)
    site.record(at("10:00"), at("10:05"), W)
    monkeypatch.undo()
    assert site.of(W) == [] and site.rows() == []


def test_3_while_he_is_doing_it_nothing_is_hung_or_recorded(site: DaytimeSite, monkeypatch: pytest.MonkeyPatch) -> None:
    _w_done_at_ten_unlooked(site, monkeypatch)

    site.record(at("10:15"), at("10:20"), B)  # 10:20:30 看：W 10:00 开始的，在 45 分钟之内；W 第 2 段最后一个时刻 0.73

    assert site.of(W) == []
    assert site.rows() == []


def test_4_after_the_window_it_is_hung_formed_at_the_last_moment(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))
    site.record(at("10:00"), at("10:05"), W)
    site.record(at("10:15"), at("10:20"), B)

    site.record(at("10:55"), at("11:00"), C)  # 11:00:30 看：过了窗口

    (line,) = site.of(W)
    assert (line["segment"], line["verdict"], line["reached_at"]) == (2, "说", at("11:00").isoformat())
    assert [(row["kind_token"], row["formed_at"]) for row in site.rows()] == [(W, at("11:00").isoformat())]


# ── 5 下级算；窗口配成 0 ──────────────────────────────────────────────────


def _child_then_judge(site: DaytimeSite, monkeypatch: pytest.MonkeyPatch, parents: dict[str, tuple[str, ...]]) -> None:
    """A 10:10–10:12 做了一次（这一轮口没看）；10:20 记下 B 的那一轮判。"""

    monkeypatch.setattr(daytime_gate, "parents_of", lambda _concepts: parents)
    site.table(entry(W, bias=1.0))

    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("这一轮不看")

    with monkeypatch.context() as patch:
        patch.setattr(site.hook, "_events", broken)
        site.record(at("10:10"), at("10:12"), A)
    site.record(at("10:15"), at("10:19"), B, seen_at=at("10:20"))


def test_5_a_child_started_inside_the_window_holds_the_parent(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    _child_then_judge(site, monkeypatch, {A: (W,)})  # A 是 W 的下级

    assert site.of(W) == []
    assert site.rows() == []


def test_5_the_same_turns_without_the_child_relation_hang_the_word(
    site: DaytimeSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    _child_then_judge(site, monkeypatch, {})  # 对照：A 不是 W 的下级

    assert [row["kind_token"] for row in site.rows()] == [W]


def test_5_with_a_window_of_zero_the_word_just_done_is_hung(site: DaytimeSite) -> None:
    site.hook.config = replace(site.hook.config, merge_window_seconds=0)
    site.table(entry(W, bias=1.0))
    site.record(at("10:00"), at("10:05"), W)

    site.record(at("10:15"), at("10:20"), B)

    assert [row["kind_token"] for row in site.rows()] == [W]
    assert [line["verdict"] for line in site.of(W)] == ["说"]


# ── 6 此刻在线上、没在做 ─────────────────────────────────────────────────


def test_6_the_last_moment_over_the_line_and_not_doing_it_says(site: DaytimeSite) -> None:
    site.table(rising())

    site.record(at("8:00"), at("8:05"), A)

    (line,) = site.of(W)
    assert (line["verdict"], line["reached_at"], line["segment"]) == ("说", at("8:05").isoformat(), 1)
    assert [(row["request_id"], row["formed_at"]) for row in site.rows()] == [(ID1, at("8:05").isoformat())]


# ── 7 照旧的 ─────────────────────────────────────────────────────────────


def test_7_at_the_daily_limit_the_segment_is_recorded_and_not_hung(site: DaytimeSite) -> None:
    site.table(rising())
    site.record(at("8:00"), at("8:05"), A)
    site.claim("c1", at("8:10"))
    site.record(at("10:00"), at("10:20"), W)

    site.record(at("11:00"), at("11:10"), A)

    assert [(line["segment"], line["verdict"]) for line in site.of(W)] == [(1, "说"), (2, "第4关")]
    assert site.rows() == []


def test_7_a_silent_word_is_recorded_and_not_hung(site: DaytimeSite) -> None:
    site.gate(YESTERDAY, 0.55, {W: WordGate(Mode.SILENT, 2, 0)})
    site.table(rising())

    site.record(at("8:00"), at("8:05"), A)

    assert [line["verdict"] for line in site.of(W)] == ["第3关"]
    assert site.rows() == []


def test_7_a_first_turn_of_missing_or_pending_opens_and_hangs_immediately(site: DaytimeSite) -> None:
    site.table(entry(W, bias=1.0))

    site.record(at("8:00"), at("8:05"), MISSING)

    (line,) = site.of(W)
    assert (line["segment"], line["verdict"], line["reached_at"]) == (1, "说", at("8:00").isoformat())
    assert [(row["kind_token"], row["formed_at"]) for row in site.rows()] == [(W, at("8:00").isoformat())]


def test_7_a_first_turn_of_pending_opens_and_hangs_immediately(tmp_path: Path) -> None:
    from tests.unit.word_pick.site import Raw

    site = DaytimeSite(tmp_path)
    try:
        site.table(entry(W, bias=1.0))
        site.router.picks.extend([Raw("不是 JSON"), Raw("还是坏的")])

        site.record(at("8:00"), at("8:05"), Raw("第三次还坏"))

        (line,) = site.of(W)
        assert (line["segment"], line["verdict"], line["reached_at"]) == (1, "说", at("8:00").isoformat())
        assert [(row["kind_token"], row["formed_at"]) for row in site.rows()] == [(W, at("8:00").isoformat())]
    finally:
        site.close()
