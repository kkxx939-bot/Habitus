"""一段的更新手算一遍；不知道的段不更新；放 K 遍是接着同一份权重和累计量放。

下面的数是另拿 40 位十进制照公式算出来的，抄成字面数。
起点：常数项 b = 0.2、它的累计量 0.01；权重 A = 0.5（累计量 0.04）、B = −0.3（累计量 0）；α = 0.1。
第 1 段做了（y = 1），三个时刻：在场 A；A、B；A、B、C（C 新，权重 0）。
    p = 0.668187772168166、0.598687660112452、0.598687660112452；改动量（M = 3）A −0.378145635868977、
    B −0.267541559925032、C −0.133770779962516、常数项同 A；累计量先加：A 0.182994121926753、B 0.071578486287119、
    C 0.017894621571780、常数项 0.152994121926753；新权重 = 旧 − 0.1 ÷ (1 + √累计量) × 改动量：
    A 0.526484901957825、B −0.278892876700559、C 0.011798750005441、常数项 0.227182338025324。
第 2 段没做（y = 0），两个时刻：在场 A；A、D（D 新）。两刻 p 都是 0.679977246795010；
    改动量 A = p、D = p ÷ 2、常数项 = p；新权重 A 0.488778459243741、D −0.025372500740751、常数项 0.189076652088995；
    B、C 没在场，不动。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from habitus.scene.weights import Answer, Moment, Segment, Signal, WeightsError
from habitus.scene.weights.training import WordState, train_word, update_segment

A, B, C, D = ("今天做过", "A"), ("今天做过", "B"), ("今天做过", "C"), ("今天做过", "D")
START = datetime(2026, 3, 2, 8, tzinfo=timezone(timedelta(hours=8)))


def near(value: float, expected: float) -> None:
    assert abs(value - expected) < 1e-12, (value, expected)


def segment(answer: Answer, news: list[list[Signal]]) -> Segment:
    moments: list[Moment] = []
    present: tuple[Signal, ...] = ()
    for index, new in enumerate(news):
        present = present + tuple(new)
        at = START + timedelta(minutes=index)
        moments.append(Moment(at=at, new=tuple(new), present=present, source_started_at=at))
    return Segment("w", date(2026, 3, 2), 1, START, START + timedelta(hours=1), answer, tuple(moments), 0)


def start() -> WordState:
    return WordState(bias=0.2, bias_sum=0.01, weights={A: 0.5, B: -0.3}, sums={A: 0.04})


def test_one_segment_update_by_hand() -> None:
    state = start()
    update_segment(state, segment(Answer.DONE, [[A], [B], [C]]), 0.1)
    near(state.sums[A], 0.182994121926753)
    near(state.sums[B], 0.071578486287119)
    near(state.sums[C], 0.017894621571780)
    near(state.bias_sum, 0.152994121926753)
    near(state.weights[A], 0.526484901957825)
    near(state.weights[B], -0.278892876700559)
    near(state.weights[C], 0.011798750005441)
    near(state.bias, 0.227182338025324)
    near(state.confidence([A]), 0.679977246795010)
    update_segment(state, segment(Answer.NOT_DONE, [[A], [D]]), 0.1)
    near(state.sums[A], 0.645363178085675)
    near(state.bias_sum, 0.615363178085675)
    near(state.weights[A], 0.488778459243741)
    near(state.weights[D], -0.025372500740751)
    near(state.bias, 0.189076652088995)
    near(state.weights[B], -0.278892876700559)  # 没在场的不动
    near(state.weights[C], 0.011798750005441)


def test_unknown_segments_do_not_update() -> None:
    with pytest.raises(WeightsError):
        update_segment(WordState(), segment(Answer.UNKNOWN, [[A]]), 0.1)
    with_unknown = train_word(
        [segment(Answer.DONE, [[A]]), segment(Answer.UNKNOWN, [[B]]), segment(Answer.NOT_DONE, [[A]])],
        step=0.1,
        passes=3,
    )
    without = train_word([segment(Answer.DONE, [[A]]), segment(Answer.NOT_DONE, [[A]])], step=0.1, passes=3)
    assert with_unknown == without and B not in with_unknown.weights


def test_passes_continue_from_the_previous_pass() -> None:
    segments = [segment(Answer.DONE, [[A], [B]]), segment(Answer.NOT_DONE, [[A]]), segment(Answer.DONE, [[B], [C]])]
    state = WordState()
    for _ in range(3):
        for item in segments:
            update_segment(state, item, 0.2)
    assert state == train_word(segments, step=0.2, passes=3)
