"""Batch Pure-L2 CCD 逻辑回归单元测试：
- KKT 一阶最优性条件（梯度范数 < 1e-4）在多特征、活跃日指数衰减、不同时刻长度上精确满足；
- 特征与段出现顺序无关（规范字典序扫描保证逐位确定性）；
- 未知段不参与拟合，非法超参报错，``几号`` / ``今天过了`` 防御性过滤，``-0.0`` 归零清洗。
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import pytest

from habitus.scene.weights import Answer, Moment, Segment, Signal, WeightsError
from habitus.scene.weights.model import sigmoid
from habitus.scene.weights.training import WordState, train_word

A, B, C, D = ("今天做过", "A"), ("今天做过", "B"), ("今天做过", "C"), ("今天做过", "D")
CST = timezone(timedelta(hours=8))
DAY0 = date(2026, 3, 2)


def segment(
    answer: Answer,
    news: list[list[Signal]],
    *,
    day: date = DAY0,
    number: int = 1,
) -> Segment:
    start = datetime(day.year, day.month, day.day, 8, tzinfo=CST)
    moments: list[Moment] = []
    present: tuple[Signal, ...] = ()
    for index, new in enumerate(news):
        present = present + tuple(new)
        at = start + timedelta(minutes=index)
        moments.append(Moment(at=at, new=tuple(new), present=present, source_started_at=at))
    return Segment("w", day, number, start, start + timedelta(hours=1), answer, tuple(moments), 0)


def _kkt_residual(
    state: WordState,
    segments: list[Segment],
    *,
    l2: float,
    bias_l2: float,
    decay_gamma: float,
) -> float:
    used = [s for s in segments if s.answer in (Answer.DONE, Answer.NOT_DONE) and s.moments]
    days = sorted({s.day for s in used})
    mx = len(days) - 1
    dwt = {dd: decay_gamma ** (mx - rk) for rk, dd in enumerate(days)}
    grad_b = bias_l2 * state.bias
    grad_w: dict[Signal, float] = {sig: l2 * val for sig, val in state.weights.items()}
    for seg in used:
        wt = dwt[seg.day] / len(seg.moments)
        y = 1.0 if seg.answer is Answer.DONE else 0.0
        for mom in seg.moments:
            sigs = tuple(dict.fromkeys(mom.present))
            z = state.bias + sum(state.weights.get(sig, 0.0) for sig in sigs)
            err = wt * (sigmoid(z) - y)
            grad_b += err
            for sig in sigs:
                grad_w[sig] = grad_w.get(sig, 0.0) + err
    return max([abs(grad_b), *(abs(val) for val in grad_w.values())])


def test_ccd_reaches_strict_kkt_optimum_with_active_day_decay() -> None:
    segments = [
        segment(Answer.DONE, [[A], [B], [C]], day=DAY0),
        segment(Answer.NOT_DONE, [[A], [D]], day=DAY0 + timedelta(days=1)),
        segment(Answer.DONE, [[B], [C]], day=DAY0 + timedelta(days=3)),
        segment(Answer.NOT_DONE, [[D]], day=DAY0 + timedelta(days=4)),
        segment(Answer.DONE, [[A], [C]], day=DAY0 + timedelta(days=6)),
    ]
    state = train_word(segments, l2=4.0, bias_l2=0.25, decay_gamma=0.93, ccd_sweeps=30)
    assert _kkt_residual(state, segments, l2=4.0, bias_l2=0.25, decay_gamma=0.93) < 1e-4
    # C 全是 DONE、D 全是 NOT_DONE：方向严格正确
    assert state.weights[C] > 0.0 and state.weights[D] < 0.0
    assert state.confidence([B, C]) > state.confidence([D])


def test_ccd_is_invariant_to_segment_order_and_defensively_dedups_and_filters_dropped_kinds() -> None:
    segs = [
        segment(Answer.DONE, [[A, ("几号", "2")], [B, ("今天过了", "一半")]], day=DAY0),
        segment(Answer.NOT_DONE, [[B, B], [C]], day=DAY0 + timedelta(days=2)),
        segment(Answer.DONE, [[C], [A]], day=DAY0 + timedelta(days=5)),
    ]
    forward = train_word(segs)
    reversed_order = train_word(list(reversed(segs)))
    assert forward == reversed_order
    assert ("几号", "2") not in forward.weights
    assert ("今天过了", "一半") not in forward.weights


def test_decay_weights_recent_days_more_strongly_than_old_days() -> None:
    # 早期 5 天全是 DONE，最近 5 天全是 NOT_DONE：衰减下权重偏负，不衰减下对称接近 0
    old_done = [segment(Answer.DONE, [[A]], day=DAY0 + timedelta(days=k)) for k in range(5)]
    new_miss = [segment(Answer.NOT_DONE, [[A]], day=DAY0 + timedelta(days=5 + k)) for k in range(5)]
    decayed = train_word(old_done + new_miss, decay_gamma=0.80)
    undecayed = train_word(old_done + new_miss, decay_gamma=1.0)
    assert decayed.bias < undecayed.bias
    assert abs(undecayed.bias) < 1e-4 and abs(undecayed.weights.get(A, 0.0)) < 1e-4


def test_unknown_and_empty_segments_leave_zero_state_without_negative_zero() -> None:
    assert train_word([]) == WordState()
    only_unk = train_word([segment(Answer.UNKNOWN, [[A]])])
    assert only_unk == WordState() and not math.copysign(1.0, only_unk.bias) < 0.0
    with_unknown = train_word(
        [segment(Answer.DONE, [[A]]), segment(Answer.UNKNOWN, [[B]]), segment(Answer.NOT_DONE, [[A]])]
    )
    without = train_word([segment(Answer.DONE, [[A]]), segment(Answer.NOT_DONE, [[A]])])
    assert with_unknown == without and B not in with_unknown.weights


def _independent_newton_solve(
    segments: list[Segment],
    *,
    l2: float,
    bias_l2: float,
    decay_gamma: float,
) -> tuple[float, dict[Signal, float]]:
    """独立全海森阻尼牛顿求解器（纯标准库高斯消元，与 CCD 零共享代码），求解同一严格凸目标的唯一全局最优解。"""

    used = [s for s in segments if s.answer in (Answer.DONE, Answer.NOT_DONE) and s.moments]
    days = sorted({s.day for s in used})
    mx = len(days) - 1
    dwt = {dd: decay_gamma ** (mx - rk) for rk, dd in enumerate(days)}
    feats = sorted({sig for seg in used for mom in seg.moments for sig in dict.fromkeys(mom.present)})
    idx = {sig: i + 1 for i, sig in enumerate(feats)}
    dim = 1 + len(feats)
    rows: list[tuple[float, float, tuple[int, ...]]] = []
    for seg in used:
        wt = dwt[seg.day] / len(seg.moments)
        y = 1.0 if seg.answer is Answer.DONE else 0.0
        for mom in seg.moments:
            cols = (0, *(idx[sig] for sig in dict.fromkeys(mom.present)))
            rows.append((wt, y, cols))
    reg = [bias_l2, *([l2] * len(feats))]
    theta = [0.0] * dim
    for _ in range(40):
        grad = [reg[j] * theta[j] for j in range(dim)]
        hess = [[reg[i] if i == j else 0.0 for j in range(dim)] for i in range(dim)]
        for wt, y, cols in rows:
            p = sigmoid(sum(theta[c] for c in cols))
            err = wt * (p - y)
            curv = wt * p * (1.0 - p)
            for a in cols:
                grad[a] += err
                for b in cols:
                    hess[a][b] += curv
        if max(abs(v) for v in grad) < 1e-11:
            break
        # 高斯主元消元解 hess * step = -grad
        aug = [hess[i] + [-grad[i]] for i in range(dim)]
        for col in range(dim):
            piv = max(range(col, dim), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            div = aug[col][col]
            for r in range(col + 1, dim):
                factor = aug[r][col] / div
                for c in range(col, dim + 1):
                    aug[r][c] -= factor * aug[col][c]
        step = [0.0] * dim
        for r in range(dim - 1, -1, -1):
            step[r] = (aug[r][dim] - sum(aug[r][c] * step[c] for c in range(r + 1, dim))) / aug[r][r]
        theta = [theta[i] + step[i] for i in range(dim)]
    return theta[0], {feats[i]: theta[i + 1] for i in range(len(feats))}


def test_ccd_matches_independent_newton_global_optimum_even_with_collinear_features() -> None:
    # A 与 B 完全共线、不同时刻长度、不均匀活跃日间隔
    segments = [
        segment(Answer.DONE, [[A, B], [C]], day=DAY0),
        segment(Answer.NOT_DONE, [[A, B], [D]], day=DAY0 + timedelta(days=1)),
        segment(Answer.DONE, [[A, B, C]], day=DAY0 + timedelta(days=4)),
        segment(Answer.NOT_DONE, [[D], [A, B]], day=DAY0 + timedelta(days=10)),
        segment(Answer.DONE, [[C]], day=DAY0 + timedelta(days=11)),
    ]
    state = train_word(segments, l2=4.0, bias_l2=0.25, decay_gamma=0.93, ccd_sweeps=30)
    ref_b, ref_w = _independent_newton_solve(segments, l2=4.0, bias_l2=0.25, decay_gamma=0.93)
    assert _kkt_residual(state, segments, l2=4.0, bias_l2=0.25, decay_gamma=0.93) < 1e-4
    assert abs(state.bias - ref_b) < 1e-4
    for sig, val in ref_w.items():
        assert abs(state.weights.get(sig, 0.0) - val) < 1e-4
    # 共线特征 A 与 B 在纯 L2 下平分权重
    assert math.isclose(state.weights[A], state.weights[B], abs_tol=1e-5)


def test_active_day_rank_gap_invariance_and_within_moment_signal_permutation_invariance() -> None:
    dense = [
        segment(Answer.DONE, [[A, B]], day=DAY0),
        segment(Answer.NOT_DONE, [[B, C]], day=DAY0 + timedelta(days=1)),
        segment(Answer.DONE, [[C, A]], day=DAY0 + timedelta(days=2)),
    ]
    sparse = [
        segment(Answer.DONE, [[B, A]], day=DAY0),
        segment(Answer.NOT_DONE, [[C, B]], day=DAY0 + timedelta(days=1)),
        segment(Answer.DONE, [[A, C]], day=DAY0 + timedelta(days=100)),
    ]
    assert train_word(dense) == train_word(sparse)


def test_single_class_words_converge_to_unique_finite_kkt_optimum() -> None:
    for answer in (Answer.DONE, Answer.NOT_DONE):
        segs = [segment(answer, [[A], [B]], day=DAY0 + timedelta(days=k)) for k in range(5)]
        state = train_word(segs, l2=4.0, bias_l2=0.25, decay_gamma=0.93, ccd_sweeps=30)
        assert math.isfinite(state.bias)
        assert _kkt_residual(state, segs, l2=4.0, bias_l2=0.25, decay_gamma=0.93) < 1e-4
        ref_b, ref_w = _independent_newton_solve(segs, l2=4.0, bias_l2=0.25, decay_gamma=0.93)
        assert abs(state.bias - ref_b) < 1e-4
        for sig, val in ref_w.items():
            assert abs(state.weights.get(sig, 0.0) - val) < 1e-4


@pytest.mark.parametrize(
    "bad",
    [
        {"l2": 0.0},
        {"l2": -1.0},
        {"l2": math.nan},
        {"bias_l2": 0.0},
        {"bias_l2": -0.1},
        {"decay_gamma": 0.0},
        {"decay_gamma": 1.1},
        {"ccd_sweeps": 0},
    ],
)
def test_bad_hyperparameters_are_refused(bad: dict[str, object]) -> None:
    with pytest.raises(WeightsError):
        train_word([], **bad)  # type: ignore[arg-type]
