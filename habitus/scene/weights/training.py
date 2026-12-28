"""Batch Pure-L2 逻辑回归（纯标准库循环坐标下降 CCD）+ 全段 6 桶经验贝叶斯尾生存曲线（E1c + O3_Seg2Surv）。

每个词独立求解严格凸目标：
    min_{b, w} Σ_{s} (γ^{rank_max - rank(day(s))} / M_s) · Σ_{m ∈ s} log(1 + exp(-y_s' · z_{s,m}))
              + 0.5 · bias_l2 · b² + 0.5 · l2 · ||w||₂²
其中每段按活跃日指数衰减（默认 γ = 0.93）加权并按时刻数 1 / M_s 均分；特征按规范字典序循环坐标牛顿下降（步长夹在 [-2, 2]、
曲率下界 1e-4、Hessian 护栏 +1e-6、停机阈值同时满足 max|Δ| < 1e-4 且最大绝对 KKT 梯度残差 < 1e-4），唯一全局最优解与
全海森牛顿/L-BFGS 对齐至 1e-4 量级。

全段经验贝叶斯尾生存（O3_Seg2Surv）：
- 用该 lane 全部词的自然第 1 段 DONE（非 reminded）按词等权平均并加 Dirichlet 平滑 ε（默认 0.05）得用户共享时段先验 π_user；
- 每个词独立估计第 1 段（R_{w,1}）与第 2+ 段（R_{w,2}）尾生存曲线，均以先验强度 α（默认 5.0）向 π_user 收缩；
- 仅统计自然完成（``not segment.reminded``），且活跃日衰减时钟也排除被提醒段，确保曲线与 ``learn_reminded`` 严格无关。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, timedelta

from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.model import (
    Answer,
    LaneHistory,
    Segment,
    Signal,
    WeightsError,
    WeightTable,
    WordEntry,
    confidence_of,
)
from habitus.scene.weights.moments import (
    Occurrence,
    WordPrior,
    cut_word_day,
    day_order,
    merge_events,
    usual_count,
)
from habitus.scene.weights.progress import hour_bucket, tail_survival

_TRAINED = (Answer.DONE, Answer.NOT_DONE)
_DROPPED_KINDS = frozenset({"几号", "今天过了"})
_STEP_CLIP = 2.0
_CURVATURE_FLOOR = 1e-4
_HESSIAN_EPS = 1e-6
_MIN_DELTA = 1e-7
_STOP_TOL = 1e-4


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _active_day_weights(days: Sequence[date], decay_gamma: float) -> dict[date, float]:
    unique = sorted(set(days))
    last_rank = len(unique) - 1
    return {day: decay_gamma ** (last_rank - rank) for rank, day in enumerate(unique)}


def _filter_signals(present: Sequence[Signal]) -> tuple[Signal, ...]:
    return tuple(sig for sig in dict.fromkeys(present) if not sig or sig[0] not in _DROPPED_KINDS)


@dataclass
class WordState:
    """一个词由 Batch Pure-L2 CCD 求解得到的常数项与权重。"""

    bias: float = 0.0
    weights: dict[Signal, float] = field(default_factory=dict)

    def confidence(self, present: Sequence[Signal]) -> float:
        return confidence_of(self.bias, self.weights, present)


def _prepare_moments(
    used: Sequence[Segment], decay_gamma: float
) -> tuple[list[float], list[float], list[Signal], list[list[int]]]:
    """展开训练段的每个时刻，生成衰减权重、标签及规范字典序的特征倒排索引。"""

    day_wt = _active_day_weights([segment.day for segment in used], decay_gamma)
    m_w: list[float] = []
    m_y: list[float] = []
    m_sigs: list[tuple[Signal, ...]] = []
    all_signals: set[Signal] = set()
    for segment in used:
        weight = day_wt[segment.day] / len(segment.moments)
        target = 1.0 if segment.answer is Answer.DONE else 0.0
        for moment in segment.moments:
            filtered = _filter_signals(moment.present)
            m_w.append(weight)
            m_y.append(target)
            m_sigs.append(filtered)
            all_signals.update(filtered)

    # 规范特征字典序：保证 CCD 扫描次序完全确定，与段或特征出现顺序无关
    id_to_sig = sorted(all_signals)
    sig_to_id = {signal: index for index, signal in enumerate(id_to_sig)}
    sig_ms: list[list[int]] = [[] for _ in id_to_sig]
    for moment_index, signals in enumerate(m_sigs):
        for signal in signals:
            sig_ms[sig_to_id[signal]].append(moment_index)
    return m_w, m_y, id_to_sig, sig_ms


def _ccd_step(
    z: list[float],
    rows: Sequence[int],
    m_w: Sequence[float],
    m_y: Sequence[float],
    reg: float,
    value: float,
) -> tuple[float, float]:
    """单坐标牛顿步（就地更新 ``z``），返回 ``(新参数值, 步长绝对值)``。"""

    exp = math.exp
    grad = reg * value
    hess = reg + _HESSIAN_EPS
    for i in rows:
        zi = z[i]
        prob = 1.0 / (1.0 + exp(-zi)) if zi >= 0.0 else exp(zi) / (1.0 + exp(zi))
        wi = m_w[i]
        grad += wi * (prob - m_y[i])
        curv = prob * (1.0 - prob)
        hess += wi * (curv if curv > _CURVATURE_FLOOR else _CURVATURE_FLOOR)
    delta = max(-_STEP_CLIP, min(_STEP_CLIP, -grad / hess))
    if abs(delta) <= _MIN_DELTA:
        return value, 0.0
    for i in rows:
        z[i] += delta
    return value + delta, abs(delta)


def _max_kkt_residual(
    z: Sequence[float],
    m_w: Sequence[float],
    m_y: Sequence[float],
    bias_l2: float,
    bias: float,
    l2: float,
    weights: Sequence[float],
    sig_ms: Sequence[Sequence[int]],
) -> float:
    """计算目标函数在当前参数处的最大绝对坐标梯度（KKT 一阶残差）。"""

    exp = math.exp
    errs = [
        m_w[i] * ((1.0 / (1.0 + exp(-z[i])) if z[i] >= 0.0 else exp(z[i]) / (1.0 + exp(z[i]))) - m_y[i])
        for i in range(len(m_w))
    ]
    worst = abs(bias_l2 * bias + sum(errs))
    for fid, rows in enumerate(sig_ms):
        grad = abs(l2 * weights[fid] + sum(errs[i] for i in rows))
        if grad > worst:
            worst = grad
    return worst


def _validate_train_params(l2: float, bias_l2: float, decay_gamma: float, ccd_sweeps: int) -> None:
    if not math.isfinite(l2) or not l2 > 0.0:
        raise WeightsError("l2 must be a finite positive number")
    if not math.isfinite(bias_l2) or not bias_l2 > 0.0:
        raise WeightsError("bias_l2 must be a finite positive number")
    if not math.isfinite(decay_gamma) or not 0.0 < decay_gamma <= 1.0:
        raise WeightsError("decay_gamma must be in (0, 1]")
    if ccd_sweeps < 1:
        raise WeightsError("ccd_sweeps must be a positive integer")


def train_word(
    segments: Sequence[Segment],
    *,
    l2: float = 4.0,
    bias_l2: float = 0.25,
    decay_gamma: float = 0.93,
    ccd_sweeps: int = 30,
) -> WordState:
    """用活跃日指数衰减 + Batch Pure-L2 CCD 拟合一个词的常数项与特征权重（仅用 DONE / NOT_DONE 段）。"""

    _validate_train_params(l2, bias_l2, decay_gamma, ccd_sweeps)
    used = sorted(
        (segment for segment in segments if segment.answer in _TRAINED and segment.moments),
        key=lambda segment: (segment.day, segment.number, segment.started_at.astimezone(UTC)),
    )
    if not used:
        return WordState()

    m_w, m_y, id_to_sig, sig_ms = _prepare_moments(used, decay_gamma)
    all_rows = range(len(m_w))
    z = [0.0] * len(m_w)
    bias = 0.0
    weights = [0.0] * len(id_to_sig)

    for _ in range(ccd_sweeps):
        bias, max_delta = _ccd_step(z, all_rows, m_w, m_y, bias_l2, bias)
        for fid, rows in enumerate(sig_ms):
            weights[fid], step = _ccd_step(z, rows, m_w, m_y, l2, weights[fid])
            if step > max_delta:
                max_delta = step
        if max_delta < _STOP_TOL and _max_kkt_residual(z, m_w, m_y, bias_l2, bias, l2, weights, sig_ms) < _STOP_TOL:
            break

    fitted = {
        id_to_sig[fid]: _clean_zero(weights[fid]) for fid in range(len(id_to_sig)) if _clean_zero(weights[fid]) != 0.0
    }
    return WordState(bias=_clean_zero(bias), weights=fitted)


def _natural_bucket_counts(
    segments: Sequence[Segment],
    *,
    repeat: bool,
    n_buckets: int,
    decay_gamma: float,
) -> list[float] | None:
    # 仅保留非被提醒段进入活跃日衰减时钟：避免成功提醒长期运转把自然完成的时段分布指数衰减殆尽，并确保曲线与 learn_reminded 严格无关
    selected = [
        segment
        for segment in segments
        if (segment.number >= 2 if repeat else segment.number == 1)
        and segment.answer in _TRAINED
        and not segment.reminded
    ]
    if not selected:
        return None
    day_wt = _active_day_weights([segment.day for segment in selected], decay_gamma)
    counts = [0.0] * n_buckets
    total = 0.0
    for segment in selected:
        if segment.answer is Answer.DONE and segment.ended_at is not None:
            weight = day_wt[segment.day]
            counts[hour_bucket(segment.ended_at, segment.day, n_buckets)] += weight
            total += weight
    return counts if total > 0.0 else None


def _shrink_curve(
    counts: Sequence[float] | None, pi_user: Sequence[float], alpha: float, prior_curve: tuple[float, ...]
) -> tuple[float, ...]:
    if counts is None:
        return prior_curve
    den = sum(counts) + alpha
    if not math.isfinite(den) or den <= 0.0:
        return prior_curve
    return tail_survival([(counts[b] + alpha * pi_user[b]) / den for b in range(len(pi_user))])


def _build_survival_curves(
    words: Sequence[str],
    segments: Mapping[str, Sequence[Segment]],
    config: WeightsConfig,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[float, ...]]]:
    """构建每个词第 1 段（R_{w,1}）与第 2+ 段（R_{w,2}）的经验贝叶斯尾生存曲线（只统计自然完成）。"""

    n_buckets = config.survival_buckets
    decay_gamma = config.decay_gamma
    alpha = config.survival_prior_strength
    dir_eps = config.survival_dirichlet_eps

    counts_seg1: dict[str, list[float]] = {}
    counts_seg2: dict[str, list[float]] = {}
    raw_pmfs_seg1: list[list[float]] = []

    for word in sorted(words):
        own = segments.get(word, ())
        bc1 = _natural_bucket_counts(own, repeat=False, n_buckets=n_buckets, decay_gamma=decay_gamma)
        if bc1 is not None:
            counts_seg1[word] = bc1
            tot1 = sum(bc1)
            raw_pmfs_seg1.append([value / tot1 for value in bc1])
        bc2 = _natural_bucket_counts(own, repeat=True, n_buckets=n_buckets, decay_gamma=decay_gamma)
        if bc2 is not None:
            counts_seg2[word] = bc2

    if raw_pmfs_seg1:
        n_words = len(raw_pmfs_seg1)
        avg = [sum(pmf[b] for pmf in raw_pmfs_seg1) / n_words for b in range(n_buckets)]
    else:
        avg = [1.0 / n_buckets] * n_buckets
    denom_u = 1.0 + n_buckets * dir_eps
    pi_user = (
        [1.0 / n_buckets] * n_buckets
        if not math.isfinite(denom_u)
        else [(avg[b] + dir_eps) / denom_u for b in range(n_buckets)]
    )

    prior_curve = tail_survival(pi_user)
    surv1 = {word: _shrink_curve(counts_seg1.get(word), pi_user, alpha, prior_curve) for word in sorted(words)}
    surv2 = {word: _shrink_curve(counts_seg2.get(word), pi_user, alpha, prior_curve) for word in sorted(words)}
    return surv1, surv2


@dataclass
class _WordLog:
    """一个词到某一天为止的历史。"""

    done_days: list[date] = field(default_factory=list)
    counts: dict[date, int] = field(default_factory=dict)
    first_natural: date | None = None
    natural_count: int = 0

    def prior(self) -> WordPrior:
        last = self.done_days[-1] if self.done_days else None
        return WordPrior(tuple(self.done_days[-7:]), last, usual_count(list(self.counts.values())), self.first_natural)


def _record_day(logs: dict[str, _WordLog], day: date, ordered: Sequence[Occurrence]) -> None:
    """记下这一天：自己做过（自然的和被提醒的）、当天切了几次段（含下级做了）、自然发生。"""

    for item in ordered:
        if item.word is None:
            continue
        log = logs.setdefault(item.word, _WordLog())
        if not log.done_days or log.done_days[-1] != day:
            log.done_days.append(day)
        log.counts[day] = log.counts.get(day, 0) + 1
        if not item.reminded:
            log.natural_count += 1
            log.first_natural = log.first_natural or day
        for parent in item.parents:
            other = logs.setdefault(parent, _WordLog())
            other.counts[day] = other.counts.get(day, 0) + 1


def lane_segments(history: LaneHistory, config: WeightsConfig, *, through: date) -> Mapping[str, tuple[Segment, ...]]:
    """截止日（含）以前每个词全部的段，按时间先后。"""

    segments, _ = _walk(history, config, through=through)
    return {word: tuple(found) for word, found in segments.items()}


def _walk(
    history: LaneHistory, config: WeightsConfig, *, through: date
) -> tuple[dict[str, list[Segment]], dict[str, _WordLog]]:
    events = [event for event in history.events if event.day <= through]
    by_day: dict[date, list[Occurrence]] = {}
    for item in merge_events(events, window_seconds=config.merge_window_seconds):
        by_day.setdefault(item.day, []).append(item)
    logs: dict[str, _WordLog] = {}
    segments: dict[str, list[Segment]] = {}
    for day in sorted(by_day):
        ordered = day_order(by_day[day])
        words = set(logs) | {item.word for item in ordered if item.word is not None}
        words |= {parent for item in ordered for parent in item.parents}
        start_utc = ordered[0].started_at.astimezone(UTC)
        end_utc = max(item.last_seen.astimezone(UTC) for item in ordered)
        spans = [
            span
            for span in history.unseen
            if span.ended_at.astimezone(UTC) > start_utc and span.started_at.astimezone(UTC) < end_utc
        ]
        for word in sorted(words):
            prior = logs[word].prior() if word in logs else WordPrior.of(None)
            calendar = history.calendars[day]
            cut = cut_word_day(
                word,
                ordered,
                prior,
                calendar,
                spans,
                config,
                closed=True,
                survival_buckets=0,
                advance_progress=False,
            )
            if history.excluded_segments:
                cut = tuple(
                    replace(seg, answer=Answer.UNKNOWN) if (day, word, seg.number) in history.excluded_segments else seg
                    for seg in cut
                )
            segments.setdefault(word, []).extend(cut)
        _record_day(logs, day, ordered)
    return segments, logs


def train_table(history: LaneHistory, config: WeightsConfig, *, through: date) -> WeightTable:
    """用截止日（含）以前的历史训练出这条 lane 的权重表，给截止日之后的日子用。"""

    segments, logs = _walk(history, config, through=through)
    surv1, surv2 = _build_survival_curves(tuple(logs), segments, config)
    words: dict[str, WordEntry] = {}
    for word in sorted(logs):
        log = logs[word]
        own = segments.get(word, [])
        state = train_word(
            own,
            l2=config.l2,
            bias_l2=config.bias_l2,
            decay_gamma=config.decay_gamma,
            ccd_sweeps=config.ccd_sweeps,
        )
        last = log.done_days[-1] if log.done_days else None
        words[word] = WordEntry(
            word=word,
            bias=state.bias,
            weights=state.weights,
            presence=_presence(own),
            natural_count=log.natural_count,
            usual_per_day=usual_count(list(log.counts.values())),
            last_day=last,
            recent_days=tuple(day for day in log.done_days if day > through - timedelta(days=7)),
            first_natural=log.first_natural,
            survival=surv1[word],
            survival_repeat=surv2[word],
        )
    return WeightTable(
        lane=history.lane,
        through=through,
        l2=config.l2,
        bias_l2=config.bias_l2,
        decay_gamma=config.decay_gamma,
        ccd_sweeps=config.ccd_sweeps,
        survival_buckets=config.survival_buckets,
        survival_beta=config.survival_beta,
        words=words,
    )


def _presence(segments: Sequence[Segment]) -> dict[Signal, tuple[int, int]]:
    found: dict[Signal, tuple[int, int]] = {}
    for segment in segments:
        if segment.answer not in _TRAINED:
            continue
        done = int(segment.answer is Answer.DONE)
        for signal in _filter_signals(segment.signals):
            seen, hits = found.get(signal, (0, 0))
            found[signal] = (seen + 1, hits + done)
    return found


__all__ = ["WordState", "lane_segments", "train_table", "train_word"]
