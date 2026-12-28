"""严格因果切段（NoLeak_B）+ 6 桶推理拨钟 + Batch Pure-L2 CCD + 全段经验贝叶斯尾生存（O3_Seg2Surv）+
极简门禁（v2，G7_Fixed70_SoftOff + P7a「负」独立冷却）的独立洁净室参考实现。

本文件不导入 ``habitus.scene.weights`` 内的任何算法实现（``moments`` / ``training`` / ``reading`` / ``progress`` /
``gate`` / ``gate_facts`` / ``gate_day``），仅复用纯值类型，供 ``test_weights_reference.py``、
``test_weights_gate_reference.py`` 与 ``test_weights_gate_seam.py`` 在冻结原始输入上做独立逐项对照。
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta

from habitus.conditions import WEEKDAY_NAMES
from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.gate_model import (
    Bucket,
    GateRules,
    GateTable,
    Result,
    Verdict,
    WordGate,
    base_threshold_for,
)
from habitus.scene.weights.model import Answer, DayCalendar, Event, LaneHistory, Signal, Unseen

_HOUR = timedelta(hours=1)
_SURV_FLOOR = 1e-8


@dataclass(frozen=True)
class OracleOcc:
    word: str | None
    day: date
    started_at: datetime
    last_seen: datetime
    reminded: bool
    parents: tuple[str, ...]
    members: tuple[OracleOcc, ...] = ()


@dataclass(frozen=True)
class OracleMoment:
    at: datetime
    new: tuple[Signal, ...]
    present: tuple[Signal, ...]
    source_started_at: datetime

    @property
    def without_new(self) -> tuple[Signal, ...]:
        return tuple(sig for sig in self.present if sig not in self.new)


@dataclass(frozen=True)
class OracleSegment:
    word: str
    day: date
    number: int
    started_at: datetime
    ended_at: datetime | None
    answer: Answer | None
    moments: tuple[OracleMoment, ...]
    reminded: bool = False


@dataclass(frozen=True)
class OracleWordEntry:
    word: str
    bias: float
    weights: dict[Signal, float]
    presence: dict[Signal, tuple[int, int]]
    natural_count: int
    usual_per_day: float
    last_day: date | None
    recent_days: tuple[date, ...]
    first_natural: date | None
    survival: tuple[float, ...]
    survival_repeat: tuple[float, ...]

    def confidence(
        self,
        present: Sequence[Signal],
        *,
        at: datetime | None = None,
        day: date | None = None,
        segment_number: int = 1,
        survival_beta: float = 0.6,
    ) -> float:
        total = self.bias + sum(self.weights.get(sig, 0.0) for sig in dict.fromkeys(present))
        if at is not None and day is not None and survival_beta > 0.0:
            curve = self.survival if segment_number <= 1 else self.survival_repeat
            if curve:
                b = _hour_bucket(at, day, len(curve))
                total += survival_beta * math.log(max(curve[b], _SURV_FLOOR))
        if total >= 0.0:
            return 1.0 / (1.0 + math.exp(-total))
        exp = math.exp(total)
        return exp / (1.0 + exp)


@dataclass(frozen=True)
class OracleTable:
    words: dict[str, OracleWordEntry]
    survival_buckets: int
    survival_beta: float


@dataclass(frozen=True)
class OracleGateFact:
    word: str
    day: date
    number: int
    opened_at: datetime
    ended_at: datetime
    answer: Answer
    natural_count: int
    moments: tuple[tuple[datetime, float], ...]


@dataclass(frozen=True)
class OracleGateAccount:
    word: str
    number: int
    said: bool
    bucket: Bucket
    counted: bool
    result: Result | None
    before: bool | None
    reached_at: datetime | None
    confidence: float | None


@dataclass
class _OracleWordLog:
    done_days: list[date] = field(default_factory=list)
    counts: dict[date, int] = field(default_factory=dict)
    first_natural: date | None = None
    natural_count: int = 0


def _utc(moment: datetime) -> datetime:
    return moment.astimezone(UTC)


def _hour_of(moment: datetime, day: date) -> float:
    return (moment - datetime.combine(day, time(), tzinfo=moment.tzinfo)) / _HOUR


def _hour_bucket(moment: datetime, day: date, n_buckets: int) -> int:
    hours = _hour_of(moment, day)
    if hours <= 0.0:
        return 0
    idx = int(hours / (24.0 / n_buckets))
    return n_buckets - 1 if idx >= n_buckets else idx


def _tail_survival(pmf: Sequence[float]) -> tuple[float, ...]:
    out = [0.0] * len(pmf)
    acc = 0.0
    for idx in range(len(pmf) - 1, -1, -1):
        acc += pmf[idx]
        out[idx] = min(1.0, max(acc, _SURV_FLOOR))
    return tuple(out)


def oracle_merge(events: Sequence[Event], window_seconds: int) -> list[OracleOcc]:
    groups: dict[str | None, list[Event]] = {}
    for ev in events:
        groups.setdefault(ev.word, []).append(ev)
    out: list[OracleOcc] = []
    for word, items in groups.items():
        items.sort(key=lambda e: (e.started_at, e.last_seen))
        if word is None:
            out.extend(OracleOcc(None, e.day, e.started_at, e.last_seen, False, ()) for e in items)
            continue
        cur: list[Event] = [items[0]]
        for nxt in items[1:]:
            if (_utc(nxt.started_at) - _utc(cur[-1].started_at)).total_seconds() <= window_seconds:
                cur.append(nxt)
            else:
                out.append(_pack_group(word, cur))
                cur = [nxt]
        out.append(_pack_group(word, cur))
    return out


def _pack_group(word: str, members: Sequence[Event]) -> OracleOcc:
    parents: list[str] = []
    for m in members:
        for p in m.parents:
            if p not in parents:
                parents.append(p)
    first = members[0]
    p_tup = tuple(parents)
    raw = tuple(OracleOcc(word, first.day, m.started_at, m.last_seen, m.reminded, p_tup) for m in members)
    return OracleOcc(word, first.day, first.started_at, max(m.last_seen for m in members), first.reminded, p_tup, raw)


def _usual(counts: Sequence[int]) -> float:
    pos = [c for c in counts if c > 0]
    return float(statistics.median(pos)) if pos else 1.0


def _opening(
    done_days: Sequence[date], last_day: date | None, calendar: DayCalendar, config: WeightsConfig
) -> list[Signal]:
    today = calendar.day
    done = set(done_days)
    sigs: list[Signal] = []
    if today - timedelta(days=1) in done:
        sigs.append(("自己昨天做过",))
    if any(today - timedelta(days=d) in done for d in range(2, 8)):
        sigs.append(("自己前2–7天做过",))
    since = None if last_day is None else (today - last_day).days
    sigs.append(("自己离上次", config.band_of(since)))
    sigs.append(("周几", WEEKDAY_NAMES[today.weekday()]))
    if calendar.day_type is not None:
        sigs.append(("日型", calendar.day_type))
    return sigs


def _unfinished_answer(start: datetime, end: datetime, unseen: Sequence[Unseen]) -> Answer:
    pieces = sorted(
        (max(start, u.started_at), min(end, u.ended_at))
        for u in unseen
        if min(end, u.ended_at) > max(start, u.started_at)
    )
    if not pieces:
        return Answer.NOT_DONE
    covered = timedelta()
    low, high = pieces[0]
    for begin, finish in pieces[1:]:
        if begin > high:
            covered += high - low
            low, high = begin, finish
        else:
            high = max(high, finish)
    covered += high - low
    return Answer.NOT_DONE if end - start > covered else Answer.UNKNOWN


def oracle_cut_word_day(
    word: str,
    ordered: Sequence[OracleOcc],
    done_days: Sequence[date],
    last_day: date | None,
    usual: float,
    first_natural: date | None,
    calendar: DayCalendar,
    unseen: Sequence[Unseen],
    config: WeightsConfig,
    *,
    closed: bool,
    survival_buckets: int,
    advance_progress: bool,
) -> tuple[OracleSegment, ...]:
    if not ordered:
        return ()
    first_day = first_natural is None
    if first_day and not any(o.word == word and not o.reminded for o in ordered):
        return ()
    own = [o for o in ordered if o.word is None or o.word == word or word in o.parents]
    others = [m for o in ordered if o.word != word and word not in o.parents for m in o.members]
    chain = sorted(own + others, key=lambda o: (o.started_at, o.last_seen, o.word or ""))
    if not chain:
        return ()
    targets = sorted(
        (o for o in chain if o.word is not None and (o.word == word or word in o.parents)),
        key=lambda o: (_utc(o.started_at), _utc(o.last_seen), o.word or ""),
    )
    non_targets = [o for o in chain if o.word is None or (o.word != word and word not in o.parents)]
    day_start = min(chain, key=lambda o: _utc(o.started_at)).started_at
    day_end = max(chain, key=lambda o: _utc(o.last_seen)).last_seen

    spans: list[tuple[datetime, datetime, datetime | None, bool, OracleOcc | None]] = []
    cur_start, cur_source = day_start, day_start
    for idx, target in enumerate(targets):
        spans.append((cur_start, cur_source, target.started_at, False, target))
        if idx + 1 < len(targets):
            nxt = targets[idx + 1].started_at
            raw_next = target.last_seen if _utc(target.last_seen) <= _utc(nxt) else nxt
        else:
            raw_next = target.last_seen
        cur_start = raw_next if _utc(raw_next) >= _utc(cur_start) else cur_start
        cur_source = target.started_at
    spans.append((cur_start, cur_source, day_end if closed else None, True, None))

    buckets = survival_buckets if advance_progress and survival_buckets > 0 else 0
    adv = buckets > 0
    opening = _opening(done_days, last_day, calendar, config)
    done_segs: list[OracleSegment] = []
    done_before = 0
    for s_idx, (s_start, s_src, s_end, is_final, closer) in enumerate(spans):
        moments: list[OracleMoment] = []
        latest_b = -1

        def _append_moment(
            target_moments: list[OracleMoment], cur_b: int, at: datetime, sigs: list[Signal], src: datetime
        ) -> int:
            prev = target_moments[-1].present if target_moments else ()
            if buckets > 0:
                b = _hour_bucket(at, calendar.day, buckets)
                if b > cur_b:
                    cur_b = b
            new = tuple(s for s in dict.fromkeys(sigs) if s not in prev)
            target_moments.append(OracleMoment(at, new, prev + new, src))
            return cur_b

        init_sigs = opening if s_idx == 0 else [("自己今天做过", "还没到平时" if done_before < usual else "已经到了平时")]
        latest_b = _append_moment(moments, latest_b, s_start, list(init_sigs), s_src)

        s_start_u = _utc(s_start)
        s_end_u = None if s_end is None else _utc(s_end)
        seg_evs: list[tuple[datetime, int, datetime, str, OracleOcc]] = []
        for item in non_targets:
            fin_u = _utc(item.last_seen)
            if fin_u < s_start_u:
                continue
            if not is_final:
                assert s_end_u is not None
                if fin_u >= s_end_u:
                    continue
            elif s_end_u is not None and fin_u > s_end_u:
                continue
            st_u = _utc(item.started_at)
            if item.word is not None and st_u >= s_start_u:
                seg_evs.append((fin_u, 0, st_u, item.word, item))
            elif adv:
                seg_evs.append((fin_u, 1, st_u, "", item))
        seg_evs.sort(key=lambda r: (r[0], r[1], r[2], r[3]))

        pos = 0
        while pos < len(seg_evs):
            fin = seg_evs[pos][0]
            end_pos = pos
            while end_pos < len(seg_evs) and seg_evs[end_pos][0] == fin:
                end_pos += 1
            emitted = False
            for k in range(pos, end_pos):
                _, prio, _, w, item = seg_evs[k]
                if prio == 0 and ("今天做过", w) not in moments[-1].present:
                    latest_b = _append_moment(moments, latest_b, item.last_seen, [("今天做过", w)], item.started_at)
                    emitted = True
            if adv and not emitted:
                first_item = seg_evs[pos][4]
                b = _hour_bucket(first_item.last_seen, calendar.day, buckets)
                if b > latest_b:
                    latest_b = _append_moment(moments, latest_b, first_item.last_seen, [], first_item.started_at)
            pos = end_pos

        if not is_final:
            assert closer is not None
            rem = closer.word == word and closer.reminded
            learned = closer.word == word and (not closer.reminded or config.learn_reminded)
            ans: Answer | None = Answer.DONE if learned else Answer.UNKNOWN
            done_segs.append(
                OracleSegment(word, calendar.day, len(done_segs) + 1, s_start, closer.started_at, ans, tuple(moments), rem)
            )
            done_before += 1
        elif closed:
            done_segs.append(
                OracleSegment(
                    word,
                    calendar.day,
                    len(done_segs) + 1,
                    s_start,
                    day_end,
                    _unfinished_answer(s_start, day_end, unseen),
                    tuple(moments),
                    False,
                )
            )
        else:
            done_segs.append(OracleSegment(word, calendar.day, len(done_segs) + 1, s_start, None, None, tuple(moments), False))

    if first_day:
        idx = next(i for i, seg in enumerate(done_segs) if seg.answer is Answer.DONE and not seg.reminded)
        return tuple(done_segs[idx + 1 :])
    return tuple(done_segs)


def _active_dwt(days: Sequence[date], gamma: float) -> dict[date, float]:
    uniq = sorted(set(days))
    mx = len(uniq) - 1
    return {d: gamma ** (mx - rk) for rk, d in enumerate(uniq)}


def _oracle_fit_ccd(own: Sequence[OracleSegment], config: WeightsConfig) -> tuple[float, dict[Signal, float]]:
    used = [s for s in own if s.answer in (Answer.DONE, Answer.NOT_DONE) and s.moments]
    if not used:
        return 0.0, {}
    dwt = _active_dwt([s.day for s in used], config.decay_gamma)
    m_w, m_y, m_sigs = [], [], []
    all_sigs: set[Signal] = set()
    for seg in used:
        wt = dwt[seg.day] / len(seg.moments)
        yv = 1.0 if seg.answer is Answer.DONE else 0.0
        for mom in seg.moments:
            sigs = tuple(dict.fromkeys(mom.present))
            m_w.append(wt)
            m_y.append(yv)
            m_sigs.append(sigs)
            all_sigs.update(sigs)
    id_to_sig = sorted(all_sigs)
    sig_to_id = {s: i for i, s in enumerate(id_to_sig)}
    sig_ms: list[list[int]] = [[] for _ in id_to_sig]
    for idx, sigs in enumerate(m_sigs):
        for s in sigs:
            sig_ms[sig_to_id[s]].append(idx)
    z = [0.0] * len(m_w)
    b = 0.0
    w = [0.0] * len(id_to_sig)
    for _ in range(config.ccd_sweeps):
        max_d = 0.0
        g = config.bias_l2 * b
        h = config.bias_l2 + 1e-6
        for i in range(len(m_w)):
            zi = z[i]
            p = 1.0 / (1.0 + math.exp(-zi)) if zi >= 0.0 else math.exp(zi) / (1.0 + math.exp(zi))
            g += m_w[i] * (p - m_y[i])
            h += m_w[i] * max(p * (1.0 - p), 1e-4)
        db = max(-2.0, min(2.0, -g / h))
        if abs(db) > 1e-7:
            b += db
            for i in range(len(m_w)):
                z[i] += db
            max_d = max(max_d, abs(db))
        for fid, rows in enumerate(sig_ms):
            wv = w[fid]
            g = config.l2 * wv
            h = config.l2 + 1e-6
            for i in rows:
                zi = z[i]
                p = 1.0 / (1.0 + math.exp(-zi)) if zi >= 0.0 else math.exp(zi) / (1.0 + math.exp(zi))
                g += m_w[i] * (p - m_y[i])
                h += m_w[i] * max(p * (1.0 - p), 1e-4)
            dw = max(-2.0, min(2.0, -g / h))
            if abs(dw) > 1e-7:
                w[fid] = wv + dw
                for i in rows:
                    z[i] += dw
                max_d = max(max_d, abs(dw))
        if max_d < 1e-4:
            errs = [
                m_w[i] * ((1.0 / (1.0 + math.exp(-z[i])) if z[i] >= 0.0 else math.exp(z[i]) / (1.0 + math.exp(z[i]))) - m_y[i])
                for i in range(len(m_w))
            ]
            max_kkt = max(
                [
                    abs(config.bias_l2 * b + sum(errs)),
                    *(abs(config.l2 * w[fid] + sum(errs[i] for i in rows)) for fid, rows in enumerate(sig_ms)),
                ]
            )
            if max_kkt < 1e-4:
                break
    b = 0.0 if b == 0.0 else b
    fitted = {id_to_sig[i]: (0.0 if v == 0.0 else v) for i, v in enumerate(w) if v != 0.0}
    return b, fitted


def oracle_train_table(history: LaneHistory, config: WeightsConfig, *, through: date) -> OracleTable:
    events = [e for e in history.events if e.day <= through]
    by_day: dict[date, list[OracleOcc]] = {}
    for occ in oracle_merge(events, config.merge_window_seconds):
        by_day.setdefault(occ.day, []).append(occ)
    logs: dict[str, _OracleWordLog] = {}
    segs: dict[str, list[OracleSegment]] = {}
    for day in sorted(by_day):
        ordered = sorted(by_day[day], key=lambda o: (o.started_at, o.last_seen, o.word or ""))
        words = set(logs) | {o.word for o in ordered if o.word is not None} | {p for o in ordered for p in o.parents}
        start, end = ordered[0].started_at, max(o.last_seen for o in ordered)
        spans = [u for u in history.unseen if u.ended_at > start and u.started_at < end]
        for word in sorted(words):
            log = logs.get(word)
            cut = oracle_cut_word_day(
                word,
                ordered,
                () if log is None else tuple(log.done_days[-7:]),
                None if log is None or not log.done_days else log.done_days[-1],
                1.0 if log is None else _usual(list(log.counts.values())),
                None if log is None else log.first_natural,
                history.calendars[day],
                spans,
                config,
                closed=True,
                survival_buckets=0,
                advance_progress=False,
            )
            segs.setdefault(word, []).extend(cut)
        for item in ordered:
            if item.word is None:
                continue
            log = logs.setdefault(item.word, _OracleWordLog())
            if not log.done_days or log.done_days[-1] != day:
                log.done_days.append(day)
            log.counts[day] = log.counts.get(day, 0) + 1
            if not item.reminded:
                log.natural_count += 1
                log.first_natural = log.first_natural or day
            for parent in item.parents:
                other = logs.setdefault(parent, _OracleWordLog())
                other.counts[day] = other.counts.get(day, 0) + 1

    # 全段经验贝叶斯尾生存曲线
    n_b = config.survival_buckets
    cnt1: dict[str, list[float]] = {}
    cnt2: dict[str, list[float]] = {}
    pmfs1: list[list[float]] = []
    for word in sorted(logs):
        own = segs.get(word, ())
        s1 = [s for s in own if s.number == 1 and s.answer in (Answer.DONE, Answer.NOT_DONE) and not s.reminded]
        if s1:
            d1 = _active_dwt([s.day for s in s1], config.decay_gamma)
            bc = [0.0] * n_b
            tot = 0.0
            for s in s1:
                if s.answer is Answer.DONE and s.ended_at is not None:
                    bc[_hour_bucket(s.ended_at, s.day, n_b)] += d1[s.day]
                    tot += d1[s.day]
            if tot > 0.0:
                cnt1[word] = bc
                pmfs1.append([c / tot for c in bc])
        s2 = [s for s in own if s.number >= 2 and s.answer in (Answer.DONE, Answer.NOT_DONE) and not s.reminded]
        if s2:
            d2 = _active_dwt([s.day for s in s2], config.decay_gamma)
            bc2 = [0.0] * n_b
            tot2 = 0.0
            for s in s2:
                if s.answer is Answer.DONE and s.ended_at is not None:
                    bc2[_hour_bucket(s.ended_at, s.day, n_b)] += d2[s.day]
                    tot2 += d2[s.day]
            if tot2 > 0.0:
                cnt2[word] = bc2
    avg = [sum(p[b] for p in pmfs1) / len(pmfs1) for b in range(n_b)] if pmfs1 else [1.0 / n_b] * n_b
    den_u = 1.0 + n_b * config.survival_dirichlet_eps
    pi_u = [(avg[b] + config.survival_dirichlet_eps) / den_u for b in range(n_b)]
    prior_r = _tail_survival(pi_u)

    entries: dict[str, OracleWordEntry] = {}
    for word in sorted(logs):
        log = logs[word]
        own = [s for s in segs.get(word, ()) if s.answer in (Answer.DONE, Answer.NOT_DONE)]
        bias, w_map = _oracle_fit_ccd(own, config)
        presence: dict[Signal, tuple[int, int]] = {}
        for seg in own:
            done_i = int(seg.answer is Answer.DONE)
            for sig in dict.fromkeys(seg.moments[-1].present):
                seen, hits = presence.get(sig, (0, 0))
                presence[sig] = (seen + 1, hits + done_i)
        b1 = cnt1.get(word)
        r1 = prior_r if b1 is None else _tail_survival([(b1[b] + config.survival_prior_strength * pi_u[b]) / (sum(b1) + config.survival_prior_strength) for b in range(n_b)])
        b2 = cnt2.get(word)
        r2 = prior_r if b2 is None else _tail_survival([(b2[b] + config.survival_prior_strength * pi_u[b]) / (sum(b2) + config.survival_prior_strength) for b in range(n_b)])
        last = log.done_days[-1] if log.done_days else None
        entries[word] = OracleWordEntry(
            word=word,
            bias=bias,
            weights=w_map,
            presence=presence,
            natural_count=log.natural_count,
            usual_per_day=_usual(list(log.counts.values())),
            last_day=last,
            recent_days=tuple(d for d in log.done_days if d > through - timedelta(days=7)),
            first_natural=log.first_natural,
            survival=r1,
            survival_repeat=r2,
        )
    return OracleTable(entries, config.survival_buckets, config.survival_beta)


def oracle_cut_day(
    table: OracleTable,
    events: Sequence[Event],
    calendar: DayCalendar,
    unseen: Sequence[Unseen],
    config: WeightsConfig,
) -> dict[str, tuple[OracleSegment, ...]]:
    merged = oracle_merge(events, config.merge_window_seconds)
    ordered = sorted((o for o in merged if o.day == calendar.day), key=lambda o: (o.started_at, o.last_seen, o.word or ""))
    words = set(table.words) | {o.word for o in ordered if o.word is not None} | {p for o in ordered for p in o.parents}
    out: dict[str, tuple[OracleSegment, ...]] = {}
    for word in sorted(words):
        entry = table.words.get(word)
        days = () if entry is None else (entry.recent_days if entry.last_day is None else (*entry.recent_days, entry.last_day))
        segs = oracle_cut_word_day(
            word,
            ordered,
            days,
            None if entry is None else entry.last_day,
            1.0 if entry is None else entry.usual_per_day,
            None if entry is None else entry.first_natural,
            calendar,
            unseen,
            config,
            closed=True,
            survival_buckets=table.survival_buckets,
            advance_progress=True,
        )
        if segs:
            out[word] = segs
    return out


def oracle_gate_facts(
    table: OracleTable, cut: Mapping[str, Sequence[OracleSegment]]
) -> tuple[tuple[OracleGateFact, ...], int]:
    facts: list[OracleGateFact] = []
    unlisted = 0
    for word, segs in sorted(cut.items()):
        entry = table.words.get(word)
        if entry is None:
            unlisted += len(segs)
            continue
        for seg in sorted(segs, key=lambda s: s.number):
            assert seg.ended_at is not None and seg.answer is not None
            ans = Answer.DONE if seg.reminded else seg.answer
            moms = tuple(
                (
                    m.at,
                    entry.confidence(
                        m.present,
                        at=m.at,
                        day=seg.day,
                        segment_number=seg.number,
                        survival_beta=table.survival_beta,
                    ),
                )
                for m in seg.moments
            )
            facts.append(OracleGateFact(word, seg.day, seg.number, seg.started_at, seg.ended_at, ans, entry.natural_count, moms))
    return tuple(facts), unlisted


def oracle_replay_night(
    rules: GateRules,
    last_night: GateTable,
    facts: Sequence[OracleGateFact],
    *,
    switch: bool,
    day: date | None = None,
) -> tuple[dict[tuple[str, int], OracleGateAccount], dict[str, list[tuple[datetime, datetime]]], GateTable]:
    """独立重放极简门禁（v2）一天：白天判 + 晚上记账与逐词软偏移更新。"""

    ordered = sorted(facts, key=lambda f: (f.word, f.number))
    settle_day = day if day is not None else (ordered[0].day if ordered else None)
    taken_day: dict[str, int] = {}
    said_map: dict[str, list[tuple[datetime, datetime]]] = {}
    said_flags: dict[tuple[str, int], bool] = {}
    for fact in ordered:
        if _utc(fact.opened_at) >= _utc(fact.ended_at) or not switch:
            said_flags[fact.word, fact.number] = False
            continue
        thr = min(rules.ceiling, round(last_night.line + last_night.gate_of(fact.word).offset, 10))
        reached = next((m for m in fact.moments if m[1] >= thr), None)
        verdict = Verdict.SAY
        if fact.natural_count < rules.min_occurrences:
            verdict = Verdict.TOO_FEW
        elif reached is None:
            verdict = Verdict.BELOW_LINE
        elif rules.daily_limit is not None and taken_day.get(fact.word, 0) >= rules.daily_limit:
            verdict = Verdict.DAILY_LIMIT
        elif last_night.gate_of(fact.word).is_muted(fact.day):
            verdict = Verdict.SILENT
        is_said = verdict is Verdict.SAY
        said_flags[fact.word, fact.number] = is_said
        if is_said:
            assert reached is not None
            taken_day[fact.word] = taken_day.get(fact.word, 0) + 1
            said_map.setdefault(fact.word, []).append((reached[0], reached[0]))

    words = {
        w: WordGate(min(st.offset, rules.offset_cap), st.muted_until) for w, st in last_night.words.items()
    }
    recoverable = {w: st.offset for w, st in words.items() if st.offset > 0.0}
    penalized: set[str] = {
        fact.word
        for fact in ordered
        if said_flags[fact.word, fact.number]
        and _utc(fact.opened_at) < _utc(fact.ended_at)
        and fact.answer is Answer.NOT_DONE
        and fact.natural_count >= rules.min_occurrences
    }
    taken_night: dict[str, int] = {}
    accounts: dict[tuple[str, int], OracleGateAccount] = {}
    for fact in ordered:
        thr = min(rules.ceiling, round(last_night.line + last_night.gate_of(fact.word).offset, 10))
        reached = next((m for m in fact.moments if m[1] >= thr), None)
        before = None if reached is None else (fact.answer is Answer.DONE and _utc(reached[0]) < _utc(fact.ended_at))
        is_said = said_flags[fact.word, fact.number]
        if _utc(fact.opened_at) >= _utc(fact.ended_at):
            bucket, counted, result = Bucket.NEVER_OPEN, False, None
        elif is_said:
            bucket = Bucket.SAID
            taken_night[fact.word] = taken_night.get(fact.word, 0) + 1
            cur = words.get(fact.word, WordGate())
            eligible = fact.natural_count >= rules.min_occurrences
            if fact.answer is Answer.UNKNOWN:
                result, counted = Result.UNCOUNTED, False
            elif fact.answer is Answer.DONE:
                result, counted = Result.RIGHT, True
                base_hit = next((m for m in fact.moments if m[1] >= last_night.line), None)
                pre_hit = base_hit is not None and _utc(base_hit[0]) < _utc(fact.ended_at)
                if eligible and pre_hit and not cur.is_muted(fact.day):
                    new_off = round(max(0.0, cur.offset - rules.offset_step), 10)
                    words[fact.word] = WordGate(new_off, cur.muted_until)
                    if new_off < cur.offset:
                        recoverable[fact.word] = round(max(0.0, recoverable.get(fact.word, 0.0) - rules.offset_step), 10)
            else:
                result, counted = Result.WRONG, True
                if eligible:
                    words[fact.word] = WordGate(
                        min(rules.offset_cap, round(min(rules.offset_cap, cur.offset + rules.offset_step), 10)),
                        cur.muted_until,
                    )
                    penalized.add(fact.word)
        else:
            cur = words.get(fact.word, WordGate())
            if (
                fact.word not in penalized
                and recoverable.get(fact.word, 0.0) > 0.0
                and fact.natural_count >= rules.min_occurrences
                and fact.answer is Answer.DONE
                and not cur.is_muted(fact.day)
                and cur.offset > 0.0
            ):
                base_hit = next((m for m in fact.moments if m[1] >= last_night.line), None)
                if base_hit is not None and _utc(base_hit[0]) < _utc(fact.ended_at):
                    words[fact.word] = WordGate(round(max(0.0, cur.offset - rules.offset_step), 10), cur.muted_until)
                    recoverable[fact.word] = round(max(0.0, recoverable[fact.word] - rules.offset_step), 10)
            counted = False
            if fact.natural_count < rules.min_occurrences:
                bucket, result = Bucket.TOO_FEW, None
            elif reached is None:
                bucket, result = Bucket.BELOW_LINE, None
            elif rules.daily_limit is not None and taken_night.get(fact.word, 0) >= rules.daily_limit:
                bucket, result = Bucket.DAILY_LIMIT, None
            elif last_night.gate_of(fact.word).is_muted(fact.day):
                bucket, result = Bucket.SILENT, Result.UNCOUNTED
            else:
                bucket, result = Bucket.NOT_TAKEN, Result.UNCOUNTED
        accounts[fact.word, fact.number] = OracleGateAccount(
            fact.word,
            fact.number,
            is_said,
            bucket,
            counted,
            result,
            before,
            None if reached is None else reached[0],
            None if reached is None else reached[1],
        )

    cleaned: dict[str, WordGate] = {}
    for word, state in sorted(words.items()):
        muted = None if (settle_day is not None and state.muted_until is not None and state.muted_until <= settle_day) else state.muted_until
        if state.offset > 0.0 or muted is not None:
            cleaned[word] = WordGate(state.offset, muted)
    return accounts, said_map, GateTable(target=rules.target, line=base_threshold_for(rules.target), words=cleaned)
