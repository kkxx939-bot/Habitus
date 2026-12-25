"""严格因果切段（NoLeak_B）+ 推理拨钟（P3_ord_serveOnly）+ AdaGrad + 门禁夜间结算的独立洁净室参考实现。

本文件不导入 ``habitus.scene.weights`` 内的任何算法实现（``moments`` / ``training`` / ``reading`` / ``gate`` /
``gate_facts`` / ``gate_day``），仅复用纯值类型，供 ``test_weights_reference.py`` 与 ``test_weights_gate_seam.py``
在冻结原始输入 ``tests/fixtures/scene_weights/{,mixed_,off_,off_mixed_}input.json.gz`` 上做独立逐项对照。
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta

from habitus.conditions import WEEKDAY_NAMES
from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.gate_model import Bucket, GateRules, GateTable, Mode, Result, Verdict, WordGate
from habitus.scene.weights.model import Answer, DayCalendar, Event, LaneHistory, Signal, Unseen

_PROGRESS_NAMES = {0.5: "一半", 0.75: "四分之三", 0.9: "九成"}
_HOUR = timedelta(hours=1)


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

    def confidence(self, present: Sequence[Signal]) -> float:
        total = self.bias + sum(self.weights.get(sig, 0.0) for sig in present)
        if total >= 0.0:
            return 1.0 / (1.0 + math.exp(-total))
        exp = math.exp(total)
        return exp / (1.0 + exp)


@dataclass(frozen=True)
class OracleTable:
    words: dict[str, OracleWordEntry]
    bounds: tuple[tuple[Signal, float], ...] | None


@dataclass(frozen=True)
class OracleGateFact:
    word: str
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


def _quantile(values: Sequence[float], frac: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * frac
    if pos >= len(ordered) - 1:
        return ordered[-1]
    idx = math.floor(pos)
    share = pos - idx
    low, high = ordered[idx], ordered[idx + 1]
    gap = high - low
    return low + gap * share if share < 0.5 else high - gap * (1.0 - share)


def oracle_bounds(
    events: Sequence[Event], through: date, config: WeightsConfig
) -> tuple[tuple[Signal, float], ...] | None:
    if not config.day_progress:
        return None
    kept = [e for e in events if e.day <= through]
    if len({e.day for e in kept}) < config.day_progress_min_days:
        return None
    hours = [_hour_of(e.last_seen, e.day) for e in kept]
    return tuple(
        (("今天过了", _PROGRESS_NAMES.get(q, f"{q:g}")), _quantile(hours, q))
        for q in config.day_progress_quantiles
    )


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
    sigs.append(("几号", str(today.day)))
    return sigs


def _unfinished_answer(start: datetime, end: datetime, unseen: Sequence[Unseen]) -> Answer:
    pieces = sorted((max(start, u.started_at), min(end, u.ended_at)) for u in unseen if min(end, u.ended_at) > max(start, u.started_at))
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
    bounds: Sequence[tuple[Signal, float]] | None,
    *,
    closed: bool,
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

    active_bounds = tuple(bounds or ())
    adv = advance_progress and bool(active_bounds)
    opening = _opening(done_days, last_day, calendar, config)
    done_segs: list[OracleSegment] = []
    done_before = 0
    for s_idx, (s_start, s_src, s_end, is_final, closer) in enumerate(spans):
        moments: list[OracleMoment] = []
        latest_h = -math.inf

        def _append_moment(
            target_moments: list[OracleMoment], cur_h: float, at: datetime, sigs: list[Signal], src: datetime
        ) -> float:
            prev = target_moments[-1].present if target_moments else ()
            if active_bounds:
                cur_h = max(cur_h, _hour_of(at, calendar.day))
                sigs = sigs + [sig for sig, lim in active_bounds if cur_h >= lim]
            new = tuple(s for s in dict.fromkeys(sigs) if s not in prev)
            target_moments.append(OracleMoment(at, new, prev + new, src))
            return cur_h

        init_sigs = opening if s_idx == 0 else [("自己今天做过", "还没到平时" if done_before < usual else "已经到了平时")]
        latest_h = _append_moment(moments, latest_h, s_start, list(init_sigs), s_src)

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
                    latest_h = _append_moment(moments, latest_h, item.last_seen, [("今天做过", w)], item.started_at)
                    emitted = True
            if adv and not emitted:
                first_item = seg_evs[pos][4]
                h = _hour_of(first_item.last_seen, calendar.day)
                if h > latest_h:
                    if any(h >= lim and sig not in moments[-1].present for sig, lim in active_bounds):
                        latest_h = _append_moment(moments, latest_h, first_item.last_seen, [], first_item.started_at)
                    else:
                        latest_h = h
            pos = end_pos

        if not is_final:
            assert closer is not None
            rem = closer.word == word and closer.reminded
            learned = closer.word == word and (not closer.reminded or config.learn_reminded)
            ans: Answer | None = Answer.DONE if learned else Answer.UNKNOWN
            done_segs.append(OracleSegment(word, calendar.day, len(done_segs) + 1, s_start, closer.started_at, ans, tuple(moments), rem))
            done_before += 1
        elif closed:
            done_segs.append(OracleSegment(word, calendar.day, len(done_segs) + 1, s_start, day_end, _unfinished_answer(s_start, day_end, unseen), tuple(moments), False))
        else:
            done_segs.append(OracleSegment(word, calendar.day, len(done_segs) + 1, s_start, None, None, tuple(moments), False))

    if first_day:
        idx = next(i for i, seg in enumerate(done_segs) if seg.answer is Answer.DONE and not seg.reminded)
        return tuple(done_segs[idx + 1 :])
    return tuple(done_segs)


def oracle_train_table(history: LaneHistory, config: WeightsConfig, *, through: date) -> OracleTable:
    events = [e for e in history.events if e.day <= through]
    bounds = oracle_bounds(events, through, config)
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
                bounds,
                closed=True,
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

    entries: dict[str, OracleWordEntry] = {}
    for word, log in logs.items():
        own = [s for s in segs.get(word, ()) if s.answer in (Answer.DONE, Answer.NOT_DONE)]
        bias, bias_sum = 0.0, 0.0
        w_map: dict[Signal, float] = {}
        s_map: dict[Signal, float] = {}
        for _ in range(config.passes):
            for seg in own:
                y = 1.0 if seg.answer is Answer.DONE else 0.0
                m = len(seg.moments)
                gaps: list[float] = []
                acc: dict[Signal, float] = {}
                for mom in seg.moments:
                    z = bias + sum(w_map.get(sig, 0.0) for sig in mom.present)
                    p = (1.0 / (1.0 + math.exp(-z))) if z >= 0.0 else (math.exp(z) / (1.0 + math.exp(z)))
                    g = p - y
                    gaps.append(g)
                    for sig in mom.present:
                        acc[sig] = acc.get(sig, 0.0) + g
                for sig in seg.moments[-1].present:
                    grad = acc[sig] / m
                    s_map[sig] = s_map.get(sig, 0.0) + grad * grad
                    w_map[sig] = w_map.get(sig, 0.0) - config.step / (1.0 + math.sqrt(s_map[sig])) * grad
                b_grad = sum(gaps) / m
                bias_sum += b_grad * b_grad
                bias -= config.step / (1.0 + math.sqrt(bias_sum)) * b_grad
        presence: dict[Signal, tuple[int, int]] = {}
        for seg in own:
            done_i = int(seg.answer is Answer.DONE)
            for sig in seg.moments[-1].present:
                seen, hits = presence.get(sig, (0, 0))
                presence[sig] = (seen + 1, hits + done_i)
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
        )
    return OracleTable(entries, bounds)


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
            table.bounds,
            closed=True,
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
            moms = tuple((m.at, entry.confidence(m.present)) for m in seg.moments)
            facts.append(OracleGateFact(word, seg.number, seg.started_at, seg.ended_at, ans, entry.natural_count, moms))
    return tuple(facts), unlisted


def oracle_replay_night(
    rules: GateRules,
    last_night: GateTable,
    facts: Sequence[OracleGateFact],
    *,
    switch: bool,
) -> tuple[dict[tuple[str, int], OracleGateAccount], dict[str, list[tuple[datetime, datetime]]], GateTable]:
    """按门禁规则独立重放一天（白天判 + 晚上算帐，含 BUG-17 ② ``not before`` 不进线）。"""

    taken_day: dict[str, int] = {}
    said_map: dict[str, list[tuple[datetime, datetime]]] = {}
    said_flags: dict[tuple[str, int], bool] = {}
    for fact in sorted(facts, key=lambda f: (f.word, f.number)):
        if fact.opened_at >= fact.ended_at or not switch:
            said_flags[fact.word, fact.number] = False
            continue
        reached = next((m for m in fact.moments if m[1] >= last_night.line), None)
        verdict = Verdict.SAY
        if fact.natural_count < rules.min_occurrences:
            verdict = Verdict.TOO_FEW
        elif reached is None:
            verdict = Verdict.BELOW_LINE
        elif rules.daily_limit is not None and taken_day.get(fact.word, 0) >= rules.daily_limit:
            verdict = Verdict.DAILY_LIMIT
        elif last_night.gate_of(fact.word).mode is Mode.SILENT:
            verdict = Verdict.SILENT
        is_said = verdict is Verdict.SAY
        said_flags[fact.word, fact.number] = is_said
        if is_said:
            assert reached is not None
            taken_day[fact.word] = taken_day.get(fact.word, 0) + 1
            said_map.setdefault(fact.word, []).append((reached[0], reached[0]))

    words = dict(last_night.words)
    taken_night: dict[str, int] = {}
    resumed: set[str] = set()
    counted_outcomes: list[bool] = []
    accounts: dict[tuple[str, int], OracleGateAccount] = {}
    for fact in sorted(facts, key=lambda f: (f.word, f.number)):
        reached = next((m for m in fact.moments if m[1] >= last_night.line), None)
        before = None if reached is None else (fact.answer is Answer.DONE and _utc(reached[0]) < _utc(fact.ended_at))
        is_said = said_flags[fact.word, fact.number]
        if fact.opened_at >= fact.ended_at:
            bucket, counted, result = Bucket.NEVER_OPEN, False, None
        elif is_said:
            bucket = Bucket.SAID
            taken_night[fact.word] = taken_night.get(fact.word, 0) + 1
            cur = words.get(fact.word, WordGate())
            if fact.answer is Answer.UNKNOWN:
                result, counted = Result.UNCOUNTED, False
            elif fact.answer is Answer.DONE:
                result, counted = Result.RIGHT, True
                words[fact.word] = WordGate(cur.mode, 0, cur.hits)
            else:
                result, counted = Result.WRONG, True
                misses = cur.misses + 1
                words[fact.word] = (
                    WordGate(Mode.SILENT, misses, 0)
                    if cur.mode is Mode.REMIND and misses >= rules.misses_to_silence
                    else WordGate(cur.mode, misses, cur.hits)
                )
        elif fact.natural_count < rules.min_occurrences:
            bucket, counted, result = Bucket.TOO_FEW, False, None
        elif reached is None:
            bucket, counted, result = Bucket.BELOW_LINE, False, None
        elif rules.daily_limit is not None and taken_night.get(fact.word, 0) >= rules.daily_limit:
            bucket, counted, result = Bucket.DAILY_LIMIT, False, None
        else:
            counted = fact.answer is Answer.NOT_DONE or (fact.answer is Answer.DONE and bool(before))
            if last_night.gate_of(fact.word).mode is Mode.REMIND:
                bucket, result = Bucket.NOT_TAKEN, Result.UNCOUNTED
            elif fact.word in resumed:
                bucket, result = Bucket.AFTER_RESUME, Result.UNCOUNTED
            else:
                bucket = Bucket.SILENT
                cur = words.get(fact.word, WordGate())
                if fact.answer is Answer.DONE and bool(before):
                    hits = cur.hits + 1
                    if hits >= rules.hits_to_resume:
                        words[fact.word] = WordGate(Mode.REMIND, 0, 0)
                        resumed.add(fact.word)
                    else:
                        words[fact.word] = WordGate(cur.mode, cur.misses, hits)
                    result = Result.PREDICTED
                elif fact.answer is Answer.NOT_DONE:
                    words[fact.word] = WordGate(cur.mode, cur.misses, 0)
                    result = Result.MISPREDICTED
                else:
                    result = Result.UNCOUNTED
        if counted:
            counted_outcomes.append(fact.answer is Answer.DONE)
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

    line = last_night.line
    for done in counted_outcomes:
        line = line + rules.step * ((0.0 if done else 1.0) - rules.target)
    line = min(max(line, rules.floor), rules.ceiling)
    return accounts, said_map, GateTable(target=rules.target, line=line, words=words)
