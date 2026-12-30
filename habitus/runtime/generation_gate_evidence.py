"""提醒表换代的结果对象、单次刷新读盘缓存、证据指纹与保守表合并辅助函数。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, timedelta
from typing import Any

from habitus.scene.weights.daytime import empty_reconciliation
from habitus.scene.weights.gate_day import EMPTY_SAID_DIGEST, GateDay, SettledDay, tally
from habitus.scene.weights.gate_model import (
    CLOSING_POLARITIES,
    GateRules,
    GateTable,
    Result,
    SaidFeedback,
    SaidMoment,
    WordGate,
)
from habitus.scene.weights.gate_store import GateStore, GateStoreError
from habitus.scene.weights.model import Answer


@dataclass(frozen=True)
class GateRun:
    """这一代算出来的：算了的每一天、没有表的日子、用了更早的表的日子，这几天白天记的到线对账的数，"说了"的流水里读不出的
    行数、没算的日子里的行数和要算的日子里整份读不了的天数。"""

    days: tuple[SettledDay, ...]
    no_table_days: tuple[date, ...]
    earlier_table_days: tuple[date, ...]
    daytime: dict[str, Any] = field(default_factory=empty_reconciliation)
    said_unreadable: int = 0
    said_no_table: int = 0
    said_failed_days: int = 0

    def report(self) -> dict[str, object]:
        """这一步的报告：只有数与日子，不带词和信息的文字（进本地报告，也压平进 span）。"""

        computed = [item.record.day for item in self.days]
        counted = tally(self.days)
        said = {
            **counted["said"],
            "unreadable": self.said_unreadable,
            "failed_days": self.said_failed_days,
            "no_table": self.said_no_table,
        }
        return {
            "days": {
                "count": len(computed),
                "first": computed[0].isoformat() if computed else None,
                "last": computed[-1].isoformat() if computed else None,
            },
            "no_table_days": len(self.no_table_days),
            "earlier_table_days": len(self.earlier_table_days),
            **counted,
            "said": said,
            "daytime": self.daytime,
        }


class GateCache:
    """单次 ``refresh()`` 内的门禁记录快照缓存：每个日期最多读盘一次，避免同一次刷新中途出现瞬时 EIO 导致前序/后继凭空消失。"""

    def __init__(self, store: GateStore) -> None:
        self.store = store
        self._days: tuple[date, ...] | None = None
        self._records: dict[date, GateDay | None] = {}
        self.io_error_days: set[date] = set()

    def days(self) -> tuple[date, ...]:
        if self._days is None:
            self._days = self.store.days()
        return self._days

    def read(self, day: date) -> GateDay | None:
        if day not in self._records:
            try:
                self._records[day] = self.store.read(day)
            except GateStoreError:
                self._records[day] = None
            except OSError:
                self._records[day] = None
                self.io_error_days.add(day)
        return self._records[day]

    def put(self, record: GateDay) -> None:
        self._records[record.day] = record
        self.io_error_days.discard(record.day)
        if self._days is not None and record.day not in self._days:
            self._days = tuple(sorted((*self._days, record.day)))


def compute_said_evidence(
    said: Mapping[str, Sequence[SaidMoment]],
    feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]] | None = None,
) -> tuple[str, int, int]:
    """计算当日"说了"流水与终结显式反馈（正/负/已做）的规范 SHA-256 指纹及单调计数 ``(digest, said_count, closing_count)``。"""

    rows: list[list[object]] = []
    said_count = 0
    closing_count = 0
    for word in sorted(said):
        moments = said[word]
        if not moments:
            continue
        word_fb = () if feedback is None else feedback.get(word, ())
        items: list[list[object]] = []
        for index, (reached, claimed) in enumerate(moments):
            raw_fb = word_fb[index] if index < len(word_fb) else ()
            closing = sorted(
                {
                    (item.polarity, item.source, item.at.astimezone(UTC).isoformat())
                    for item in raw_fb
                    if item.polarity in CLOSING_POLARITIES
                }
            )
            said_count += 1
            closing_count += len(closing)
            items.append([reached.astimezone(UTC).isoformat(), claimed.astimezone(UTC).isoformat(), closing])
        rows.append([word, items])
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), said_count, closing_count


def compute_said_digest(
    said: Mapping[str, Sequence[SaidMoment]],
    feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]] | None = None,
) -> str:
    """计算当日"说了"流水与终结显式反馈（正/负/已做）的规范 SHA-256 指纹，供补证回放精准判变（独立于规矩参数）。"""

    digest, _said_count, _closing_count = compute_said_evidence(said, feedback)
    return digest


def compute_table_digest(table: GateTable) -> str:
    """计算提醒表快照的规范 SHA-256 指纹，供补证回放校验前序门禁状态链是否完整。"""

    body = {
        "target": float(table.target),
        "line": float(table.line),
        "words": {
            word: {
                "offset": float(state.offset),
                "muted_until": None if state.muted_until is None else state.muted_until.isoformat(),
            }
            for word, state in sorted(table.words.items())
        },
    }
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def has_matching_carried_input(record: GateDay, prev_digest: str) -> bool:
    return (
        record.carried_input is not None
        and record.bypassed_digest is not None
        and record.previous_digest is not None
        and prev_digest == record.bypassed_digest
        and compute_table_digest(record.carried_input) == record.previous_digest
    )


def missing_evidence(
    day: date,
    preserved: GateDay,
    old_prev: GateTable,
    day_said: Mapping[str, Sequence[SaidMoment]],
    day_feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]],
    rules: GateRules,
) -> bool:
    """判别追加写流水（said/feedback）相对已结算记录是否出现临时缺失、截断或回退，避免回放时抹除或误复活冷却。"""

    full_digest, current_said, current_closing = compute_said_evidence(day_said, day_feedback)
    if full_digest == preserved.said_digest or preserved.said_digest == EMPTY_SAID_DIGEST:
        return False
    if preserved.evidence_counts is not None:
        old_said, old_closing = preserved.evidence_counts
        return not (
            current_said >= old_said
            and current_closing >= old_closing
            and (current_said > old_said or current_closing > old_closing)
        )
    if full_digest == EMPTY_SAID_DIGEST:
        return True
    preserved_said = sum(1 for item in preserved.segments if item.said)
    if current_said < preserved_said or (current_closing == 0 and current_said <= preserved_said):
        return True
    neg_counts: dict[str, int] = {
        word: sum(1 for group in groups if any(item.polarity == "负" for item in group))
        for word, groups in day_feedback.items()
    }
    done_wrong_counts: dict[str, int] = {}
    for item in preserved.segments:
        if item.said and item.answer is Answer.DONE and item.result is Result.WRONG:
            done_wrong_counts[item.word] = done_wrong_counts.get(item.word, 0) + 1
    if any(neg_counts.get(word, 0) < needed for word, needed in done_wrong_counts.items()):
        return True
    if rules.reject_cooldown_days > 0:
        day_cooldown = day + timedelta(days=rules.reject_cooldown_days)
        for word, state in preserved.table.words.items():
            if state.muted_until == day_cooldown and old_prev.gate_of(word).muted_until != day_cooldown:
                if neg_counts.get(word, 0) < 1:
                    return True
    return False


def successor_proves_missing_evidence(
    day: date,
    later_days: Sequence[date],
    base: GateTable,
    day_said: Mapping[str, Sequence[SaidMoment]],
    day_feedback: Mapping[str, Sequence[Sequence[SaidFeedback]]],
    rules: GateRules,
    read_record: Callable[[date], GateDay | None],
    io_error_days: set[date],
) -> bool:
    """当 ``day`` 自身盘上门禁文件损坏/缺失需要重建时，借助完好后继记录的 ``previous_evidence_counts``（单调追加计数）
    或仅可能由 ``day`` 产生的冷却判定当前流水是否出现截断/缺失。"""

    _full_digest, current_said, current_closing = compute_said_evidence(day_said, day_feedback)
    for later_day in later_days:
        succ = read_record(later_day)
        if succ is None:
            if later_day in io_error_days:
                return True
            continue
        if succ.previous == day and succ.previous_evidence_counts is not None:
            old_said, old_closing = succ.previous_evidence_counts
            if current_said < old_said or current_closing < old_closing:
                return True
        if rules.reject_cooldown_days > 0:
            day_cooldown = day + timedelta(days=rules.reject_cooldown_days)
            if later_day < day_cooldown:
                for word, state in succ.table.words.items():
                    if state.muted_until == day_cooldown and base.gate_of(word).muted_until != day_cooldown:
                        has_neg = any(item.polarity == "负" for group in day_feedback.get(word, ()) for item in group)
                        if not has_neg:
                            return True
        break
    return False


def _expired_word(state: WordGate, day: date, cap: float) -> WordGate:
    offset = min(state.offset, cap)
    muted = None if state.muted_until is not None and state.muted_until <= day else state.muted_until
    return WordGate(offset=offset, muted_until=muted)


def merge_preserved_table(
    last: GateTable,
    preserved: GateTable,
    old_prev: GateTable,
    day: date,
    rules: GateRules,
    *,
    preserved_previous_digest: str | None = None,
) -> GateTable:
    stale_old_prev = (
        preserved_previous_digest is not None and compute_table_digest(old_prev) != preserved_previous_digest
    )
    if not stale_old_prev and last == old_prev:
        return preserved
    words: dict[str, WordGate] = {}
    for word in sorted(set(last.words) | set(preserved.words)):
        cur = _expired_word(last.gate_of(word), day, rules.offset_cap)
        kept = _expired_word(preserved.gate_of(word), day, rules.offset_cap)
        if stale_old_prev:
            muted_candidates = [item for item in (cur.muted_until, kept.muted_until) if item is not None]
            chosen = WordGate(
                offset=min(rules.offset_cap, max(cur.offset, kept.offset)),
                muted_until=max(muted_candidates) if muted_candidates else None,
            )
        else:
            base = _expired_word(old_prev.gate_of(word), day, rules.offset_cap)
            if kept == base:
                chosen = cur
            elif cur == base:
                chosen = kept
            else:
                muted_candidates = [item for item in (cur.muted_until, kept.muted_until) if item is not None]
                chosen = WordGate(
                    offset=min(rules.offset_cap, max(cur.offset, kept.offset)),
                    muted_until=max(muted_candidates) if muted_candidates else None,
                )
        if chosen.offset > 0.0 or chosen.muted_until is not None:
            words[word] = chosen
    return GateTable(target=preserved.target, line=preserved.line, words=words)


__all__ = [
    "GateCache",
    "GateRun",
    "compute_said_digest",
    "compute_said_evidence",
    "compute_table_digest",
    "has_matching_carried_input",
    "merge_preserved_table",
    "missing_evidence",
    "successor_proves_missing_evidence",
]
