"""极简门禁（v2）在原始冻结输入 ``tests/fixtures/scene_weights/{,mixed_}gate_segments.json.gz``（7797 段 / 73 天与
661 段 / 28 天，原始夹具一字不改）上与独立洁净室参考实现（``oracle_replay_night``）逐段、逐晚对齐。"""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from habitus.scene.weights import Answer
from habitus.scene.weights.gate import judge_open_segment, settle_gate_day
from habitus.scene.weights.gate_model import GateRules, GateSegment, Verdict, starting_table
from tests.unit.scene.weights_causal_oracle import OracleGateFact, oracle_replay_night

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "scene_weights"
CST = timezone(timedelta(hours=8))
SIZES = {"": (7797, 73), "mixed_": (661, 28)}
CONFIGS = (
    ("default_t020", GateRules(target=0.20, daily_limit=1), True),
    ("strict_t015", GateRules(target=0.15, daily_limit=1), True),
    ("loose_t025_unlimited", GateRules(target=0.25, daily_limit=None), True),
    ("switch_off", GateRules(target=0.20, daily_limit=1), False),
)


def _load(name: str) -> Any:
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _moment(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, CST)


@cache
def _segments(prefix: str) -> tuple[GateSegment, ...]:
    raw = _load(f"{prefix}gate_segments.json.gz")["段"]
    return tuple(
        GateSegment(
            word=item["词"],
            day=date.fromisoformat(item["日子"]),
            number=item["段号"],
            opened_at=_moment(item["开段"]),
            ended_at=_moment(item["结束"]),
            answer=Answer(item["答案"]),
            natural_count=item["自然做过几次"],
            moments=tuple((_moment(t), p) for t, p in item["时刻们"]),
            said=False,
        )
        for item in raw
    )


@pytest.mark.parametrize("prefix", sorted(SIZES))
@pytest.mark.parametrize(("label", "rules", "switch"), CONFIGS, ids=[c[0] for c in CONFIGS])
def test_minimalist_gate_matches_cleanroom_oracle_across_frozen_segments(
    prefix: str, label: str, rules: GateRules, switch: bool
) -> None:
    segments = _segments(prefix)
    by_day: dict[date, list[GateSegment]] = {}
    for seg in segments:
        by_day.setdefault(seg.day, []).append(seg)
    assert len(segments) == SIZES[prefix][0] and len(by_day) == SIZES[prefix][1]

    current = starting_table(rules)
    ref_current = starting_table(rules)
    judged = 0
    for day, day_segs in sorted(by_day.items()):
        ordered = sorted(day_segs, key=lambda s: (s.word, s.number))
        ref_facts = [
            OracleGateFact(s.word, s.day, s.number, s.opened_at, s.ended_at, s.answer, s.natural_count, s.moments)
            for s in ordered
        ]
        ref_accounts, ref_said, ref_tonight = oracle_replay_night(rules, ref_current, ref_facts, switch=switch, day=day)

        taken: dict[str, int] = {}
        with_said: list[GateSegment] = []
        for seg in ordered:
            if switch and seg.opened_at < seg.ended_at:
                verdict = judge_open_segment(
                    rules, current, seg.word, seg.natural_count, seg.moments, taken.get(seg.word, 0), day=day
                )
                judged += 1
                is_said = verdict.verdict is Verdict.SAY
            else:
                is_said = False
            taken[seg.word] = taken.get(seg.word, 0) + int(is_said)
            with_said.append(replace(seg, said=is_said))

        night = settle_gate_day(rules, current, with_said, day=day)
        assert night.table == ref_tonight, (label, day)
        for acc in night.accounts:
            want = ref_accounts[acc.word, acc.number]
            assert (acc.bucket, acc.counted, acc.result, acc.before, acc.said, acc.reached_at, acc.confidence) == (
                want.bucket,
                want.counted,
                want.result,
                want.before,
                want.said,
                want.reached_at,
                want.confidence,
            ), (label, day, acc.word, acc.number)
        if not switch:
            assert ref_said == {} and night.table.words == {}
        current, ref_current = night.table, ref_tonight

    never_open = sum(1 for item in segments if item.opened_at >= item.ended_at)
    assert judged == (SIZES[prefix][0] - never_open if switch else 0)
