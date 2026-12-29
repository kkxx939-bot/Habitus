from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from habitus.behavior.kinds.active import count_active
from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.kinds.grow import Proposal, settle
from habitus.behavior.kinds.ids import ClassId, Lane
from habitus.behavior.kinds.model import Vocabulary, Word, WordOrigin
from habitus.behavior.kinds.store import BehaviorKindStore, BehaviorKindStoreError
from habitus.behavior.kinds.words import initial_words
from habitus.foundation.observability import ObservationEvent, ObservationStatus
from habitus.infrastructure.observability.metrics import project_metric_updates
from habitus.infrastructure.store.sqlite import SQLiteLockStore

CST = timezone(timedelta(hours=8))
WRITE_DOC = ClassId(Lane.SESSION, 1)
CONFIG = BehaviorKindConfig()


def at(month: int, day: int, hour: int = 9) -> datetime:
    return datetime(2026, month, day, hour, tzinfo=CST)


def grown(vocabulary: Vocabulary, name: str, parent: ClassId, moment: datetime) -> tuple[Vocabulary, ClassId]:
    return settle(vocabulary, parent, (Proposal(name, f"{name}这一种"),), at=moment, config=CONFIG)


def test_a_late_replay_of_an_earlier_turn_does_not_rewind_the_last_pick() -> None:
    vocabulary, x = grown(initial_words(Lane.SESSION), "写需求书", WRITE_DOC, at(4, 13))
    vocabulary, again = settle(vocabulary, x, (), at=at(4, 30), config=CONFIG)
    assert again == x and vocabulary.get(x).last_picked == at(4, 30)
    replayed, same = grown(vocabulary, "写需求书", WRITE_DOC, at(4, 14))
    assert same == x and replayed.get(x).last_picked == at(4, 30)
    counted = count_active(replayed, (), today=date(2026, 5, 4), min_days=2, cap=100, retire_days=20)
    assert x in counted.vocabulary and counted.deleted == ()


def test_bug25_reading_a_state_file_survives_tightened_max_level_and_max_name_chars(tmp_path: Path) -> None:
    locks = SQLiteLockStore(tmp_path / "locks.sqlite3")
    writer = BehaviorKindStore(tmp_path, lane=Lane.SESSION, lock_store=locks, lock_ttl_seconds=30, config=CONFIG)
    writer.update(
        lambda vocabulary: settle(
            vocabulary,
            WRITE_DOC,
            (Proposal("写需求书文档", "二级六字词"), Proposal("写验收段明细", "三级六字词")),
            at=at(4, 13),
            config=CONFIG,
        )[0]
    )
    tight = BehaviorKindConfig(max_level=2, max_name_chars=3)
    reader = BehaviorKindStore(tmp_path, lane=Lane.SESSION, lock_store=locks, lock_ttl_seconds=30, config=tight)
    loaded = reader.read()
    assert loaded.named("写需求书文档") is not None
    assert loaded.named("写验收段明细") is not None

    settled_long, picked_long = settle(loaded, WRITE_DOC, (Proposal("写新规格书", "五字"),), at=at(4, 14), config=tight)
    assert picked_long == WRITE_DOC and settled_long.named("写新规格书") is None
    l2 = loaded.named("写需求书文档")
    assert l2 is not None
    settled_deep, picked_deep = settle(loaded, l2.id, (Proposal("写条款", "三字"),), at=at(4, 14), config=tight)
    assert picked_deep == l2.id and settled_deep.named("写条款") is None

    state = tmp_path / "kinds.state.json"
    raw = json.loads(state.read_text(encoding="utf-8"))
    for mutate in (
        lambda data: data["grown"][0].update(level=1),
        lambda data: data["grown"][0].update(name=""),
    ):
        broken = json.loads(json.dumps(raw))
        mutate(broken)
        state.write_text(json.dumps(broken, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(BehaviorKindStoreError, match="kinds.state.json"):
            reader.read()


def test_b2_tier_evicts_same_day_noise_before_cross_day_candidate() -> None:
    cfg = BehaviorKindConfig(candidate_slots=2)
    voc = initial_words(Lane.SESSION)
    voc, a = settle(voc, WRITE_DOC, (Proposal("写需求书", "需求"),), at=at(4, 13, 9), config=cfg, zone=CST)
    voc, _ = settle(voc, a, (), at=at(4, 14, 9), config=cfg, zone=CST)
    voc, b = settle(
        voc, WRITE_DOC, (Proposal("写临时稿", "杂词"),), at=at(4, 14, 10), config=cfg, zone=CST
    )
    voc, c = settle(voc, WRITE_DOC, (Proposal("写设计书", "设计"),), at=at(4, 14, 11), config=cfg, zone=CST)
    assert a in voc and c in voc and b not in voc

    voc, _ = settle(voc, c, (), at=at(4, 15, 11), config=cfg, zone=CST)
    voc, d = settle(voc, WRITE_DOC, (Proposal("写测试书", "测试"),), at=at(4, 15, 12), config=cfg, zone=CST)
    assert a not in voc and c in voc and d in voc


def test_bug28_dst_fallback_hour_uses_utc_for_last_picked_and_eviction() -> None:
    la = ZoneInfo("America/Los_Angeles")
    earlier = datetime(2026, 11, 1, 1, 30, tzinfo=la, fold=0)
    later = datetime(2026, 11, 1, 1, 15, tzinfo=la, fold=1)
    assert earlier.astimezone(UTC) < later.astimezone(UTC)

    cfg = BehaviorKindConfig(candidate_slots=2)
    voc = initial_words(Lane.SESSION)
    voc, first = settle(voc, WRITE_DOC, (Proposal("写需求书", "需求"),), at=earlier, config=cfg, zone=la)
    voc, _ = settle(voc, first, (), at=later, config=cfg, zone=la)
    assert voc.get(first).last_picked == later
    voc, _ = settle(voc, first, (), at=earlier, config=cfg, zone=la)
    assert voc.get(first).last_picked == later

    voc2 = initial_words(Lane.SESSION)
    voc2, old_w = settle(voc2, WRITE_DOC, (Proposal("写旧词", "旧"),), at=earlier, config=cfg, zone=la)
    voc2, new_w = settle(voc2, WRITE_DOC, (Proposal("写新词", "新"),), at=later, config=cfg, zone=la)
    after = datetime(2026, 11, 1, 2, 0, tzinfo=la)
    voc2, third = settle(voc2, WRITE_DOC, (Proposal("写三词", "三"),), at=after, config=cfg, zone=la)
    assert old_w not in voc2 and new_w in voc2 and third in voc2

    sh = ZoneInfo("Asia/Shanghai")
    voc3 = initial_words(Lane.SESSION)
    cfg1 = BehaviorKindConfig(candidate_slots=1)
    voc3, w1 = settle(
        voc3, WRITE_DOC, (Proposal("写甲词", "甲"),), at=datetime(2026, 4, 13, 19, 0, tzinfo=UTC), config=cfg1, zone=sh
    )
    voc3, _ = settle(
        voc3, WRITE_DOC, (Proposal("写乙词", "乙"),), at=datetime(2026, 4, 13, 20, 0, tzinfo=UTC), config=cfg1, zone=sh
    )
    (mark,) = [item for item in voc3.deleted if item.id == w1]
    assert mark.deleted_on == date(2026, 4, 14)


def test_bug10_active_l3_parent_l2_does_not_lock_l1_candidate_slots() -> None:
    cfg = BehaviorKindConfig(candidate_slots=2)
    voc = initial_words(Lane.SESSION)
    voc, l3_a = settle(
        voc, WRITE_DOC, (Proposal("写甲组", "甲"), Proposal("写甲细", "甲细")), at=at(4, 13, 9), config=cfg
    )
    voc, l3_b = settle(
        voc, WRITE_DOC, (Proposal("写乙组", "乙"), Proposal("写乙细", "乙细")), at=at(4, 13, 10), config=cfg
    )
    blocked, picked_blocked = settle(voc, WRITE_DOC, (Proposal("写丙组", "丙"),), at=at(4, 13, 11), config=cfg)
    assert picked_blocked == WRITE_DOC and blocked.named("写丙组") is None

    active_voc = voc.with_active({l3_a: date(2026, 4, 15), l3_b: date(2026, 4, 15)})
    unblocked, picked_new = settle(active_voc, WRITE_DOC, (Proposal("写丙组", "丙"),), at=at(4, 15, 11), config=cfg)
    assert picked_new != WRITE_DOC and unblocked.named("写丙组") is not None
    assert unblocked.named("写甲组") is not None and unblocked.named("写甲细") is not None
    assert unblocked.named("写乙组") is not None and unblocked.named("写乙细") is not None


def test_a_child_deleted_this_generation_lends_its_days_to_its_parent_in_the_same_generation() -> None:
    vocabulary, x = grown(initial_words(Lane.SESSION), "写需求书", WRITE_DOC, at(4, 1))
    y = vocabulary.next_id()
    vocabulary = vocabulary.with_word(
        Word(y, 3, "写验收段", x, "写验收段这一种", "文档", WordOrigin.GROWN, created_at=at(4, 1), last_picked=at(4, 2))
    )
    vocabulary = vocabulary.with_word(Word(**{**vars(vocabulary.get(x)), "last_picked": at(4, 20)}))
    picks = [(str(y), date(2026, 4, 1)), (str(y), date(2026, 4, 2))]
    counted = count_active(vocabulary, picks, today=date(2026, 4, 25), min_days=2, cap=100, retire_days=20)
    assert counted.deleted == (y,) and counted.added == tuple(sorted((x, WRITE_DOC)))
    assert dict(counted.vocabulary.active) == {x: date(2026, 4, 25), WRITE_DOC: date(2026, 4, 25)}
    assert counted.vocabulary.revision == vocabulary.revision + 1


def test_a_candidate_back_from_use_lends_its_parent_only_the_days_after_it_exited() -> None:
    vocabulary, x = grown(initial_words(Lane.SESSION), "写需求书", WRITE_DOC, at(4, 1))
    vocabulary = vocabulary.with_word(Word(**{**vars(vocabulary.get(x)), "last_picked": at(4, 20)}))
    vocabulary = vocabulary.with_active({}, {x: date(2026, 4, 10)})
    before = [(str(x), date(2026, 4, 5)), (str(x), date(2026, 4, 8))]
    counted = count_active(vocabulary, before, today=date(2026, 4, 21), min_days=2, cap=100, retire_days=20)
    assert WRITE_DOC not in counted.vocabulary.active
    after = [(str(x), date(2026, 4, 12)), (str(x), date(2026, 4, 15))]
    counted = count_active(vocabulary, after, today=date(2026, 4, 21), min_days=2, cap=100, retire_days=20)
    assert WRITE_DOC in counted.vocabulary.active and x in counted.vocabulary.active


def test_the_generation_word_counts_become_metrics() -> None:
    event = ObservationEvent(
        category="generation",
        operation="run",
        status=ObservationStatus.SUCCESS,
        duration_seconds=1.0,
        attributes={
            "outcome": "complete",
            "duration_seconds": 1.0,
            "active_words": 3,
            "waiting_words": 0,
            "deleted_words": 2,
            "exited_words": 1,
            "candidate_words": 4,
        },
    )
    gauges = {update.name: update.value for update in project_metric_updates(event) if update.kind == "gauge"}
    assert {name: gauges[name] for name in gauges if name.endswith("_words")} == {
        "generation_active_words": 3.0,
        "generation_waiting_words": 0.0,
        "generation_deleted_words": 2.0,
        "generation_exited_words": 1.0,
        "generation_candidate_words": 4.0,
    }
