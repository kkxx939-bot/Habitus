"""长新节点与生命周期的几处细节（阶段 C、D 复核与批次 2 回归）：重试补回的旧一轮不倒拨"最后被选中"、
调小配置后仍可读既有已落盘词表（BUG-25①）、B2_tier 两档抗噪驱逐、BUG-28 DST 回拨 UTC 比较与显式 zone、
BUG-10 带在用子词的 L2 不锁死 L1 候选槽、同一代里被删节点的日子帮上级凑够两天、换代读数进指标。"""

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
    """在 ``parent`` 下面长一个叫 ``name`` 的节点（记录挂在它上面）。"""

    return settle(vocabulary, parent, (Proposal(name, f"{name}这一种"),), at=moment, config=CONFIG)


def test_a_late_replay_of_an_earlier_turn_does_not_rewind_the_last_pick() -> None:
    vocabulary, x = grown(initial_words(Lane.SESSION), "写需求书", WRITE_DOC, at(4, 13))
    vocabulary, again = settle(vocabulary, x, (), at=at(4, 30), config=CONFIG)
    assert again == x and vocabulary.get(x).last_picked == at(4, 30)
    # 04-14 那一轮的选词在 05-04 才由重试堆补回、又复用了 X：最后被选中仍是 04-30
    replayed, same = grown(vocabulary, "写需求书", WRITE_DOC, at(4, 14))
    assert same == x and replayed.get(x).last_picked == at(4, 30)
    counted = count_active(replayed, (), today=date(2026, 5, 4), min_days=2, cap=100, retire_days=20)
    assert x in counted.vocabulary and counted.deleted == ()


def test_bug25_reading_a_state_file_survives_tightened_max_level_and_max_name_chars(tmp_path: Path) -> None:
    """BUG-25①：配置调小 ``max_level`` / ``max_name_chars`` 后，既有已落盘自长词仍可正常读出；
    结构非法条目继续拒读，而新节点入口仍按收紧后的配置拦截。"""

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

    # 建新节点入口仍受收紧配置限制：超 3 字或超 2 层均不建
    settled_long, picked_long = settle(loaded, WRITE_DOC, (Proposal("写新规格书", "五字"),), at=at(4, 14), config=tight)
    assert picked_long == WRITE_DOC and settled_long.named("写新规格书") is None
    l2 = loaded.named("写需求书文档")
    assert l2 is not None
    settled_deep, picked_deep = settle(loaded, l2.id, (Proposal("写条款", "三字"),), at=at(4, 14), config=tight)
    assert picked_deep == l2.id and settled_deep.named("写条款") is None

    # 结构非法（level < 2 或空名字）依然硬拒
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
    """B2_tier：同本地日 1-hit 杂词（tier 0）优先于跨本地日候选（tier 1）被驱逐，哪怕杂词更晚露面。"""

    cfg = BehaviorKindConfig(candidate_slots=2)
    voc = initial_words(Lane.SESSION)
    voc, a = settle(voc, WRITE_DOC, (Proposal("写需求书", "需求"),), at=at(4, 13, 9), config=cfg, zone=CST)
    voc, _ = settle(voc, a, (), at=at(4, 14, 9), config=cfg, zone=CST)  # 跨本地日：tier 1，seen=04-14 09:00
    voc, b = settle(
        voc, WRITE_DOC, (Proposal("写临时稿", "杂词"),), at=at(4, 14, 10), config=cfg, zone=CST
    )  # tier 0，更晚
    voc, c = settle(voc, WRITE_DOC, (Proposal("写设计书", "设计"),), at=at(4, 14, 11), config=cfg, zone=CST)
    assert a in voc and c in voc and b not in voc  # 挤掉同日杂词 B，保住跨日保护词 A

    # 两个剩余词都跨日（都是 tier 1）后，再满槽按 (seen_utc, id) 挤最老的
    voc, _ = settle(voc, c, (), at=at(4, 15, 11), config=cfg, zone=CST)  # C 跨日，seen=04-15 11:00
    voc, d = settle(voc, WRITE_DOC, (Proposal("写测试书", "测试"),), at=at(4, 15, 12), config=cfg, zone=CST)
    assert a not in voc and c in voc and d in voc


def test_bug28_dst_fallback_hour_uses_utc_for_last_picked_and_eviction() -> None:
    """BUG-28：秋季 DST 回拨同一小时内（PEP 495 fold=0 vs fold=1）全链路按 UTC 排序比较，本地日按显式 zone 算。"""

    la = ZoneInfo("America/Los_Angeles")
    # 2026-11-01 01:30 PDT (UTC 08:30, fold=0) 实际早于 01:15 PST (UTC 09:15, fold=1)，但墙钟直接比 01:15 < 01:30
    earlier = datetime(2026, 11, 1, 1, 30, tzinfo=la, fold=0)
    later = datetime(2026, 11, 1, 1, 15, tzinfo=la, fold=1)
    assert earlier.astimezone(UTC) < later.astimezone(UTC)

    cfg = BehaviorKindConfig(candidate_slots=2)
    voc = initial_words(Lane.SESSION)
    voc, first = settle(voc, WRITE_DOC, (Proposal("写需求书", "需求"),), at=earlier, config=cfg, zone=la)
    # 后来但墙钟更小的时刻仍推进 last_picked
    voc, _ = settle(voc, first, (), at=later, config=cfg, zone=la)
    assert voc.get(first).last_picked == later
    # 重试补回更早的 fold=0 不倒拨 last_picked
    voc, _ = settle(voc, first, (), at=earlier, config=cfg, zone=la)
    assert voc.get(first).last_picked == later

    # 驱逐排序按 UTC：old(08:30Z) 早于 new(09:15Z)，应挤掉 old 而非 new
    voc2 = initial_words(Lane.SESSION)
    voc2, old_w = settle(voc2, WRITE_DOC, (Proposal("写旧词", "旧"),), at=earlier, config=cfg, zone=la)
    voc2, new_w = settle(voc2, WRITE_DOC, (Proposal("写新词", "新"),), at=later, config=cfg, zone=la)
    after = datetime(2026, 11, 1, 2, 0, tzinfo=la)
    voc2, third = settle(voc2, WRITE_DOC, (Proposal("写三词", "三"),), at=after, config=cfg, zone=la)
    assert old_w not in voc2 and new_w in voc2 and third in voc2

    # 显式 zone 决定 deleted_on 的本地日：2026-04-13 20:00 UTC 在上海是 2026-04-14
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
    """BUG-10：(L2, L3) 中 L3 转在用后 L2 仍非在用（丙一 C14），此类带在用后代的 L2 不再占 L1 的候选槽，
    避免 5 条活跃两级链永久锁死 L1；纯候选 (L2, L3) 仍遵守裁定 101（不挤掉有活下级的候选）。"""

    cfg = BehaviorKindConfig(candidate_slots=2)
    voc = initial_words(Lane.SESSION)
    voc, l3_a = settle(
        voc, WRITE_DOC, (Proposal("写甲组", "甲"), Proposal("写甲细", "甲细")), at=at(4, 13, 9), config=cfg
    )
    voc, l3_b = settle(
        voc, WRITE_DOC, (Proposal("写乙组", "乙"), Proposal("写乙细", "乙细")), at=at(4, 13, 10), config=cfg
    )
    # 两条全在候选态：L1 候选槽满且都有活下级，新词不建（裁定 101 C15）
    blocked, picked_blocked = settle(voc, WRITE_DOC, (Proposal("写丙组", "丙"),), at=at(4, 13, 11), config=cfg)
    assert picked_blocked == WRITE_DOC and blocked.named("写丙组") is None

    # L3_a、L3_b 转在用（L2_a、L2_b 仍不在用）：它们不再占 L1 的候选槽，写丙组顺利建出且绝不动已有子树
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
    # X 自己最近还被选过（不到 20 天），Y 的两天都在 20 天前：这一代 Y 删掉，它的两天换算到 X 上，X 同一代转在用；
    # X 那时还是候选，这两天也算给它最近的不是候选的上级写文档（丙一 3.5），写文档同一代也转在用
    vocabulary = vocabulary.with_word(Word(**{**vars(vocabulary.get(x)), "last_picked": at(4, 20)}))
    picks = [(str(y), date(2026, 4, 1)), (str(y), date(2026, 4, 2))]
    counted = count_active(vocabulary, picks, today=date(2026, 4, 25), min_days=2, cap=100, retire_days=20)
    assert counted.deleted == (y,) and counted.added == tuple(sorted((x, WRITE_DOC)))
    assert dict(counted.vocabulary.active) == {x: date(2026, 4, 25), WRITE_DOC: date(2026, 4, 25)}
    assert counted.vocabulary.revision == vocabulary.revision + 1


def test_a_candidate_back_from_use_lends_its_parent_only_the_days_after_it_exited() -> None:
    """丙一 3.5 没写到的一种：自己长的节点退出在用、回到候选以后，只把退出那天之后的日子借给上级（在用那一段、退出之前的不借）。"""

    vocabulary, x = grown(initial_words(Lane.SESSION), "写需求书", WRITE_DOC, at(4, 1))
    vocabulary = vocabulary.with_word(Word(**{**vars(vocabulary.get(x)), "last_picked": at(4, 20)}))
    vocabulary = vocabulary.with_active({}, {x: date(2026, 4, 10)})  # 04-10 退出在用
    before = [(str(x), date(2026, 4, 5)), (str(x), date(2026, 4, 8))]
    counted = count_active(vocabulary, before, today=date(2026, 4, 21), min_days=2, cap=100, retire_days=20)
    assert WRITE_DOC not in counted.vocabulary.active  # 退出之前的两天不借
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
