"""基础词表的值对象、初始词表、在用状态存储与计数（裁定 101）。"""

from __future__ import annotations

import json
import threading
from datetime import date
from pathlib import Path

import pytest

from habitus.behavior.kinds.active import count_active
from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.kinds.ids import (
    ClassId,
    KindIdError,
    Lane,
    continued_token,
    is_word,
    lane_of_token,
    missing_token,
    not_event_token,
    pending_token,
)
from habitus.behavior.kinds.model import BehaviorKindError, Vocabulary, Word, reminder_sentence
from habitus.behavior.kinds.store import (
    BehaviorKindConflictError,
    BehaviorKindStore,
    BehaviorKindStoreError,
)
from habitus.behavior.kinds.words import initial_words, parse_words
from habitus.infrastructure.store.sqlite import SQLiteLockStore

S1, S2, S3 = (ClassId(Lane.SESSION, number) for number in (1, 2, 3))


def _words() -> Vocabulary:
    return Vocabulary(
        Lane.SESSION,
        (
            Word(S1, 1, "写文档", None, "新写一份文档", "文档"),
            Word(S2, 2, "写周报", S1, "写周期性的工作汇报", "文档"),
            Word(S3, 1, "查数据", None, "查一份数据", "数据"),
        ),
    )


def test_ids_round_trip_and_the_four_markers_belong_to_a_lane() -> None:
    assert ClassId.parse("s-k0007") == ClassId(Lane.SESSION, 7)
    with pytest.raises(KindIdError):
        ClassId.parse("s-k00007")
    for token in (pending_token, not_event_token, continued_token, missing_token):
        marker = token(Lane.PHYSICAL)
        assert not is_word(marker) and lane_of_token(marker) is Lane.PHYSICAL
    assert is_word("p-k0003")
    with pytest.raises(KindIdError):
        lane_of_token("s-迁移")


def test_the_packaged_initial_words_match_the_two_tables() -> None:
    session, physical = initial_words(Lane.SESSION), initial_words(Lane.PHYSICAL)
    assert len(session.words) == 279 and len(physical.words) == 223
    assert session.revision == 0 and not session.active
    assert [word.level for word in physical.words].count(3) == 12


def test_a_word_table_must_hang_together() -> None:
    with pytest.raises(BehaviorKindError, match="unknown parent"):
        Vocabulary(Lane.SESSION, (Word(S2, 2, "写周报", S1, "写周报", "文档"),))
    with pytest.raises(BehaviorKindError, match="does not follow"):
        Vocabulary(Lane.SESSION, (Word(S1, 1, "写文档", None, "写", "文档"), Word(S2, 3, "写周报", S1, "写", "文档")))
    with pytest.raises(BehaviorKindError, match="name repeats"):
        Vocabulary(Lane.SESSION, (Word(S1, 1, "写文档", None, "写", "文档"), Word(S3, 1, "写文档", None, "写", "文档")))
    with pytest.raises(BehaviorKindError, match="only level-1"):
        Word(S1, 2, "写文档", None, "写", "文档")
    assert reminder_sentence(_words().get(S2)) == "该写周报了"


def test_the_data_file_decoder_names_the_file_on_every_error() -> None:
    body = {"schema_version": "behavior_initial_words_v1", "lane": "session", "words": []}
    with pytest.raises(BehaviorKindError, match="here.json"):
        parse_words(json.dumps(body), lane=Lane.SESSION, source="here.json")
    body["words"] = [
        {"id": "s-k0001", "level": "1", "name": "写", "parent": None, "definition": "写", "domain": "文档"}
    ]
    with pytest.raises(BehaviorKindError, match="here.json.*level must be an integer"):
        parse_words(json.dumps(body), lane=Lane.SESSION, source="here.json")


def test_counting_needs_two_distinct_days_and_waits_when_full() -> None:
    words = _words()
    picks = [
        ("s-k0001", date(2026, 4, 13)),
        ("s-k0001", date(2026, 4, 13)),
        ("s-k0002", date(2026, 4, 13)),
        ("s-k0002", date(2026, 4, 15)),
        ("s-k0003", date(2026, 4, 14)),
        ("s-k0003", date(2026, 4, 15)),
        ("s-续话", date(2026, 4, 16)),
    ]
    counted = count_active(words, picks, today=date(2026, 4, 16), min_days=2, cap=1, retire_days=20)
    # 「写文档」只在一天里被选：不在用；另两个的"第二个日子"都是 04-15，同一天按编号，写周报（s-k0002）先进
    assert dict(counted.vocabulary.active) == {S2: date(2026, 4, 16)}
    assert counted.waiting == (S3,) and counted.vocabulary.revision == 1
    again = count_active(counted.vocabulary, picks, today=date(2026, 4, 17), min_days=2, cap=1, retire_days=20)
    assert again.vocabulary is counted.vocabulary  # 集合没变：修订号不动


def test_the_state_store_is_strict_and_writes_under_one_lease(tmp_path: Path) -> None:
    def kinds(ttl: int, locks: str = "locks.sqlite3") -> BehaviorKindStore:
        return BehaviorKindStore(
            tmp_path,
            lane=Lane.SESSION,
            lock_store=SQLiteLockStore(tmp_path / locks),
            lock_ttl_seconds=ttl,
            config=BehaviorKindConfig(),
        )

    store = kinds(30)
    fresh = store.read()
    assert fresh.revision == 0
    s2, s3 = ClassId(Lane.SESSION, 2), ClassId(Lane.SESSION, 3)
    updated = store.update(lambda vocabulary: vocabulary.with_active({s2: date(2026, 4, 16)}))
    assert store.read() == updated and (tmp_path / "kinds.md").read_text(encoding="utf-8").count("起在用") == 1
    # 另一个写者正持着租约：等满一个租约时长还拿不到，照 PathLock 抛 TimeoutError，盘上不动
    holding, release = threading.Event(), threading.Event()

    def slow(vocabulary: Vocabulary) -> Vocabulary:
        holding.set()
        release.wait(10)
        return vocabulary.with_active({**vocabulary.active, s3: date(2026, 4, 17)})

    holder = threading.Thread(target=store.update, args=(slow,))
    holder.start()
    assert holding.wait(10)
    try:
        with pytest.raises(TimeoutError):
            kinds(1).update(lambda vocabulary: vocabulary.with_active({}))
        assert set(store.read().active) == {s2}
    finally:
        release.set()
        holder.join(10)
    assert set(store.read().active) == {s2, s3}

    # 第二道防线：租约在手时盘上的写入序号还是变了（别的锁库上的写者绕过了这把租约），这一次不写、明确报错
    def overtaken(vocabulary: Vocabulary) -> Vocabulary:
        kinds(30, "other.sqlite3").update(lambda other: other.with_active({}))
        return vocabulary.with_active({**vocabulary.active, ClassId(Lane.SESSION, 4): date(2026, 4, 18)})

    with pytest.raises(BehaviorKindConflictError):
        store.update(overtaken)
    assert dict(store.read().active) == {}
    state = tmp_path / "kinds.state.json"
    raw = json.loads(state.read_text(encoding="utf-8"))
    for broken in ({**raw, "extra": 1}, {**raw, "active": [{"id": "s-k9999", "since": "2026-04-16"}]}):
        state.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(BehaviorKindStoreError, match="kinds.state.json"):
            store.read()
    state.write_text(state.read_text(encoding="utf-8")[:20], encoding="utf-8")
    with pytest.raises(BehaviorKindStoreError, match="kinds.state.json"):
        store.read()


def test_last_exited_persists_across_reentry_and_cleans_on_delete(tmp_path: Path) -> None:
    """P0-2：``last_exited`` 持久落盘（v3），重入后保留不与 active 冲突，with_word 保留、without 清理，旧 v2 明确拒读。"""

    from datetime import UTC, datetime

    from habitus.behavior.kinds.model import WordOrigin

    store = BehaviorKindStore(
        tmp_path,
        lane=Lane.SESSION,
        lock_store=SQLiteLockStore(tmp_path / "locks.sqlite3"),
        lock_ttl_seconds=30,
        config=BehaviorKindConfig(),
    )
    d1, d2, d3 = date(2026, 4, 10), date(2026, 4, 20), date(2026, 4, 25)
    # 退出后写入 exited + last_exited
    after_exit = store.update(lambda voc: voc.with_active({}, {S2: d2}))
    assert dict(after_exit.exited) == {S2: d2} and dict(after_exit.last_exited) == {S2: d2}
    # 重入在用：exited 清掉（守住 active & exited == ∅），last_exited 持久保留并落盘
    reentered = store.update(lambda voc: voc.with_active({S2: d3}, {}))
    assert dict(reentered.active) == {S2: d3} and dict(reentered.exited) == {}
    assert dict(reentered.last_exited) == {S2: d2}
    assert store.read() == reentered
    assert store.read().last_exited[S2] == d2
    # 未变化短路返回同一对象；仅改 last_exited 时不短路、且不涨 revision
    assert reentered.with_active({S2: d3}, {}) is reentered
    bumped_last = reentered.with_active({S2: d3}, {}, {S2: d3})
    assert bumped_last is not reentered and bumped_last.revision == reentered.revision
    assert bumped_last.last_exited[S2] == d3
    # with_word 保留 last_exited，without 同步清理 last_exited
    grown_id = reentered.next_id()
    grown_word = Word(
        grown_id,
        2,
        "测试自长词",
        S1,
        "测试",
        reentered.get(S1).domain,
        WordOrigin.GROWN,
        created_at=datetime(2026, 4, 1, 9, tzinfo=UTC),
    )
    with_grown = reentered.with_word(grown_word)
    assert dict(with_grown.last_exited) == {S2: d2}
    with_grown_exited = with_grown.with_active(with_grown.active, {grown_id: d1})
    assert grown_id in with_grown_exited.last_exited
    after_del = with_grown_exited.without(grown_id, on=d3)
    assert grown_id not in after_del.last_exited and after_del.last_exited[S2] == d2
    # 校验：active & exited 仍互斥；旧 v2 schema 与指向已删词的 last_exited 均拒读
    with pytest.raises(BehaviorKindError, match="both active and exited"):
        Vocabulary(Lane.SESSION, reentered.words, {S2: d3}, 0, (), {S2: d2})
    raw = json.loads((tmp_path / "kinds.state.json").read_text(encoding="utf-8"))
    assert raw["schema_version"] == "behavior_kinds_state_v3"
    v2_raw = {key: value for key, value in raw.items() if key != "last_exited"}
    v2_raw["schema_version"] = "behavior_kinds_state_v2"
    (tmp_path / "kinds.state.json").write_text(json.dumps(v2_raw), encoding="utf-8")
    with pytest.raises(BehaviorKindStoreError, match="kinds.state.json.*no migration"):
        store.read()
