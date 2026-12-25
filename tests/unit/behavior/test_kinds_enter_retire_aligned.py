"""转在用与退出同一把尺子：按"退出"的口径现在就该退出的词，不转在用。

场景号（R1…R15）对应丁批测试输入的场景表。这一代的日子默认是 ``TODAY``（05-03），"差 N 天"= ``TODAY`` 减最后一次直接选中；
入口是真实的 ``count_active`` 与 ``VocabularyCounter.count``，断言只看词表、计数结果和落盘状态。
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from habitus.behavior.kinds.active import ActiveCount, count_active
from habitus.behavior.kinds.config import BehaviorKindConfig
from habitus.behavior.kinds.ids import ClassId, Lane
from habitus.behavior.kinds.model import Vocabulary, Word, WordOrigin
from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.behavior.model import BehaviorKind
from habitus.behavior.tree import BehaviorTree
from habitus.behavior.tree.writer import BehaviorDocumentWriter
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.runtime.generation_vocabulary import VocabularyCounter
from habitus.runtime.scene_vocabulary import kind_resolution
from habitus.series import EventSeries
from habitus.series.model import SeriesRecord
from habitus.series.reader import SeriesReader
from tests.unit.behavior.tree_payloads import occurrence_payload

TODAY = date(2026, 5, 3)
RETIRE_DAYS = (7, 20)

PARENT = ClassId(Lane.SESSION, 1)
WORD = ClassId(Lane.SESSION, 2)
OTHER = ClassId(Lane.SESSION, 3)
CHILD = ClassId(Lane.SESSION, 11)
GRANDCHILD = ClassId(Lane.SESSION, 12)


def day(month: int, number: int) -> date:
    return date(2026, month, number)


def moment(on: date) -> datetime:
    return datetime(on.year, on.month, on.day, 10, 0, tzinfo=UTC)


def initial(word_id: ClassId) -> Word:
    return Word(word_id, 1, f"初始词{word_id.number}", None, "测试用的初始词", "测试")


def grown(
    word_id: ClassId,
    parent: ClassId,
    *,
    level: int = 2,
    written: date = date(2026, 3, 1),
    last_picked: date | None = None,
) -> Word:
    return Word(
        word_id,
        level,
        f"长出来的词{word_id.number}",
        parent,
        "测试用的自己长的词",
        "测试",
        origin=WordOrigin.GROWN,
        created_at=moment(written),
        last_picked=None if last_picked is None else moment(last_picked),
    )


def words(
    *items: Word,
    active: dict[ClassId, date] | None = None,
    exited: dict[ClassId, date] | None = None,
) -> Vocabulary:
    return Vocabulary(Lane.SESSION, items, active or {}, 0, (), exited or {})


def picks(word_id: ClassId, *days: date) -> list[tuple[str, date]]:
    return [(str(word_id), item) for item in days]


def count(
    vocabulary: Vocabulary,
    records: Iterable[tuple[str, date]],
    *,
    today: date = TODAY,
    cap: int = 100,
    retire_days: int = 20,
) -> ActiveCount:
    return count_active(vocabulary, records, today=today, min_days=2, cap=cap, retire_days=retire_days)


def generation(vocabulary: Vocabulary, records: list[tuple[str, date]], today: date) -> ActiveCount:
    """按换代的口径数一代：序列只含这一代的日子之前的记录。"""

    return count(vocabulary, [item for item in records if item[1] < today], today=today)


def assert_stays_out(result: ActiveCount, before: Vocabulary) -> None:
    assert result.added == ()
    assert result.waiting == ()
    assert dict(result.vocabulary.active) == dict(before.active)
    assert result.vocabulary.revision == before.revision
    assert dict(result.vocabulary.exited) == dict(before.exited)


# ── 边界日 ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "seen",
    [
        pytest.param((day(4, 12), day(4, 13)), id="R1-差20"),
        pytest.param((day(4, 11), day(4, 12)), id="R2-差21"),
    ],
)
def test_r1_r2_a_word_already_due_to_retire_does_not_enter(seen: tuple[date, date]) -> None:
    """R1、R2：最后一次直接选中差 20、21 天，按退出的口径已经到期：不转在用、不等名额，修订号和退出记录都不动。"""

    before = words(initial(WORD))
    assert_stays_out(count(before, picks(WORD, *seen)), before)


def test_r1_a_due_word_keeps_its_earlier_exit_record() -> None:
    """R1："退出记录不变"：退出过的词退出后又凑够两天，但已经到期，原来的退出日要留着。"""

    before = words(initial(WORD), exited={WORD: day(4, 1)})
    result = count(before, picks(WORD, day(4, 12), day(4, 13)))
    assert_stays_out(result, before)
    assert dict(result.vocabulary.exited) == {WORD: day(4, 1)}


def test_r1_the_next_generation_has_no_enter_then_exit() -> None:
    """R1：连跑两代，不出现"这一代转在用、下一代退出"，也不留下新的退出记录。"""

    records = picks(WORD, day(4, 12), day(4, 13))
    first = generation(words(initial(WORD)), records, TODAY)
    second = generation(first.vocabulary, records, TODAY + timedelta(days=1))
    assert first.added == () and second.added == ()
    assert second.exited == ()
    assert dict(second.vocabulary.active) == {}
    assert dict(second.vocabulary.exited) == {}
    assert second.vocabulary.revision == 0


def test_r3_one_day_short_still_enters_and_retires_on_the_next_generation() -> None:
    """R3：差 19 天仍转在用；下一代差 20 天、其间没再被选中，照常退出。"""

    records = picks(WORD, day(4, 13), day(4, 14))
    first = generation(words(initial(WORD)), records, TODAY)
    assert first.added == (WORD,)
    assert dict(first.vocabulary.active) == {WORD: TODAY}
    assert first.vocabulary.revision == 1

    tomorrow = TODAY + timedelta(days=1)
    second = generation(first.vocabulary, records, tomorrow)
    assert second.exited == (WORD,)
    assert dict(second.vocabulary.active) == {}
    assert dict(second.vocabulary.exited) == {WORD: tomorrow}
    assert second.vocabulary.revision == 2


def test_r4_a_recent_word_enters() -> None:
    """R4：最后一次差 1 天，转在用。"""

    result = count(words(initial(WORD)), picks(WORD, day(4, 30), day(5, 2)))
    assert result.added == (WORD,)
    assert result.waiting == ()
    assert dict(result.vocabulary.active) == {WORD: TODAY}


def full_house() -> tuple[Vocabulary, list[tuple[str, date]]]:
    """``cap=1`` 已被另一个新鲜的词占满。"""

    vocabulary = words(initial(OTHER), initial(WORD), active={OTHER: day(5, 1)})
    return vocabulary, picks(OTHER, day(5, 2))


def test_r5_a_due_word_does_not_wait_for_a_seat() -> None:
    """R5：满额时差 20 天的词不进 ``waiting``。"""

    vocabulary, held = full_house()
    result = count(vocabulary, [*held, *picks(WORD, day(4, 12), day(4, 13))], cap=1)
    assert result.waiting == ()
    assert result.added == ()
    assert dict(result.vocabulary.active) == {OTHER: day(5, 1)}


def test_r6_a_word_one_day_short_waits_for_a_seat() -> None:
    """R6：满额时差 19 天的词照常进 ``waiting``。"""

    vocabulary, held = full_house()
    result = count(vocabulary, [*held, *picks(WORD, day(4, 13), day(4, 14))], cap=1)
    assert result.waiting == (WORD,)
    assert result.added == ()
    assert dict(result.vocabulary.active) == {OTHER: day(5, 1)}


def test_r7_a_due_word_does_not_take_the_seat_of_a_fresh_one() -> None:
    """R7：只有一个空位，A 差 31 天、B 差 1 天：到期的 A 不占名额，B 转在用，没有人等着。"""

    before = words(initial(WORD), initial(OTHER))
    result = count(before, [*picks(WORD, day(4, 1), day(4, 2)), *picks(OTHER, day(5, 1), day(5, 2))], cap=1)
    assert result.added == (OTHER,)
    assert result.waiting == ()
    assert dict(result.vocabulary.active) == {OTHER: TODAY}


@pytest.mark.parametrize("retire_days", RETIRE_DAYS)
def test_r1_boundary_follows_the_configured_retire_days(retire_days: int) -> None:
    """R1（换一个 ``retire_days``）：差正好 ``retire_days`` 天不转在用，防止写死 20。"""

    last = TODAY - timedelta(days=retire_days)
    before = words(initial(WORD))
    result = count(before, picks(WORD, last - timedelta(days=1), last), retire_days=retire_days)
    assert_stays_out(result, before)


@pytest.mark.parametrize("retire_days", RETIRE_DAYS)
def test_r3_boundary_follows_the_configured_retire_days(retire_days: int) -> None:
    """R3（换一个 ``retire_days``）：差 ``retire_days - 1`` 天仍转在用。"""

    last = TODAY - timedelta(days=retire_days - 1)
    result = count(words(initial(WORD)), picks(WORD, last - timedelta(days=1), last), retire_days=retire_days)
    assert result.added == (WORD,)
    assert dict(result.vocabulary.active) == {WORD: TODAY}


# ── 已经在用的词：退出行为不变 ────────────────────────────────────────────


@pytest.mark.parametrize("retire_days", RETIRE_DAYS)
def test_r8_an_active_word_at_the_limit_retires(retire_days: int) -> None:
    """R8：在用的词最后一次差 ``retire_days`` 天：退出，记这一代的日子，修订号加一。"""

    last = TODAY - timedelta(days=retire_days)
    before = words(initial(WORD), active={WORD: last - timedelta(days=30)})
    result = count(before, picks(WORD, last), retire_days=retire_days)
    assert result.exited == (WORD,)
    assert result.added == ()
    assert dict(result.vocabulary.active) == {}
    assert dict(result.vocabulary.exited) == {WORD: TODAY}
    assert result.vocabulary.revision == before.revision + 1


@pytest.mark.parametrize("retire_days", RETIRE_DAYS)
def test_r9_an_active_word_one_day_short_stays(retire_days: int) -> None:
    """R9：在用的词最后一次差 ``retire_days - 1`` 天：留在用，什么都不变。"""

    last = TODAY - timedelta(days=retire_days - 1)
    since = last - timedelta(days=30)
    before = words(initial(WORD), active={WORD: since})
    result = count(before, picks(WORD, last), retire_days=retire_days)
    assert result.exited == ()
    assert dict(result.vocabulary.active) == {WORD: since}
    assert dict(result.vocabulary.exited) == {}
    assert result.vocabulary.revision == before.revision


# ── 候选下级、自己长的词、退出过的词 ──────────────────────────────────────


def test_r10_a_parent_never_picked_directly_enters_on_borrowed_days() -> None:
    """R10：初始词从没被直接选中，候选下级借来两天：上级和下级都转在用（没有"最后一次"，不算到期）。"""

    before = words(initial(PARENT), grown(CHILD, PARENT, last_picked=day(5, 2)))
    result = count(before, picks(CHILD, day(5, 1), day(5, 2)))
    assert set(result.added) == {PARENT, CHILD}
    assert dict(result.vocabulary.active) == {PARENT: TODAY, CHILD: TODAY}


def test_r10b_a_parent_last_picked_long_ago_does_not_enter_on_borrowed_days() -> None:
    """R10b：同 R10，但初始词 03-06 被直接选中过（差 58 天）：上级不转在用，下级照转。"""

    before = words(initial(PARENT), grown(CHILD, PARENT, last_picked=day(5, 2)))
    result = count(before, [*picks(PARENT, day(3, 6)), *picks(CHILD, day(5, 1), day(5, 2))])
    assert result.added == (CHILD,)
    assert result.waiting == ()
    assert dict(result.vocabulary.active) == {CHILD: TODAY}


def test_r11_a_due_candidate_with_a_live_child_stays_and_its_parent_enters() -> None:
    """R11：自己长的候选差 20 天、下面有活着的下级：它不转在用、不删；从没被直接选中的初始上级照转。"""

    before = words(
        initial(PARENT),
        grown(CHILD, PARENT, last_picked=day(4, 13)),
        grown(GRANDCHILD, CHILD, level=3, written=day(5, 1)),
    )
    result = count(before, picks(CHILD, day(4, 12), day(4, 13)))
    assert result.added == (PARENT,)
    assert result.waiting == ()
    assert result.deleted == ()
    assert CHILD in result.vocabulary
    assert GRANDCHILD in result.vocabulary
    assert dict(result.vocabulary.active) == {PARENT: TODAY}


def test_r12_a_due_candidate_is_deleted_and_its_days_do_not_lift_the_parent() -> None:
    """R12：自己长的候选差 20 天、没有下级：删掉；旧日子换算到上级后，上级最后一次也差 20 天，不转在用。"""

    before = words(initial(PARENT), grown(CHILD, PARENT, last_picked=day(4, 13)))
    result = count(before, picks(CHILD, day(4, 12), day(4, 13)))
    assert result.deleted == (CHILD,)
    assert CHILD not in result.vocabulary
    assert_stays_out(result, before)


def test_r13_the_latest_of_series_and_last_picked_counts_as_the_last_time() -> None:
    """R13：序列里的日子很旧，但状态里 ``last_picked`` 是 05-02：最后一次取最晚的，转在用。"""

    before = words(initial(PARENT), grown(CHILD, PARENT, last_picked=day(5, 2)))
    result = count(before, picks(CHILD, day(3, 2), day(3, 3)))
    assert set(result.added) == {PARENT, CHILD}
    assert dict(result.vocabulary.active) == {PARENT: TODAY, CHILD: TODAY}


def test_r14_days_before_the_exit_stay_void() -> None:
    """R14：04-20 退出过，退出后只有 05-01 一天：退出前的日子仍作废，不转在用。"""

    before = words(initial(WORD), exited={WORD: day(4, 20)})
    result = count(before, picks(WORD, day(4, 10), day(4, 11), day(5, 1)))
    assert_stays_out(result, before)


def test_r15_two_days_after_the_exit_enter_again() -> None:
    """R15：04-20 退出过，退出后 04-25、05-01 两天：转在用，退出记录清掉，修订号加一。"""

    before = words(initial(WORD), exited={WORD: day(4, 20)})
    result = count(before, picks(WORD, day(4, 25), day(5, 1)))
    assert result.added == (WORD,)
    assert dict(result.vocabulary.active) == {WORD: TODAY}
    assert dict(result.vocabulary.exited) == {}
    assert result.vocabulary.revision == before.revision + 1


# ── 实盘例子的摆法：逐代连跑 ──────────────────────────────────────────────


def test_budget_case_waits_for_a_fresh_direct_pick_and_keeps_the_older_days() -> None:
    """做预算（R10b 的实盘例子）：03-27 直接选中一次，04-27 候选下级借来一次。04-28 起每一代都不转在用、也不退出；
    05-27 再直接选中一次，05-28 转在用（03-27、04-27 没有作废，否则一天不够数）。"""

    records = [*picks(PARENT, day(3, 27), day(5, 27)), *picks(CHILD, day(4, 27))]
    vocabulary = words(initial(PARENT), grown(CHILD, PARENT, written=day(4, 20), last_picked=day(4, 27)))
    today = day(4, 28)
    while today < day(5, 28):
        result = generation(vocabulary, records, today)
        assert result.added == (), f"{today} 不该转在用"
        assert result.exited == (), f"{today} 不该退出"
        assert result.waiting == (), f"{today} 不该等名额"
        vocabulary = result.vocabulary
        today += timedelta(days=1)

    final = generation(vocabulary, records, day(5, 28))
    assert final.added == (PARENT,)
    assert dict(final.vocabulary.active) == {PARENT: day(5, 28)}


def test_writing_plan_case_enters_only_after_a_fresh_direct_pick() -> None:
    """写方案（R12 的实盘例子）：下级这一代被删，旧日子换算到上级后差 20 天：上级不转在用；05-06 直接选中一次，下一代转在用。"""

    records = [*picks(CHILD, day(4, 12), day(4, 13)), *picks(PARENT, day(5, 6))]
    vocabulary = words(initial(PARENT), grown(CHILD, PARENT, last_picked=day(4, 13)))

    deleted = generation(vocabulary, records, TODAY)
    assert deleted.deleted == (CHILD,)
    assert deleted.added == ()
    vocabulary = deleted.vocabulary

    today = TODAY + timedelta(days=1)
    while today < day(5, 7):
        result = generation(vocabulary, records, today)
        assert result.added == (), f"{today} 不该转在用"
        assert result.exited == (), f"{today} 不该退出"
        vocabulary = result.vocabulary
        today += timedelta(days=1)

    final = generation(vocabulary, records, day(5, 7))
    assert final.added == (PARENT,)
    assert dict(final.vocabulary.active) == {PARENT: day(5, 7)}


# ── 走换代那一步：真实读写词表状态 ────────────────────────────────────────


def kind_store(root: Path) -> BehaviorKindStore:
    return BehaviorKindStore(
        root,
        lane=Lane.SESSION,
        lock_store=SQLiteLockStore(root / "locks.sqlite3"),
        lock_ttl_seconds=30,
    )


def series_of(token: str, *days: date) -> EventSeries:
    return EventSeries(
        cutoff=TODAY,
        records=tuple(
            SeriesRecord(
                uri=f"occ:{item.isoformat()}.md",
                name="测试行为",
                day=item,
                started_at=moment(item),
                last_observed_at=moment(item) + timedelta(minutes=10),
                kind_token=token,
                lane=Lane.SESSION.value,
                classified=True,
                reminded=False,
                summary="测试行为",
            )
            for item in days
        ),
    )


@pytest.mark.parametrize("retire_days", RETIRE_DAYS)
def test_r1_through_the_generation_step_leaves_the_state_on_disk_unchanged(tmp_path: Path, retire_days: int) -> None:
    """R1（走 ``VocabularyCounter.count``）：差 ``retire_days`` 天的词不转在用，重新读盘在用集合和修订号都没变。"""

    store = kind_store(tmp_path)
    word = store.read().words[0].id
    last = TODAY - timedelta(days=retire_days)
    counter = VocabularyCounter(store, BehaviorKindConfig(retire_days=retire_days))

    counted = counter.count(series_of(str(word), last - timedelta(days=1), last), TODAY)

    assert counted.added == 0
    assert counted.waiting == 0
    reread = kind_store(tmp_path).read()
    assert dict(reread.active) == {}
    assert reread.revision == 0


@pytest.mark.parametrize("retire_days", RETIRE_DAYS)
def test_r3_through_the_generation_step_writes_the_active_word(tmp_path: Path, retire_days: int) -> None:
    """R3（走 ``VocabularyCounter.count``，对照）：差 ``retire_days - 1`` 天的词转在用，重新读盘能读到。"""

    store = kind_store(tmp_path)
    word = store.read().words[0].id
    last = TODAY - timedelta(days=retire_days - 1)
    counter = VocabularyCounter(store, BehaviorKindConfig(retire_days=retire_days))

    counted = counter.count(series_of(str(word), last - timedelta(days=1), last), TODAY)

    assert counted.added == 1
    assert counted.waiting == 0
    reread = kind_store(tmp_path).read()
    assert dict(reread.active) == {word: TODAY}
    assert reread.revision == 1


# ── 批次 2：B_CleanBase 四分支、BUG-27、L2 永生防线、35d/20d、P0-1 端到端 ───


def test_bug27_borrowed_parent_survives_old_child_tombstone_and_reenters_cleanly() -> None:
    """BUG-27：借日入场的父词次日遇老候选到期上卷旧墓碑时以激活日兜底不振荡；退出后旧墓碑也不阻断再次重入。"""

    old_child = ClassId(Lane.SESSION, 21)
    new_child = ClassId(Lane.SESSION, 22)
    later_child = ClassId(Lane.SESSION, 23)
    d1 = date(2026, 4, 1)

    voc = words(
        initial(PARENT),
        grown(old_child, PARENT, written=d1, last_picked=d1),
        grown(new_child, PARENT, written=d1 + timedelta(days=17), last_picked=d1 + timedelta(days=18)),
    )
    records = [
        (str(old_child), d1),
        (str(new_child), d1 + timedelta(days=17)),
        (str(new_child), d1 + timedelta(days=18)),
    ]

    # D20：old_child 尚差 19 天未删；PARENT 借日转在用
    d20 = d1 + timedelta(days=19)
    res20 = count_active(voc, records, today=d20, min_days=2, cap=100, retire_days=20, active_retire_days=35)
    assert PARENT in res20.added and new_child in res20.added and old_child not in res20.deleted

    # D21：old_child 到期删除并上卷 D1 墓碑到 PARENT；PARENT 有分支 2 兜底不退出
    d21 = d1 + timedelta(days=20)
    res21 = count_active(
        res20.vocabulary, records, today=d21, min_days=2, cap=100, retire_days=20, active_retire_days=35
    )
    assert res21.deleted == (old_child,)
    assert res21.exited == ()
    assert PARENT in res21.vocabulary.active

    # 借日入场无自身多日跨度，满 20 天后在 D40 准时退出（记录 last_exited）
    d39 = d20 + timedelta(days=19)
    res39 = count_active(
        res21.vocabulary, records, today=d39, min_days=2, cap=100, retire_days=20, active_retire_days=35
    )
    assert PARENT in res39.vocabulary.active
    d40 = d20 + timedelta(days=20)
    res40 = count_active(
        res39.vocabulary, records, today=d40, min_days=2, cap=100, retire_days=20, active_retire_days=35
    )
    assert PARENT in res40.exited
    assert res40.vocabulary.last_exited[PARENT] == d40

    # D42、D43 新候选借日，D44 重入不被 D1 旧墓碑卡死（分支 4）
    d42, d43, d44 = d40 + timedelta(days=2), d40 + timedelta(days=3), d40 + timedelta(days=4)
    voc44 = res40.vocabulary.with_word(grown(later_child, PARENT, written=d42, last_picked=d43))
    records44 = [*records, (str(later_child), d42), (str(later_child), d43)]
    res44 = count_active(voc44, records44, today=d44, min_days=2, cap=100, retire_days=20, active_retire_days=35)
    assert PARENT in res44.added and later_child in res44.added
    assert PARENT not in res44.vocabulary.exited
    assert res44.vocabulary.last_exited[PARENT] == d40  # 重入后 last_exited 持久保留


def test_l2_exited_with_live_l3_is_deleted_when_l3_expires_not_immortal_zombie() -> None:
    """分支 3：L2 因带活 L3 退回候选后，L3 到期删除时 L2 同一代连带删除，绝不沦为永生僵尸。"""

    d1 = date(2026, 4, 1)
    d2 = d1 + timedelta(days=1)
    d10 = d1 + timedelta(days=9)
    d22 = d2 + timedelta(days=20)
    d30 = d10 + timedelta(days=20)

    voc = words(
        initial(PARENT),
        grown(CHILD, PARENT, written=d1, last_picked=d2),
        grown(GRANDCHILD, CHILD, level=3, written=d10, last_picked=d10),
        active={CHILD: d1 + timedelta(days=2)},
    )
    records = [(str(CHILD), d1), (str(CHILD), d2), (str(GRANDCHILD), d10)]

    # D22：CHILD 差 20 天（span=1<5）但有活子词 GRANDCHILD，退出在用回到候选
    res22 = count_active(voc, records, today=d22, min_days=2, cap=100, retire_days=20, active_retire_days=35)
    assert res22.exited == (CHILD,) and res22.deleted == ()
    assert CHILD in res22.vocabulary and res22.vocabulary.last_exited[CHILD] == d22

    # D30：GRANDCHILD 到期删除，CHILD 随之在同一代被删（不永生）
    res30 = count_active(
        res22.vocabulary, records, today=d30, min_days=2, cap=100, retire_days=20, active_retire_days=35
    )
    assert set(res30.deleted) == {GRANDCHILD, CHILD}
    assert CHILD not in res30.vocabulary and CHILD not in res30.vocabulary.last_exited

    # 对照：退出后 D25 新长了 GRANDCHILD_B，则 D30 只删 GRANDCHILD，D45 GRANDCHILD_B 到期时才删 CHILD
    d25 = d22 + timedelta(days=3)
    d45 = d25 + timedelta(days=20)
    gc_b = ClassId(Lane.SESSION, 13)
    voc_b = res22.vocabulary.with_word(grown(gc_b, CHILD, level=3, written=d25, last_picked=d25))
    records_b = [*records, (str(gc_b), d25)]
    res30_b = count_active(voc_b, records_b, today=d30, min_days=2, cap=100, retire_days=20, active_retire_days=35)
    assert res30_b.deleted == (GRANDCHILD,) and CHILD in res30_b.vocabulary
    res45_b = count_active(
        res30_b.vocabulary, records_b, today=d45, min_days=2, cap=100, retire_days=20, active_retire_days=35
    )
    assert set(res45_b.deleted) == {gc_b, CHILD}


def test_active_retire_35d_for_established_word_vs_20d_for_short_burst_and_candidate() -> None:
    """简化版淘汰期：已在用且退出后自身直选跨度 ≥ 5 天的老词用 35 天；短突发（<5d）、候选与退后短复工一律严格 20 天。"""

    d1 = date(2026, 4, 1)
    # 老词：D1 与 D6（span = 5 >= 5）
    d6 = d1 + timedelta(days=5)
    voc_old = words(initial(WORD), active={WORD: d6 + timedelta(days=1)})
    picks_old = picks(WORD, d1, d6)
    assert (
        count_active(
            voc_old,
            picks_old,
            today=d6 + timedelta(days=20),
            min_days=2,
            cap=100,
            retire_days=20,
            active_retire_days=35,
        ).exited
        == ()
    )
    assert (
        count_active(
            voc_old,
            picks_old,
            today=d6 + timedelta(days=34),
            min_days=2,
            cap=100,
            retire_days=20,
            active_retire_days=35,
        ).exited
        == ()
    )
    retired = count_active(
        voc_old, picks_old, today=d6 + timedelta(days=35), min_days=2, cap=100, retire_days=20, active_retire_days=35
    )
    assert retired.exited == (WORD,)

    # 短突发：D1 与 D5（span = 4 < 5），20 天准时退场
    d5 = d1 + timedelta(days=4)
    voc_short = words(initial(WORD), active={WORD: d5 + timedelta(days=1)})
    assert count_active(
        voc_short,
        picks(WORD, d1, d5),
        today=d5 + timedelta(days=20),
        min_days=2,
        cap=100,
        retire_days=20,
        active_retire_days=35,
    ).exited == (WORD,)

    # 候选（不在用）即使跨度 ≥ 5 天，也严格用 20 天（满 20 天不转在用）
    voc_cand = words(initial(WORD))
    cand_res = count_active(
        voc_cand,
        picks(WORD, d1, d6),
        today=d6 + timedelta(days=20),
        min_days=2,
        cap=100,
        retire_days=20,
        active_retire_days=35,
    )
    assert cand_res.added == () and cand_res.waiting == ()

    # 退后短复工：老词在 D41 退出（last_exited=D41），D45 与 D47 复工重入（own_post 跨度=2 < 5），不得被退前 D1..D6 拖到 35 天
    d45, d47 = (
        retired.vocabulary.last_exited[WORD] + timedelta(days=4),
        retired.vocabulary.last_exited[WORD] + timedelta(days=6),
    )
    picks_re = [*picks_old, *picks(WORD, d45, d47)]
    reentered = count_active(
        retired.vocabulary,
        picks_re,
        today=d47 + timedelta(days=1),
        min_days=2,
        cap=100,
        retire_days=20,
        active_retire_days=35,
    )
    assert reentered.added == (WORD,)
    assert reentered.vocabulary.last_exited[WORD] == d6 + timedelta(days=35)
    re_retired = count_active(
        reentered.vocabulary,
        picks_re,
        today=d47 + timedelta(days=20),
        min_days=2,
        cap=100,
        retire_days=20,
        active_retire_days=35,
    )
    assert re_retired.exited == (WORD,)


def test_series_reader_pre_resolved_tombstone_does_not_pollute_own_direct_days_on_next_generation(
    tmp_path: Path,
) -> None:
    """Carbon-05 P0-1 端到端：SeriesReader 预换算已删子词为父词后，第 N+1 代经 raw_kind_token 仍能区分墓碑与自身直选，
    既不令 BUG-27 在第 N+1 代复发，也不让死子词墓碑把父词短跨度伪造成 ≥5 天的 35 天老词。"""

    sh = ZoneInfo("Asia/Shanghai")
    locks = SQLiteLockStore(tmp_path / "locks.sqlite3")
    store = BehaviorKindStore(tmp_path / "kinds", lane=Lane.SESSION, lock_store=locks, lock_ttl_seconds=30)
    tree = BehaviorTree(tmp_path / "tree", lane=Lane.SESSION.value)
    writer = BehaviorDocumentWriter(tree, locks, clock=lambda: datetime(2026, 6, 1, 0, 0, tzinfo=sh))
    reader = SeriesReader(tree, name="gen", kinds=kind_resolution(store))
    counter = VocabularyCounter(store, store.config, zone=sh)

    base = store.read()
    parent_id = base.words[0].id
    old_child_id = base.next_id()
    d1 = date(2026, 4, 1)
    d15 = d1 + timedelta(days=14)
    d18 = d1 + timedelta(days=17)
    d19 = d1 + timedelta(days=18)

    def seed(voc: Vocabulary) -> Vocabulary:
        voc = voc.with_word(
            Word(
                old_child_id,
                2,
                "旧子词",
                parent_id,
                "旧子词定义",
                voc.get(parent_id).domain,
                WordOrigin.GROWN,
                created_at=datetime(2026, 4, 1, 9, tzinfo=sh),
                last_picked=datetime(2026, 4, 1, 9, tzinfo=sh),
            )
        )
        new_child_id = voc.next_id()
        return voc.with_word(
            Word(
                new_child_id,
                2,
                "新子词",
                parent_id,
                "新子词定义",
                voc.get(parent_id).domain,
                WordOrigin.GROWN,
                created_at=datetime(2026, 4, 18, 9, tzinfo=sh),
                last_picked=datetime(2026, 4, 19, 9, tzinfo=sh),
            )
        )

    seeded = store.update(seed)
    new_child_word = seeded.named("新子词")
    assert new_child_word is not None
    new_child_id = new_child_word.id

    def write_occ(on: date, token: ClassId, name: str) -> None:
        started = datetime(on.year, on.month, on.day, 10, 0, tzinfo=sh)
        writer.publish(
            BehaviorKind.OCCURRENCE,
            occurrence_payload(
                occurred_on=on,
                name=name,
                kind_token=str(token),
                started_at=started,
                last_observed_at=started + timedelta(minutes=10),
                onset_available_at=started + timedelta(seconds=2),
                basis=(),
                goal=None,
            ),
        )

    # 场景 1：纯借日父词 + 老子词 D1 墓碑在第 N+1 代（D22）不振荡
    write_occ(d1, old_child_id, "旧子词事件")
    write_occ(d18, new_child_id, "新子词事件一")
    write_occ(d19, new_child_id, "新子词事件二")

    d20, d21, d22 = d1 + timedelta(days=19), d1 + timedelta(days=20), d1 + timedelta(days=21)
    assert counter.count(reader.read(cutoff=d20), d20).added == 2
    assert parent_id in store.read().active
    assert counter.count(reader.read(cutoff=d21), d21).deleted == 1  # old_child_id 被删
    assert parent_id in store.read().active

    # 第 N+1 代（D22）：SeriesReader 已把 D1 记录的 kind_token 预换算成 parent_id，但 raw_kind_token 保留 old_child_id
    series_d22 = reader.read(cutoff=d22)
    (d1_rec,) = [rec for rec in series_d22.records if rec.day == d1]
    assert d1_rec.kind_token == str(parent_id) and d1_rec.raw_kind_token == str(old_child_id)
    assert counter.count(series_d22, d22).exited == 0
    assert parent_id in store.read().active

    # 场景 2：父词在 D15 仅有 1 次自身直选（own_post=[D15]，span=0 < 5），D1 墓碑绝不能把它伪造成 span=14 的 35 天老词
    write_occ(d15, parent_id, "父词单次直选")
    d35 = d15 + timedelta(days=20)
    assert counter.count(reader.read(cutoff=d35), d35).exited == 1
    assert parent_id not in store.read().active


def test_count_active_uses_explicit_zone_for_last_picked_and_created_at() -> None:
    """显式 zone：2026-04-13 20:00 UTC 在上海本地日为 2026-04-14，按 20 天淘汰应于 05-04（而非 05-03）删除。"""

    sh = ZoneInfo("Asia/Shanghai")
    utc_moment = datetime(2026, 4, 13, 20, 0, tzinfo=UTC)
    word = Word(
        CHILD, 2, "跨零点词", PARENT, "测试", "测试", WordOrigin.GROWN, created_at=utc_moment, last_picked=utc_moment
    )
    voc = words(initial(PARENT), word)

    stay = count_active(voc, (), today=date(2026, 5, 3), min_days=2, cap=100, retire_days=20, zone=sh)
    assert stay.deleted == () and CHILD in stay.vocabulary
    gone = count_active(voc, (), today=date(2026, 5, 4), min_days=2, cap=100, retire_days=20, zone=sh)
    assert gone.deleted == (CHILD,) and CHILD not in gone.vocabulary
