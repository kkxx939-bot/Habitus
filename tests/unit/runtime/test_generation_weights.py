"""换代里的"算权重表""关系卡片"两步：排在语义树之后、习惯卡片之前；尽力而为、不挡后面；序列为空时两步都不跑；语义树没交出
概念集时权重表降级、卡片跳过；权重表没成卡片跳过、盘上原有的卡片不动；关系卡片目录里有子目录、不认识的文件时这一步
照常做完、那两样不动。"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from habitus.behavior.kinds.ids import ClassId, Lane
from habitus.behavior.kinds.model import Vocabulary, Word
from habitus.conditions import LocalCalendar
from habitus.infrastructure.store.filesystem.owner_access import restrict_file_to_owner
from habitus.runtime.foresight_feedback import FEEDBACK_SCHEMA, FeedbackLog
from habitus.runtime.foresight_said import SaidLine, SaidLog
from habitus.runtime.generation_result import (
    DEGRADED,
    DONE,
    GATE,
    HABITS,
    MARK,
    NO_MATERIALS,
    RELATION_CARDS,
    SCENE,
    SKIPPED,
    WEIGHTS,
)
from habitus.runtime.generation_weights import LaneWeights, parents_of
from habitus.runtime.relation_cards import RelationCards
from habitus.runtime.said_days import read_feedback, read_said
from habitus.scene.concepts.model import ConceptDefinition, ConceptOrigin, ConceptRole, ConceptSet, ConceptSource
from habitus.scene.weights import WeightsConfig
from habitus.scene.weights.store import WeightStore
from habitus.series import EventSeries
from tests.platform_helpers import deny_all_access
from tests.unit.runtime.test_generation import TODAY, assembled, generate, outcomes
from tests.unit.runtime.test_scene_step import CLASSES, NOW, STEP_DAY, publish_step_day
from tests.unit.temporal.fixtures import at, record, series

if TYPE_CHECKING:
    from habitus.runtime.generation_weights import WeightsRun

CONFIG = WeightsConfig(
    merge_window_seconds=2700,
    gap_bands=(1, 8, 17, 33),
    learn_reminded=True,
)
YESTERDAY = TODAY - timedelta(days=1)
DAY1 = date(2026, 3, 2)


def parts(tmp_path: Path) -> dict[str, object]:
    return {
        "weights": LaneWeights(WeightStore(tmp_path / "scene", lane="session", fallback_generations=2), CONFIG),
        "relation_cards": RelationCards(
            tmp_path / "habitus", lane="session", max_children=100, max_bytes=64_000, signals=5, min_segments=1
        ),
    }


def vocabulary() -> Vocabulary:
    words = tuple(
        Word(ClassId.parse(word_id), 1, name, None, definition, "测试")
        for word_id, (name, definition) in CLASSES.items()
    )
    return Vocabulary(Lane.SESSION, words, {word.id: YESTERDAY for word in words}, revision=1, exited={})


def wired(tmp_path: Path, **options):  # type: ignore[no-untyped-def]
    site, run = assembled(tmp_path, **parts(tmp_path), **options)
    run.vocabulary.store = type("Store", (), {"read": lambda self: vocabulary()})()  # type: ignore[attr-defined]
    return site, run


def cards_dir(tmp_path: Path) -> Path:
    return tmp_path / "habitus" / "relations" / "session"


def test_the_two_steps_run_after_the_scene_and_before_the_habit_cards(tmp_path: Path) -> None:
    site, run = wired(tmp_path)
    publish_step_day(site)
    result = generate(run)
    names = [item.step for item in result.steps]
    # 两步之间夹着提醒表（裁定 128）
    assert names[names.index(SCENE) + 1 : names.index(SCENE) + 4] == [WEIGHTS, GATE, RELATION_CARDS]
    assert names[-2:] == [HABITS, MARK]
    assert outcomes(result)[WEIGHTS] == DONE and outcomes(result)[RELATION_CARDS] == DONE
    table = run.weights.store.read(YESTERDAY)  # type: ignore[union-attr]
    assert table.through == YESTERDAY and table.lane == "session" and table.words
    assert sorted(path.stem for path in cards_dir(tmp_path).iterdir()) == sorted(
        word for word, entry in table.words.items() if entry.natural_count >= 1
    )
    assert run.marks.read(TODAY).steps[WEIGHTS]["outcome"] == DONE  # type: ignore[union-attr]


def test_an_empty_series_runs_neither_step(tmp_path: Path) -> None:
    _site, run = wired(tmp_path)
    result = generate(run)
    assert result.complete
    assert not {WEIGHTS, RELATION_CARDS} & {item.step for item in result.steps}
    assert not (tmp_path / "scene" / "weights").exists()


def test_without_a_concept_set_from_the_scene_the_table_degrades_and_the_cards_are_skipped(tmp_path: Path) -> None:
    site, run = wired(tmp_path)
    publish_step_day(site)

    async def broken(**_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    run.scene.generate = broken  # type: ignore[method-assign]
    result = generate(run)
    assert outcomes(result)[SCENE] == DEGRADED
    weights, cards = result.step(WEIGHTS), result.step(RELATION_CARDS)
    assert weights is not None and weights.outcome == DEGRADED and weights.reason == NO_MATERIALS
    assert cards is not None and cards.outcome == SKIPPED
    assert result.complete
    assert HABITS in outcomes(result) and outcomes(result)[MARK] == DONE  # 后面的步照常进行


def test_a_failing_table_skips_the_cards_and_leaves_the_old_ones_alone(tmp_path: Path) -> None:
    site, run = wired(tmp_path)
    publish_step_day(site)
    old = cards_dir(tmp_path) / "s-k0001.md"
    old.parent.mkdir(parents=True)
    old.write_text("上一代的卡片", encoding="utf-8")

    def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("disk")

    run.weights.refresh = broken  # type: ignore[method-assign, union-attr]
    result = generate(run)
    weights, cards = result.step(WEIGHTS), result.step(RELATION_CARDS)
    assert weights is not None and weights.outcome == DEGRADED and "权重表出错" in (weights.reason or "")
    assert cards is not None and cards.outcome == SKIPPED
    assert result.complete
    assert old.read_text(encoding="utf-8") == "上一代的卡片"


def test_a_card_subdirectory_and_a_stranger_file_are_left_alone(tmp_path: Path) -> None:
    site, run = wired(tmp_path)
    publish_step_day(site)
    leftover = cards_dir(tmp_path) / "s-k0043"
    leftover.mkdir(parents=True)
    (leftover / "s-k0046--早上.md").write_text("一个子目录", encoding="utf-8")
    stranger = cards_dir(tmp_path) / "notes.txt"
    stranger.write_text("不认识的文件", encoding="utf-8")
    note = cards_dir(tmp_path) / "notes.md"
    note.write_text("不是词的编号的 Markdown", encoding="utf-8")
    other_lane = cards_dir(tmp_path) / "p-k0001.md"
    other_lane.write_text("另一支的编号", encoding="utf-8")
    result = generate(run)
    cards = result.step(RELATION_CARDS)
    assert cards is not None and cards.outcome == DONE
    assert outcomes(result)[WEIGHTS] == DONE and run.weights.store.days() == (YESTERDAY,)  # type: ignore[union-attr]
    assert result.complete and outcomes(result)[MARK] == DONE
    assert (leftover / "s-k0046--早上.md").read_text(encoding="utf-8") == "一个子目录"  # 不读、不删、不报
    assert stranger.read_text(encoding="utf-8") == "不认识的文件"
    assert note.read_text(encoding="utf-8") == "不是词的编号的 Markdown"
    assert other_lane.read_text(encoding="utf-8") == "另一支的编号"


def test_a_spoiled_card_stops_the_card_step_before_any_card_is_rewritten(tmp_path: Path) -> None:
    """一张要改写的旧卡片坏了：这一步降级，别的卡片一张都不动（不留下一半新一半旧）。"""

    site, run = wired(tmp_path)
    publish_step_day(site)
    generate(run)
    cards = sorted(cards_dir(tmp_path).iterdir())
    assert len(cards) >= 2
    before = {path.name: path.read_text(encoding="utf-8") for path in cards}
    spoiled = cards[-1]
    spoiled.write_text(before[spoiled.name].replace("自己做过", "做过了"), encoding="utf-8", newline="\n")
    # 第二天再做一代：这一代的数和上一代不同，卡片本该都改写
    publish_step_day(site, STEP_DAY + timedelta(days=1))
    later = NOW + timedelta(days=1)
    run.clock = lambda: later
    result = generate(run)
    step = result.step(RELATION_CARDS)
    assert step is not None and step.outcome == DEGRADED and result.complete
    assert {path.name: path.read_text(encoding="utf-8") for path in cards[:-1]} == {
        name: text for name, text in before.items() if name != spoiled.name
    }


# ── 接了"说了"的流水（裁定 130）：按序列里有记录的日子逐天读，标出被提醒才做的 ─────────────────────


def _day(number: int) -> date:
    return DAY1 + timedelta(days=number - 1)


def _history(last: int) -> EventSeries:
    """第 1 天到第 ``last`` 天，每天 8:00 看邮件、10:00 写周报（各 10 分钟）。"""

    records = []
    for number in range(1, last + 1):
        records += [record(at(_day(number), 8), "mail"), record(at(_day(number), 10), "weekly")]
    return series(records, cutoff=_day(last + 1))


def _said(log: SaidLog, number: int, reached: tuple[int, int], claimed: tuple[int, int], word: str = "weekly") -> None:
    day = _day(number)
    log.append(SaidLine(f"session.{day:%Y%m%d}.{word}.1", word, day, at(day, *reached), at(day, *claimed)))


def _lane_weights(tmp_path: Path, said: SaidLog | None) -> LaneWeights:
    store = WeightStore(tmp_path / "scene" / "session", lane="session", fallback_generations=2)
    return LaneWeights(store, CONFIG, said=said)


def _refresh(lane: LaneWeights, last: int = 3) -> WeightsRun:
    return lane.refresh(_history(last), ConceptSet(()), LocalCalendar(), through=_day(last))


def _said_log(tmp_path: Path) -> SaidLog:
    return SaidLog(tmp_path / "foresight" / "session", lane="session")


def test_a_said_line_taken_before_he_starts_takes_one_off_the_natural_count(tmp_path: Path) -> None:
    """第 3 天写周报 9:00 到线、9:30 被取走、10:00 他去写：这一次被提醒才做，"自然做过几次"从 3 变 2；第 2 天那条 10:00 才
    被取走（他已经开口去做了）不标。报告多两个数：标了几次、读不出的行数。"""

    log = _said_log(tmp_path)
    _said(log, 3, (9, 0), (9, 30))
    _said(log, 2, (9, 0), (10, 0))
    run = _refresh(_lane_weights(tmp_path, log))
    assert run.table.words["weekly"].natural_count == 2 and run.table.words["mail"].natural_count == 3
    assert run.report() == {"reminded": 1, "said": {"unreadable": 0, "failed_days": 0}}
    assert _lane_weights(tmp_path, log).store.read(_day(3)) == run.table  # 写盘的就是这一张
    plain = _refresh(_lane_weights(tmp_path / "plain", None))
    assert plain.table.words["weekly"].natural_count == 3
    assert {
        word: replace(entry, natural_count=0, survival=(), survival_repeat=())
        for word, entry in plain.table.words.items()
    } == {
        word: replace(entry, natural_count=0, survival=(), survival_repeat=())
        for word, entry in run.table.words.items()
    }  # 开关开着：CCD 权重与在场计数一致，仅自然次数与自然生存曲线剔除被提醒项


def test_without_a_said_log_or_without_files_it_is_as_if_nothing_was_said(tmp_path: Path) -> None:
    unwired = _refresh(_lane_weights(tmp_path / "a", None))
    no_files = _refresh(_lane_weights(tmp_path / "b", _said_log(tmp_path / "b")))
    assert unwired.table == no_files.table and unwired.table.words["weekly"].natural_count == 3
    assert unwired.report() == {}  # 没接流水：报告不多键
    assert no_files.report() == {"reminded": 0, "said": {"unreadable": 0, "failed_days": 0}}
    assert not (tmp_path / "b" / "foresight").exists()  # 读没有的文件不建目录


@pytest.mark.parametrize("spoil", ["no permission", "directory", "dangling link"])
def test_an_unreadable_day_file_counts_as_nothing_said_and_the_table_is_still_written(
    tmp_path: Path, spoil: str
) -> None:
    """第 3 天的流水读不了（没有读权限 / 目录 / 悬空链接，不是"没有"）：那一天按没有算（没有读权限那份里记着第 3 天
    9:30 取走，那次不标），报告计 1 天，表照训照写；第 2 天读得出的照读、9:30 取走、10:00 去写的那次照标（裁定 130）。"""

    log = _said_log(tmp_path)
    _said(log, 2, (9, 0), (9, 30))
    locked: Path | None = None
    if spoil == "no permission":
        _said(log, 3, (9, 0), (9, 30))
        locked = log.path(_day(3))
        deny_all_access(locked)
    elif spoil == "directory":
        log.path(_day(3)).mkdir()
    else:
        log.path(_day(3)).symlink_to(tmp_path / "nowhere.jsonl")
    try:
        lane = _lane_weights(tmp_path, log)
        run = _refresh(lane)
        assert run.table.words["weekly"].natural_count == 2  # 只有第 2 天那次被标
        assert run.report() == {"reminded": 1, "said": {"unreadable": 0, "failed_days": 1}}
        assert lane.store.read(_day(3)) == run.table
    finally:
        if locked is not None:
            restrict_file_to_owner(locked)


def test_unreadable_lines_are_counted_and_the_rest_still_marks(tmp_path: Path) -> None:
    log = _said_log(tmp_path)
    _said(log, 3, (9, 0), (9, 30))
    with log.path(_day(3)).open("a", encoding="utf-8") as handle:
        handle.write("{坏的一行\n")
    with log.path(_day(1)).open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    run = _refresh(_lane_weights(tmp_path, log))
    assert run.table.words["weekly"].natural_count == 2
    assert run.report() == {"reminded": 1, "said": {"unreadable": 2, "failed_days": 0}}


def test_only_the_days_the_series_has_are_read(tmp_path: Path) -> None:
    """序列里只有第 1–3 天：第 5 天的流水不读（它是个目录也不出错、它的坏行不计数）。"""

    log = _said_log(tmp_path)
    _said(log, 3, (9, 0), (9, 30))
    log.path(_day(5)).mkdir()
    run = _refresh(_lane_weights(tmp_path, log))
    assert run.report() == {"reminded": 1, "said": {"unreadable": 0, "failed_days": 0}}


# ── BUG-17 ①：parents_of 覆盖未在用/候选下级 ──────────────────────────


def _concept(name: str, classes: tuple[str, ...], title: str, *, retired: bool = False) -> ConceptDefinition:
    return ConceptDefinition(
        name=name,
        definition=title,
        role=ConceptRole.BEHAVIOR,
        source=ConceptSource(ConceptOrigin.VOCABULARY),
        created_at=NOW,
        classes=classes,
        lane="session",
        title=title,
        retired=retired,
    )


def test_parents_of_includes_inactive_and_candidate_children_without_own_concepts() -> None:
    """BUG-17 ①：``parents_of`` 遍历每个概念的全部 ``classes``，含还没有自己概念的未在用/候选下级，
    且过滤停用上级、结果去重且顺序确定（与裁定 105 及 ``daytime_gate._governed_parents`` 同口径）。"""

    concepts = ConceptSet(
        (
            _concept("s-k0001", ("s-k0001", "s-k0002", "s-k0003", "s-k0099", "s-k0100"), "写作"),
            _concept("s-k0002", ("s-k0002", "s-k0099"), "写周报"),
            _concept("s-k0003", ("s-k0003", "s-k0100"), "已停用中间上级", retired=True),
            _concept("s-k0004", ("s-k0004", "s-k0101"), "已停用根上级", retired=True),
        )
    )
    found = parents_of(concepts)
    assert found["s-k0002"] == ("s-k0001",)
    assert found["s-k0003"] == ("s-k0001",)
    assert found["s-k0099"] == ("s-k0001", "s-k0002")  # 无自身概念的候选下级，归入两层在用上级
    assert found["s-k0100"] == ("s-k0001",)  # 停用上级 s-k0003 不计入，在用祖父 s-k0001 保留
    assert "s-k0101" not in found  # 仅挂在停用概念下：无在用上级
    assert "s-k0001" not in found and "s-k0004" not in found


# ── P7a：FeedbackLog 只读关联与 LaneWeights 自然率保护 ────────────────


def _feedback_row(
    request_id: str,
    day: date,
    *,
    polarity: str,
    source: str,
    occurred: tuple[int, int],
    event_id: str | None = None,
    event: str = "responded",
    lane: str = "session",
) -> dict[str, object]:
    stamp = at(day, *occurred).isoformat()
    return {
        "schema": FEEDBACK_SCHEMA,
        "event_id": event_id or f"{request_id}:{source}:{polarity}:{occurred[0]:02d}{occurred[1]:02d}",
        "event": event,
        "request_id": request_id,
        "lane": lane,
        "day": day.isoformat(),
        "word": "weekly",
        "occurred_at": stamp,
        "observed_at": stamp,
        "host": "h1",
        "session": "s1",
        "polarity": polarity,
        "source": source,
        "turn_key": None,
        "call_id": None,
        "question_index": None,
    }


def test_lane_weights_returns_rejected_or_already_done_occurrence_to_natural_count(tmp_path: Path) -> None:
    """P7a 经 ``FeedbackLog``：第 3 天「负」、第 2 天「已做」均不标 ``reminded``（保留 natural_count=3）；
    第 1 天「正」照旧标 ``reminded=True``。"""

    said = _said_log(tmp_path)
    fb = FeedbackLog(said.root, lane="session")
    for num in (1, 2, 3):
        _said(said, num, (9, 0), (9, 10))
    fb.append_missing(
        [
            _feedback_row(
                f"session.{_day(1):%Y%m%d}.weekly.1", _day(1), polarity="正", source="option", occurred=(9, 15)
            ),
            _feedback_row(
                f"session.{_day(2):%Y%m%d}.weekly.1", _day(2), polarity="已做", source="option", occurred=(9, 15)
            ),
            _feedback_row(
                f"session.{_day(3):%Y%m%d}.weekly.1", _day(3), polarity="负", source="option", occurred=(9, 15)
            ),
        ]
    )
    store = WeightStore(tmp_path / "scene" / "session", lane="session", fallback_generations=2)
    run = _refresh(LaneWeights(store, CONFIG, said=said, feedback=fb))
    assert run.table.words["weekly"].natural_count == 2  # 仅第 1 天算被提醒，第 2/3 天还给自然率
    assert run.report() == {"reminded": 1, "said": {"unreadable": 0, "failed_days": 0}}


def test_read_feedback_safely_degrades_on_corrupt_lines_and_io_errors(tmp_path: Path) -> None:
    """坏行、非 ``responded`` 事件、无时区时间戳、重复 ``event_id`` 与目录/读盘错误均安全降级。"""

    said = _said_log(tmp_path)
    fb = FeedbackLog(said.root, lane="session")
    _said(said, 2, (9, 0), (9, 10))
    _said(said, 3, (9, 0), (9, 10))
    rid2 = f"session.{_day(2):%Y%m%d}.weekly.1"
    fb.append_missing(
        [
            _feedback_row(rid2, _day(2), polarity="负", source="option", occurred=(9, 15), event_id="ev-1"),
            _feedback_row(
                rid2, _day(2), polarity="正", source="option", occurred=(9, 12), event="asked", event_id="ev-ask"
            ),
        ]
    )
    # 注入坏 JSON、重复 event_id、无时区 occurred_at、非法 polarity
    with fb.path(_day(2)).open("a", encoding="utf-8") as handle:
        handle.write("{坏行\n")
        handle.write(
            '{"schema":"habitus.reminder_event/v1","event_id":"ev-1","event":"responded","request_id":"'
            + rid2
            + '","lane":"session","day":"'
            + _day(2).isoformat()
            + '","occurred_at":"2026-03-03T09:15:00+08:00","polarity":"负","source":"option"}\n'
        )
        handle.write(
            '{"schema":"habitus.reminder_event/v1","event_id":"ev-naive","event":"responded","request_id":"'
            + rid2
            + '","lane":"session","day":"'
            + _day(2).isoformat()
            + '","occurred_at":"2026-03-03T09:15:00","polarity":"正","source":"option"}\n'
        )
    fb.path(_day(3)).mkdir(parents=True, exist_ok=True)  # 第 3 天目录代替文件：读盘失败安全降级

    loaded = read_feedback(fb, [_day(2), _day(3)])
    assert list(loaded) == [_day(2)]
    assert len(loaded[_day(2)][rid2]) == 1 and loaded[_day(2)][rid2][0].polarity == "负"

    days = read_said(said, [_day(2), _day(3)], feedback=fb)
    assert len(days.feedback_of(_day(2))["weekly"][0]) == 1
    assert days.feedback_of(_day(3))["weekly"] == [()]


def test_lane_weights_masks_already_done_segment_weight_answer_to_unknown(tmp_path: Path) -> None:
    """P7a 训练侧闭环：第 2 天用户点「已做」且全天未线上做 ``weekly``，该段 ``weight_answer`` 屏蔽为 ``UNKNOWN``
    （不作为假负例拉低权重、不计入 ``presence``），且不影响第 1 天自然发生的计数。"""

    said = _said_log(tmp_path)
    fb = FeedbackLog(said.root, lane="session")
    # 构造两天序列：第 1 天 09:00 做 weekly（建立第一次自然发生），第 2 天只做 other（weekly 第 1 段未发生）
    event_series = series(
        [
            record(at(_day(1), 9, 0), "weekly"),
            record(at(_day(2), 8, 30), "other"),
        ],
        cutoff=_day(3),
    )
    _said(said, 2, (8, 35), (8, 40))
    rid = f"session.{_day(2):%Y%m%d}.weekly.1"
    fb.append_missing([_feedback_row(rid, _day(2), polarity="已做", source="option", occurred=(8, 45))])

    store_day1 = WeightStore(tmp_path / "scene_day1" / "session", lane="session", fallback_generations=2)
    run_day1 = LaneWeights(store_day1, CONFIG).refresh(
        series([record(at(_day(1), 9, 0), "weekly")], cutoff=_day(2)),
        ConceptSet(()),
        LocalCalendar(),
        through=_day(1),
    )
    store_no_fb = WeightStore(tmp_path / "scene_no_fb" / "session", lane="session", fallback_generations=2)
    run_no_fb = LaneWeights(store_no_fb, CONFIG, said=said).refresh(
        event_series, ConceptSet(()), LocalCalendar(), through=_day(2)
    )
    store_with_fb = WeightStore(tmp_path / "scene_with_fb" / "session", lane="session", fallback_generations=2)
    run_with_fb = LaneWeights(store_with_fb, CONFIG, said=said, feedback=fb).refresh(
        event_series, ConceptSet(()), LocalCalendar(), through=_day(2)
    )

    # 无反馈时：第 2 天段 1 以 NOT_DONE 参与训练，bias 更低且 presence 含 ("今天做过", "other")
    assert run_no_fb.table.words["weekly"].bias < run_day1.table.words["weekly"].bias
    assert ("今天做过", "other") in run_no_fb.table.words["weekly"].presence
    # 有「已做」反馈时：第 2 天段 1 屏蔽为 UNKNOWN，权重与 presence 均与仅训第 1 天完全一致
    assert run_with_fb.table.words["weekly"].natural_count == 1
    assert run_with_fb.table.words["weekly"].bias == run_day1.table.words["weekly"].bias
    assert dict(run_with_fb.table.words["weekly"].presence) == dict(run_day1.table.words["weekly"].presence)
    assert ("今天做过", "other") not in run_with_fb.table.words["weekly"].presence


def test_lane_weights_bounds_series_and_said_to_through_and_hardens_feedback_reader(tmp_path: Path) -> None:
    """回归 Carbon Bug 3 + Helium Bugs 7/10：
    1. ``refresh(..., through=d1)`` 收到延伸至 ``d2`` 的长序列时，截断至 ``<= d1``，绝不跨午夜泄漏 ``d2`` 记录或流水计数；
    2. 反馈悬空符号链接报 ``feedback_failed``（而非当成空文件），缺失 ``event_id`` 的重复行自动去重。"""

    d1, d2 = _day(1), _day(2)
    r_d1 = [record(at(d1, 23, 30), "s-k0002", minutes=5), record(at(d1, 23, 50), "s-k0001", minutes=5)]
    r_d2 = [record(at(d2, 0, 5), "s-k0002", minutes=35), record(at(d2, 10, 0), "s-k0001", minutes=5)]
    concepts = ConceptSet((_concept("s-k0001", ("s-k0001", "s-k0002"), "父"), _concept("s-k0002", ("s-k0002",), "子")))
    said = _said_log(tmp_path)
    said.append(SaidLine("req-p", "s-k0001", d1, at(d1, 23, 40), at(d1, 23, 41)))
    cfg = replace(CONFIG, learn_reminded=False)
    early = LaneWeights(WeightStore(tmp_path / "s1", lane="session", fallback_generations=2), cfg, said=said).refresh(
        series(r_d1, cutoff=d2), concepts, LocalCalendar(), through=d1
    )
    full = LaneWeights(WeightStore(tmp_path / "s2", lane="session", fallback_generations=2), cfg, said=said).refresh(
        series(r_d1 + r_d2, cutoff=_day(3)), concepts, LocalCalendar(), through=d1
    )
    assert early.reminded == full.reminded == 1
    assert early.table.words["s-k0001"].natural_count == full.table.words["s-k0001"].natural_count == 0

    # 反馈悬空链接 + 缺 event_id 去重
    fb = FeedbackLog(said.root, lane="session")
    fb.directory.mkdir(parents=True, exist_ok=True)
    fb.path(d1).symlink_to(tmp_path / "missing_feedback.jsonl")
    said.append(SaidLine("req-d2", "s-k0001", d2, at(d2, 9, 0), at(d2, 9, 5)))
    anon = (
        '{"schema":"habitus.reminder_event/v1","event":"responded","request_id":"req-d2",'
        f'"lane":"session","day":"{d2.isoformat()}","occurred_at":"{at(d2, 9, 10).isoformat()}",'
        '"polarity":"负","source":"option"}\n'
    )
    fb.path(d2).write_text(anon + anon, encoding="utf-8")
    loaded = read_said(said, [d1, d2], feedback=fb)
    assert d1 in loaded.feedback_failed
    assert len(loaded.feedback_of(d2)["s-k0001"][0]) == 1

