"""丙一"应当变"的记账一段（预期表 D1 与场景 C5、C9；共享说明 3.1、3.2）：一个在用节点的概念管自己与全部活着的下级；复现按直接
记录算（裁定 105）；下级增减改上级概念管的编号。C1–C4、C6–C8（时间线上的记号与关系键）随关系检验删了（预测重做片 2b）。

走换代的语义树一步（组合根装的 ``build_scene_step``，``site.World.generate``：同步词表 → 复现），看它写下的概念集与交出来的
复现。
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from habitus.runtime.scene_step import SceneMaterials, SceneStepReport
from tests.unit.hierarchy_downstream.site import WEEKLY, WRITE_DOC, World, at

DAY = date(2026, 4, 13)
GENERATION_DAY = DAY + timedelta(days=1)


def _materials(report: SceneStepReport) -> SceneMaterials:
    materials = report.materials
    assert materials is not None
    return materials


# ── D1：在用节点一个概念，管的编号 = 自己 + 全部活着的下级，第一个是自己 ─────────────


def test_d1_a_concept_in_use_manages_itself_and_every_live_descendant_itself_first(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.use(WRITE_DOC, WEEKLY)
    grown = world.grow(WEEKLY, "写需求书")  # 第 3 层候选：写文档的下级的下级
    world.record(WRITE_DOC, at(DAY, 9))
    world.generate(GENERATION_DAY)
    concepts = world.scene.concepts.read_all()
    doc = concepts[WRITE_DOC]
    assert doc.classes[0] == WRITE_DOC
    assert set(doc.classes) == {WRITE_DOC} | world.descendants(WRITE_DOC)
    assert grown in doc.classes and len(doc.classes) == len(set(doc.classes))
    assert concepts[WEEKLY].classes == (WEEKLY, grown)
    assert concepts.base_for(WRITE_DOC) == WRITE_DOC  # 身份仍是节点自己的编号


# ── C5：复现按直接记录算；只有下级的日子当截尾（不自然发生）的一天 ─────────────────────


def test_c5_the_recurrence_of_a_parent_censors_the_days_with_only_its_descendants(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.use(WRITE_DOC)
    grown = world.grow(WEEKLY, "写需求书")
    world.record(WRITE_DOC, at(date(2026, 4, 1), 10))
    world.record(WEEKLY, at(date(2026, 4, 3), 10))
    world.record(grown, at(date(2026, 4, 6), 10))
    report = world.generate(date(2026, 4, 8))
    recurrence = _materials(report).recurrences[WRITE_DOC]
    assert [(item.day, item.natural) for item in recurrence.days] == [
        (date(2026, 4, 1), 1),
        (date(2026, 4, 3), 0),
        (date(2026, 4, 6), 0),
    ]
    assert [item.censored for item in recurrence.intervals] == [True, True]


# ── C9：下级增减改上级概念管的编号，身份不变 ─────────────────────────────────────


def test_c9_a_new_candidate_under_the_child_adds_one_id_to_both_concepts_on_the_next_sync(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.use(WRITE_DOC, WEEKLY)
    world.record(WEEKLY, at(DAY, 10))
    world.generate(GENERATION_DAY)
    before = world.scene.concepts.read_all()
    grown = world.grow(WEEKLY, "写需求书")
    world.generate(GENERATION_DAY + timedelta(days=1))
    after = world.scene.concepts.read_all()
    for identity in (WRITE_DOC, WEEKLY):
        assert after[identity].name == before[identity].name
        assert after[identity].classes[0] == before[identity].classes[0] == identity
        assert sorted(after[identity].classes) == sorted((*before[identity].classes, grown))
