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


def test_d1_a_concept_in_use_manages_itself_and_every_live_descendant_itself_first(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.use(WRITE_DOC, WEEKLY)
    grown = world.grow(WEEKLY, "写需求书")
    world.record(WRITE_DOC, at(DAY, 9))
    world.generate(GENERATION_DAY)
    concepts = world.scene.concepts.read_all()
    doc = concepts[WRITE_DOC]
    assert doc.classes[0] == WRITE_DOC
    assert set(doc.classes) == {WRITE_DOC} | world.descendants(WRITE_DOC)
    assert grown in doc.classes and len(doc.classes) == len(set(doc.classes))
    assert concepts[WEEKLY].classes == (WEEKLY, grown)
    assert concepts.base_for(WRITE_DOC) == WRITE_DOC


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
