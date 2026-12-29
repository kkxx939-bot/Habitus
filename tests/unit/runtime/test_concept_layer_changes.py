from __future__ import annotations

import shutil
from datetime import date, datetime, time
from pathlib import Path

import pytest

from habitus.config import ConfigError, HabitusConfig
from habitus.runtime.generation_summary import scene_summary
from habitus.runtime.model_queue_state import CATEGORIES, ModelQueueState
from habitus.scene.concepts.store import ConceptStore
from tests.unit.runtime.concept_layer_site import (
    CLASSES,
    CST,
    EXPENSE,
    LEGACY,
    RUN,
    SUBJECT,
    example_mapping,
    generate,
    scene_run,
)
from tests.unit.scene.fixtures import Site, publish

WEDNESDAY = date(2026, 4, 22)
GENERATION_DAY = date(2026, 4, 23)


def at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=CST)


def scene_root(tmp_path: Path) -> Path:
    return tmp_path / "data" / "scene"


def leave_pending(tmp_path: Path, name: str) -> None:
    target = scene_root(tmp_path) / "concepts-pending"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(LEGACY / "concepts" / f"{name}.md", target / f"{name}.md")


def a_wednesday(tmp_path: Path) -> Site:
    site = Site(tmp_path, now=at(GENERATION_DAY, 1))
    publish(site.behavior_tree, WEDNESDAY, "晨跑", 6, 10, kind=RUN, lasts_minutes=40)
    publish(site.behavior_tree, WEDNESDAY, "补记一笔支出", 21, 28, kind=EXPENSE)
    return site


def test_d1_c1_after_a_generation_the_concept_set_is_only_class_concepts(tmp_path: Path) -> None:
    site = a_wednesday(tmp_path)
    leave_pending(tmp_path, "居住空间场景")
    run = scene_run(tmp_path, site)
    generate(run, GENERATION_DAY, at(GENERATION_DAY, 1))
    concepts = run.concepts.read_all()
    assert {identity for identity in concepts if concepts.base_for(identity) == identity} == set(CLASSES)
    assert set(concepts) == set(CLASSES)


def test_d9_a_generation_does_not_merge_pending_concepts(tmp_path: Path) -> None:
    site = a_wednesday(tmp_path)
    leave_pending(tmp_path, "居住空间场景")
    run = scene_run(tmp_path, site)
    report = generate(run, GENERATION_DAY, at(GENERATION_DAY, 1))
    assert "居住空间场景" not in run.concepts.read_all()
    assert not any("待生效" in signal for signal in report.signals)


def test_d9_the_generation_report_has_no_merged_concepts(tmp_path: Path) -> None:
    site = a_wednesday(tmp_path)
    leave_pending(tmp_path, "居住空间场景")
    run = scene_run(tmp_path, site)
    report = generate(run, GENERATION_DAY, at(GENERATION_DAY, 1))
    assert "merged_concepts" not in scene_summary(report)


def test_d9_a_generation_does_not_write_rhythms(tmp_path: Path) -> None:
    site = a_wednesday(tmp_path)
    run = scene_run(tmp_path, site)
    generate(run, GENERATION_DAY, at(GENERATION_DAY, 1))
    assert not (scene_root(tmp_path) / "generation" / "rhythms").exists()


@pytest.mark.parametrize("category", ["concepts", "mapping"])
def test_d5_c6_the_model_queue_has_no_concepts_or_mapping_category(category: str) -> None:
    assert category not in CATEGORIES
    assert category not in ModelQueueState().owed_now()


@pytest.mark.parametrize(
    ("scene", "field"),
    [
        ({"mapping_margin_slots": 2}, "mapping_margin_slots"),
        ({"baseline_slack_slots": 3}, "baseline_slack_slots"),
    ],
)
def test_d5_the_retired_scene_settings_are_refused_by_the_config(
    tmp_path: Path, scene: dict[str, object], field: str
) -> None:
    payload = example_mapping(tmp_path)
    payload["behavior"] = {"primary_subject": SUBJECT}
    payload["scene"] = {"enabled": True, **scene}
    with pytest.raises(ConfigError, match=field):
        HabitusConfig.from_mapping(payload)


LEGACY_CONCEPTS = (
    "晨跑训练",
    "晚间生活缴费",
    "补记支出",
    "食品采购",
    "连续运动打卡",
    "前日已跑步",
    "居住空间场景",
)


@pytest.mark.parametrize("name", LEGACY_CONCEPTS)
def test_d10_an_old_shaped_concept_file_is_refused_naming_the_file(tmp_path: Path, name: str) -> None:
    store = ConceptStore(tmp_path / "scene")
    store.initialize()
    shutil.copyfile(LEGACY / "concepts" / f"{name}.md", store.directory / f"{name}.md")
    with pytest.raises(ValueError, match=name):
        store.read(name)


def test_d10_c5_reading_a_concept_set_holding_the_morning_run_refinement_fails_naming_it(tmp_path: Path) -> None:
    store = ConceptStore(tmp_path / "scene")
    store.initialize()
    shutil.copyfile(LEGACY / "concepts" / "晨跑训练.md", store.directory / "晨跑训练.md")
    with pytest.raises(ValueError, match="晨跑训练"):
        store.read_all()

