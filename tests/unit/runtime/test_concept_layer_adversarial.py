from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import pytest

from habitus.foundation.integrity import canonical_json
from habitus.scene.concepts.store import ConceptStore
from tests.unit.runtime.concept_layer_site import CST, EXPENSE, LEGACY, RUN, generate, scene_run
from tests.unit.scene.fixtures import Site, publish

WEDNESDAY = date(2026, 4, 22)
GENERATION_DAY = date(2026, 4, 23)
CONCEPT_MARKER = "\n<!-- HABITUS_CONCEPT\n"
FOOTER = "\n-->\n"


def at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=CST)


def sealed_wednesday(tmp_path: Path) -> Path:
    site = Site(tmp_path, now=at(GENERATION_DAY, 1))
    publish(site.behavior_tree, WEDNESDAY, "晨跑", 6, 10, kind=RUN, lasts_minutes=40)
    publish(site.behavior_tree, WEDNESDAY, "补记一笔支出", 21, 28, kind=EXPENSE)
    run = scene_run(tmp_path, site)
    generate(run, GENERATION_DAY, at(GENERATION_DAY, 1))
    return tmp_path / "data" / "scene" / "session"


def edit_footer(path: Path, marker: str, edit: Callable[[dict[str, Any]], None]) -> None:
    text = path.read_text(encoding="utf-8")
    index = text.rfind(marker)
    payload = json.loads(text[index + len(marker) : -len(FOOTER)])
    edit(payload)
    path.write_text(text[: index + len(marker)] + canonical_json(payload) + FOOTER, encoding="utf-8", newline="\n")


def concept_path(scene: Path, identity: str) -> Path:
    return scene / "concepts" / f"{identity}.md"


def refused_concept(scene: Path, identity: str) -> None:
    store = ConceptStore(scene)
    with pytest.raises(ValueError, match=re.escape(identity)):
        store.read(identity)
    with pytest.raises(ValueError, match=re.escape(identity)):
        store.read_all()


def test_a_fresh_concept_directory_reads_back(tmp_path: Path) -> None:
    scene = sealed_wednesday(tmp_path)
    concepts = ConceptStore(scene).read_all()
    assert RUN in concepts and "周三" not in concepts


def test_a_truncated_concept_file_is_refused(tmp_path: Path) -> None:
    scene = sealed_wednesday(tmp_path)
    path = concept_path(scene, RUN)
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: len(text) // 2], encoding="utf-8")
    refused_concept(scene, RUN)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("colour", "红"),
        ("kind", "basic"),
        ("kind", None),
        ("rule", None),
        ("rule", {"field": "started_at", "after": "05:45", "before": "07:45"}),
        ("grades", []),
        ("grades", [{"name": "大额", "at_least": 100}]),
        ("baseline_keys", ["amount"]),
        ("baseline_keys", []),
        ("context", "occurrence"),
        ("situation", None),
        ("situation", {"value": "日历.周几", "values": ["周三"]}),
    ],
)
def test_a_behaviour_concept_with_one_extra_old_or_unknown_field_is_refused(
    tmp_path: Path, key: str, value: object
) -> None:
    scene = sealed_wednesday(tmp_path)
    edit_footer(concept_path(scene, RUN), CONCEPT_MARKER, lambda payload: payload.__setitem__(key, value))
    refused_concept(scene, RUN)


@pytest.mark.parametrize("role", ["state", "object", "derived", "situation", "day_type", "Behavior"])
def test_a_concept_with_an_unknown_role_is_refused(tmp_path: Path, role: str) -> None:
    scene = sealed_wednesday(tmp_path)
    edit_footer(concept_path(scene, RUN), CONCEPT_MARKER, lambda payload: payload.__setitem__("role", role))
    refused_concept(scene, RUN)


def test_a_real_old_calendar_situation_file_is_refused(tmp_path: Path) -> None:
    scene = sealed_wednesday(tmp_path)
    shutil.copyfile(LEGACY / "concepts" / "周三.md", concept_path(scene, "周三"))
    refused_concept(scene, "周三")


def test_a_second_behaviour_concept_for_the_same_class_is_refused(tmp_path: Path) -> None:
    scene = sealed_wednesday(tmp_path)
    second = scene / "concepts" / "跑步训练.md"
    shutil.copyfile(concept_path(scene, RUN), second)
    edit_footer(second, CONCEPT_MARKER, lambda payload: payload.__setitem__("name", "跑步训练"))
    store = ConceptStore(scene)
    with pytest.raises(ValueError, match="跑步训练"):
        store.read_all()


def test_a_copy_of_a_behaviour_concept_under_another_leaf_is_refused(tmp_path: Path) -> None:
    scene = sealed_wednesday(tmp_path)
    shutil.copyfile(concept_path(scene, RUN), scene / "concepts" / "跑步训练.md")
    with pytest.raises(ValueError, match="跑步训练"):
        ConceptStore(scene).read_all()


def test_a_concept_leaf_that_is_not_the_canonical_identity_is_refused(tmp_path: Path) -> None:
    scene = sealed_wednesday(tmp_path)
    folder = scene / "concepts"
    text = concept_path(scene, RUN).read_bytes()
    for entry in folder.iterdir():
        if entry.name.endswith(".md"):
            entry.unlink()
    (folder / "S-K0023.md").write_bytes(text)
    with pytest.raises(ValueError, match="S-K0023"):
        ConceptStore(scene).read_all()


def test_d2_a_generation_from_an_empty_disk_leaves_no_pending_concepts_or_authoring_mark(tmp_path: Path) -> None:
    scene = sealed_wednesday(tmp_path)
    assert not (scene / "concepts-pending").exists()
    assert not (scene / "concepts" / ".authored.json").exists()
    assert not (scene / "generation" / "rhythms").exists()
