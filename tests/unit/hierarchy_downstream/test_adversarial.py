from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pytest

from habitus.scene.concepts.store import ConceptStoreError
from tests.unit.hierarchy_downstream.site import QUERY, WEEKLY, WRITE_DOC, World, at

DAY = date(2026, 4, 13)
GENERATION_DAY = date(2026, 4, 14)


def _concept_world(tmp_path: Path) -> World:
    world = World(tmp_path)
    world.use(WRITE_DOC, WEEKLY, QUERY)
    world.record(WEEKLY, at(DAY, 10))
    world.record(QUERY, at(DAY, 11))
    world.generate(GENERATION_DAY)
    return world


def _rewrite_classes(world: World, identity: str, classes: list[str]) -> Path:
    path = world.config.scene_root / "session" / "concepts" / f"{identity}.md"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"^类：.*$", "类：" + " / ".join(classes), text, count=1, flags=re.MULTILINE)
    text = re.sub(r'"classes":\[[^\]]*\]', '"classes":' + json.dumps(classes, separators=(",", ":")), text, count=1)
    path.write_text(text, encoding="utf-8", newline="")
    return path


def test_a_concept_file_whose_first_class_is_not_itself_is_refused_naming_it(tmp_path: Path) -> None:
    world = _concept_world(tmp_path)
    original = world.scene.concepts.read(WRITE_DOC).classes
    _rewrite_classes(world, WRITE_DOC, [WEEKLY, WRITE_DOC, *original[2:]])
    with pytest.raises(ConceptStoreError, match=rf"concept record '{WRITE_DOC}' is corrupt.*own class id") as raised:
        world.scene.concepts.read_all()
    print(raised.value)


def test_a_concept_managing_a_class_of_another_lane_is_refused_naming_it(tmp_path: Path) -> None:
    world = _concept_world(tmp_path)
    original = world.scene.concepts.read(WEEKLY).classes
    _rewrite_classes(world, WEEKLY, [*original, "p-k0001"])
    with pytest.raises(ConceptStoreError, match=rf"concept record '{WEEKLY}' is corrupt.*another lane") as raised:
        world.scene.concepts.read_all()
    print(raised.value)


def test_two_unrelated_concepts_managing_the_same_class_are_refused_naming_both(tmp_path: Path) -> None:
    world = _concept_world(tmp_path)
    original = world.scene.concepts.read(QUERY).classes
    _rewrite_classes(world, QUERY, [*original, WEEKLY])
    with pytest.raises(ConceptStoreError, match="neither is above the other") as raised:
        world.scene.concepts.read_all()
    message = str(raised.value)
    print(message)
    assert QUERY in message and WEEKLY in message
    assert WRITE_DOC in message
