from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from habitus.scene.concepts.catalog import CatalogWord, CatalogWords
from habitus.scene.concepts.model import ConceptSet
from habitus.scene.concepts.store import ConceptStore
from habitus.scene.concepts.sync import plan_sync

ZONE = ZoneInfo("Asia/Shanghai")
NOW = datetime(2026, 4, 28, 1, 0, tzinfo=ZONE)
RUN, DIARY, MINUTES, WEEKLY = "s-k0023", "s-k0031", "s-k0040", "s-k0041"
CLASSES = (
    CatalogWord(RUN, "跑步", "户外或跑步机上跑步", "session"),
    CatalogWord(DIARY, "写日记", "写当天的日记", "session"),
    CatalogWord(MINUTES, "写会议纪要", "整理会议的纪要", "session"),
    CatalogWord(WEEKLY, "写周报", "写这一周的工作周报", "session"),
    CatalogWord("p-k0007", "开车", "驾驶汽车", "physical"),
)


def synced() -> ConceptSet:
    plan = plan_sync(ConceptSet(()), CatalogWords(1, CLASSES), now=NOW)
    return ConceptSet(plan.write)


def test_s2_sync_writes_one_behaviour_concept_per_class_with_identity_label_criterion_and_lane() -> None:
    concepts = synced()
    behaviours = {identity: concepts[identity] for identity in concepts.behaviors()}
    assert set(behaviours) == {item.id for item in CLASSES}
    for item in CLASSES:
        concept = behaviours[item.id]
        assert concept.name == item.id
        assert concept.label == item.name
        assert concept.definition == item.definition
        assert concept.lane == item.lane
        assert not concept.retired
        assert concepts.base_for(item.id) == item.id


def test_s2_a_renamed_word_rewrites_its_concept_under_the_same_identity() -> None:
    concepts = synced()
    changed = tuple(
        CatalogWord(item.id, "长跑", "跑十公里以上", item.lane) if item.id == RUN else item for item in CLASSES
    )
    plan = plan_sync(concepts, CatalogWords(2, changed), now=NOW + timedelta(days=1))
    rewritten = {item.name: item for item in plan.write}
    assert set(rewritten) == {RUN}
    assert (rewritten[RUN].label, rewritten[RUN].definition, rewritten[RUN].retired) == ("长跑", "跑十公里以上", False)
    assert plan_sync(ConceptSet((*concepts.values(),)), CatalogWords(1, CLASSES), now=NOW).write == ()


def test_s2_behaviour_concepts_survive_a_store_round_trip(tmp_path: Path) -> None:
    store = ConceptStore(tmp_path / "scene")
    store.initialize()
    for definition in synced().values():
        store.write(definition)
    read = store.read_all()
    assert sorted(read.behaviors()) == sorted(item.id for item in CLASSES)
    assert {(read[i].label, read[i].definition, read[i].lane, read[i].retired) for i in read.behaviors()} == {
        (item.name, item.definition, item.lane, False) for item in CLASSES
    }


def test_c1_one_class_syncs_to_exactly_one_concept() -> None:
    run_only = CatalogWords(1, (CatalogWord(RUN, "跑步", "户外或跑步机上跑步", "session"),))
    concepts = ConceptSet(plan_sync(ConceptSet(()), run_only, now=NOW).write)
    assert concepts.behaviors() == (RUN,)
    assert concepts.base_for(RUN) == RUN
    assert len(concepts) == 1
