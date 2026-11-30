"""概念层只留词表节点（2026-11-14；日历情境预测重做片 2b 删掉）的特征测试：钉住改动前后都应当不变的行为（预期表 S2、C1）。

只通过会留下来的接口断言：概念的身份、显示名、判据、lane、停用。
"""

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
#: 在用的词（裁定 101 起语义树只拿在用的词，没有停用的类）。
CLASSES = (
    CatalogWord(RUN, "跑步", "户外或跑步机上跑步", "session"),
    CatalogWord(DIARY, "写日记", "写当天的日记", "session"),
    CatalogWord(MINUTES, "写会议纪要", "整理会议的纪要", "session"),
    CatalogWord(WEEKLY, "写周报", "写这一周的工作周报", "session"),
    CatalogWord("p-k0007", "开车", "驾驶汽车", "physical"),
)


def synced() -> ConceptSet:
    """空概念集按 ``CLASSES`` 同步一次后的概念集。"""

    plan = plan_sync(ConceptSet(()), CatalogWords(1, CLASSES), now=NOW)
    return ConceptSet(plan.write)


# ── S2：每个词表类一个行为概念 ────────────────────────────────────────────────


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
    assert concepts.class_label(MINUTES) == "写会议纪要"


def test_s2_a_renamed_word_rewrites_its_concept_under_the_same_identity() -> None:
    concepts = synced()
    changed = tuple(
        CatalogWord(item.id, "长跑", "跑十公里以上", item.lane) if item.id == RUN else item for item in CLASSES
    )
    plan = plan_sync(concepts, CatalogWords(2, changed), now=NOW + timedelta(days=1))
    rewritten = {item.name: item for item in plan.write}
    assert set(rewritten) == {RUN}
    assert (rewritten[RUN].label, rewritten[RUN].definition, rewritten[RUN].retired) == ("长跑", "跑十公里以上", False)
    # 没变的词不再写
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


# ── C1：一个在用的词同步出恰好一个概念 ──────────────────────────────────────


def test_c1_one_class_syncs_to_exactly_one_concept() -> None:
    """预期表 C1：词表只有在用的 ``s-k0023``（跑步）——同步之后概念集恰好是它一个（日历不再长概念）。"""

    run_only = CatalogWords(1, (CatalogWord(RUN, "跑步", "户外或跑步机上跑步", "session"),))
    concepts = ConceptSet(plan_sync(ConceptSet(()), run_only, now=NOW).write)
    assert concepts.behaviors() == (RUN,)
    assert concepts.base_for(RUN) == RUN
    assert len(concepts) == 1
