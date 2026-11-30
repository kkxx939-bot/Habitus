"""记内容的落盘契约：判断记录 v4、判断身份、行为树上的可选字段与正文（共享说明第 2 段表第 4–8 条、第 3 段"旧盘面"）。"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from habitus.behavior import BehaviorFieldRole, BehaviorKind, BehaviorSchemaError, BehaviorSchemaRegistry
from habitus.behavior.fusion import BehaviorJudgementStore, derive_judgements, judgement_payload
from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.fusion.judgement import BehaviorContent, BehaviorJudgementBatch
from habitus.behavior.reduction.record import parse_judgement_record
from habitus.behavior.schema.vocabulary import RAISED_BY
from tests.unit.behavior.judgement_builders import batch_from
from tests.unit.behavior.test_fusion_judgement_durability import (
    FRAGMENTS,
    JUDGED_AT,
    LANE_VERSION,
    PROMPT_VERSION,
    SOURCE_REFS,
    body,
    derived,
)
from tests.unit.behavior.tree_payloads import occurrence_payload

REGISTRY = BehaviorSchemaRegistry.load_default()
#: 改动前（97f72b9）在同一份输入上量出来的判断身份：没记（null）时必须一模一样。
IDENTITIES_BEFORE = [
    "c7ee9be0a4350dc5ee7a4875c82fceae548f709f625fe356241d6f5d7fd93bb5",
    "6acc33c8031c7ebaaaad33a3165d7dd10ba17f2c27881314f5e3d8e797c1af9c",
    "9c6c3f46b378dc27bc8b09958d049245a3a5c64ae3706793906e6aa6c323ae3a",
]
TWO = (
    BehaviorContent("客户的报价发过来了，周五前得回一下", "回复客户的报价邮件", "别人要他做", ("s-k0046",), "周五前"),
    BehaviorContent("今晚约了老张打球", "今晚和老张打球", "他自己要做", (), None),
)


def with_contents(contents: tuple[BehaviorContent, ...] | None) -> Any:
    batch = batch_from(body())
    first = batch.judgements[0]
    noted = BehaviorJudgementBatch(
        (replace(first, claim=replace(first.claim, contents=contents)), *batch.judgements[1:])
    )
    return derive_judgements(
        noted,
        FRAGMENTS,
        source_refs=SOURCE_REFS,
        judged_at=JUDGED_AT,
        fusion_version=LANE_VERSION,
        prompt_version=PROMPT_VERSION,
    )


# ── 判断身份（第 2 段表第 7 条）──────────────────────────────────────────────


def test_without_contents_the_identity_is_the_one_measured_before_the_change() -> None:
    assert [item.judgement_id for item in derived()] == IDENTITIES_BEFORE
    assert [item.judgement_id for item in with_contents(None)] == IDENTITIES_BEFORE


def test_contents_are_part_of_the_identity_and_empty_differs_from_missing() -> None:
    none, empty, two = (with_contents(value)[0].judgement_id for value in (None, (), TWO))
    assert len({none, empty, two}) == 3


def test_an_unreadable_judgement_cannot_carry_contents() -> None:
    from habitus.behavior.fusion.judgement import BehaviorClaim

    with pytest.raises(BehaviorFusionError):
        BehaviorClaim(behavior=None, goal=None, summary=None, basis=(), contents=())


# ── 判断记录 v4（第 2 段表第 6 条）──────────────────────────────────────────


def test_v4_with_contents_reads_back_the_same(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = BehaviorJudgementStore(tmp_path)
    judgement = with_contents(TWO)[0]
    store.put(judgement)
    (stored,) = store.list()
    assert stored["schema_version"] == "behavior_judgement_v4"
    assert stored["contents"] == [
        {
            "quote": "客户的报价发过来了，周五前得回一下",
            "text": "回复客户的报价邮件",
            "raised_by": "别人要他做",
            "words": ["s-k0046"],
            "deadline": "周五前",
        },
        {
            "quote": "今晚约了老张打球",
            "text": "今晚和老张打球",
            "raised_by": "他自己要做",
            "words": [],
            "deadline": None,
        },
    ]
    reopened = BehaviorJudgementStore(tmp_path)
    assert reopened.read(judgement.judgement_id) == stored
    parsed = parse_judgement_record(stored)
    assert parsed.contents is not None and [entry["quote"] for entry in parsed.contents] == [
        "客户的报价发过来了，周五前得回一下",
        "今晚约了老张打球",
    ]


def test_without_contents_the_record_only_gains_a_null_and_the_new_version(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = BehaviorJudgementStore(tmp_path)
    store.put(derived()[0])
    (path,) = tmp_path.rglob("*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["contents"] is None and record["schema_version"] == "behavior_judgement_v4"
    assert parse_judgement_record(record).contents is None


def test_a_v3_record_on_disk_is_refused_and_named_by_its_version(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = BehaviorJudgementStore(tmp_path)
    payload = judgement_payload(derived()[0])
    old = {key: value for key, value in payload.items() if key != "contents"}
    old["schema_version"] = "behavior_judgement_v3"
    target = store.judgement_root / f"{payload['judgement_id']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(
        (json.dumps(old, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    )
    with pytest.raises(BehaviorFusionError, match="behavior_judgement_v3") as raised:
        store.list()
    assert f"{payload['judgement_id']}.json" in str(raised.value)  # 点出是哪个文件，人照报错手工处理


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(lambda p: p.pop("contents"), "missing=\\['contents'\\]", id="missing-key"),
        pytest.param(lambda p: p.update(smuggled=1), "unknown=\\['smuggled'\\]", id="extra-key"),
        pytest.param(lambda p: p.update(contents="没有"), "contents", id="not-a-list"),
        pytest.param(lambda p: p.update(contents=[{"quote": "x"}]), "contents", id="missing-cells"),
        pytest.param(
            lambda p: p.update(
                contents=[{"quote": "x", "text": "y", "raised_by": "老板要他做", "words": [], "deadline": None}]
            ),
            "contents",
            id="raised-by-unknown",
        ),
        pytest.param(
            lambda p: p.update(
                contents=[{"quote": "x", "text": "y", "raised_by": "别人要他做", "words": ["s-续话"], "deadline": None}]
            ),
            "contents",
            id="word-is-a-marker",
        ),
        pytest.param(
            lambda p: p.update(
                contents=[{"quote": "", "text": "y", "raised_by": "别人要他做", "words": [], "deadline": None}]
            ),
            "contents",
            id="blank-quote",
        ),
    ],
)
def test_bad_contents_on_the_write_path_are_refused(tmp_path, change, message) -> None:  # type: ignore[no-untyped-def]
    store = BehaviorJudgementStore(tmp_path)
    payload = dict(judgement_payload(derived()[0]))
    change(payload)
    with pytest.raises(BehaviorFusionError, match=message):
        store.put_payload(payload)
    assert store.list() == ()


# ── 行为树上的可选字段（第 2 段表第 5 条）──────────────────────────────────


TREE_TWO = [
    {
        "quote": "客户的报价发过来了，周五前得回一下",
        "text": "回复客户的报价邮件",
        "raised_by": "别人要他做",
        "words": ["s-k0046"],
        "deadline": "周五前",
    },
    {"quote": "今晚约了老张打球", "text": "今晚和老张打球", "raised_by": "他自己要做", "words": [], "deadline": None},
]


def test_the_tree_field_is_optional_semantic_and_lists_the_two_kinds() -> None:
    (field,) = [item for item in REGISTRY.get(BehaviorKind.OCCURRENCE).fields if item.name == "contents"]
    assert field.required is False and field.role is BehaviorFieldRole.SEMANTIC
    assert RAISED_BY == ("别人要他做", "他自己要做")


def test_an_old_event_without_the_field_renders_exactly_as_before() -> None:
    base = occurrence_payload()
    assert "contents" not in base
    REGISTRY.validate(BehaviorKind.OCCURRENCE, base)
    before = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, base)
    assert "压在他身上" not in before


def test_the_field_renders_quote_sentence_kind_and_deadline_but_no_word_id() -> None:
    body = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, {**occurrence_payload(), "contents": TREE_TWO})
    for fragment in (
        "客户的报价发过来了，周五前得回一下",
        "回复客户的报价邮件",
        "别人要他做",
        "周五前",
        "今晚约了老张打球",
        "他自己要做",
    ):
        assert fragment in body
    assert "s-k0046" not in body
    empty = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, {**occurrence_payload(), "contents": []})
    without = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, occurrence_payload())
    assert empty != without  # 记了、这一轮没有，正文里也看得出


@pytest.mark.parametrize(
    "contents",
    [
        pytest.param("没有", id="not-a-list"),
        pytest.param(None, id="explicit-null"),
        pytest.param([{**TREE_TWO[0], "raised_by": "老板要他做"}], id="raised-by-unknown"),
        pytest.param([{**TREE_TWO[0], "words": ["s-续话"]}], id="word-is-a-marker"),
        pytest.param([{**TREE_TWO[0], "words": ["s-k0046", "s-k0046"]}], id="repeated-word"),
        pytest.param([{**TREE_TWO[0], "quote": "  "}], id="blank-quote"),
        pytest.param([{**TREE_TWO[0], "text": "回​复"}], id="zero-width"),
        pytest.param([{**TREE_TWO[0], "extra": 1}], id="extra-cell"),
        pytest.param([{key: value for key, value in TREE_TWO[0].items() if key != "deadline"}], id="missing-cell"),
    ],
)
def test_a_malformed_field_is_refused_by_the_tree(contents: object) -> None:
    with pytest.raises(BehaviorSchemaError):
        REGISTRY.validate(BehaviorKind.OCCURRENCE, {**occurrence_payload(), "contents": contents})
