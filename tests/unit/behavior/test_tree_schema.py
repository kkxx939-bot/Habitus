from __future__ import annotations

from datetime import UTC, timedelta, timezone
from pathlib import Path

import pytest

from habitus.behavior import (
    BehaviorAddress,
    BehaviorDirectory,
    BehaviorDocumentCodec,
    BehaviorDocumentIntegrityError,
    BehaviorFieldRole,
    BehaviorKind,
    BehaviorSchemaError,
    BehaviorSchemaRegistry,
    BehaviorURI,
    BehaviorURIError,
)
from habitus.infrastructure.tree.metadata import DocumentMetadata
from tests.unit.behavior.tree_payloads import (
    DAY,
    OBS_A,
    action_segment_payload,
    gap_payload,
    local,
    occurrence_payload,
)

REGISTRY = BehaviorSchemaRegistry.load_default()
CODEC = BehaviorDocumentCodec(REGISTRY)
NOW = local(23, 0).astimezone(UTC)


def test_tree_has_exactly_two_kinds_and_flat_prefixes() -> None:
    assert [kind.value for kind in BehaviorKind] == ["occurrence", "gap"]
    assert [BehaviorDirectory.occurrences().identity_parts, BehaviorDirectory.gaps().identity_parts] == [
        ("occurrences",),
        ("gaps",),
    ]


def test_occurrence_address_uri_roundtrip_preserves_offset() -> None:
    address = BehaviorAddress.occurrence(DAY, "洗了手", local(19, 30, 18))
    uri = BehaviorURI.from_address(address, "session")
    assert uri.segments[:5] == ("occurrences", "session", "2026", "08", "16")
    assert uri.lane == "session"
    assert "+0800" in uri.segments[-1]
    parsed = BehaviorURI.parse(str(uri))
    restored = parsed.to_address()
    assert restored == address
    assert restored.started_at.utcoffset() == timedelta(hours=8)


def test_gap_address_uses_gap_kind_as_leaf_name() -> None:
    address = BehaviorAddress.gap(DAY, "没读懂", local(20, 10))
    uri = BehaviorURI.from_address(address, "session")
    assert uri.segments[:2] == ("gaps", "session")
    assert uri.segments[-1].startswith("没读懂--")
    assert BehaviorURI.parse(str(uri)).to_address() == address


def test_address_rejects_mismatched_local_day() -> None:
    with pytest.raises(ValueError, match="local started_at date"):
        BehaviorAddress.occurrence(DAY, "起夜", local(0, 30) - timedelta(days=1))


def test_old_tree_paths_no_longer_parse() -> None:
    with pytest.raises(BehaviorURIError):
        BehaviorURI("habitus://behaviors/events/2026/08/16")
    with pytest.raises(BehaviorURIError):
        BehaviorURI("habitus://episodes/2026/08/16")


def test_directory_factories_map_to_new_prefixes() -> None:
    assert BehaviorDirectory.occurrences(2026, 8, 16).identity_parts == (
        "occurrences",
        "2026",
        "08",
        "16",
    )
    assert BehaviorDirectory.gaps().identity_parts == ("gaps",)


def test_occurrence_schema_declares_all_faces() -> None:
    schema = REGISTRY.get(BehaviorKind.OCCURRENCE)
    names = {role: [f.name for f in schema.fields if f.role is role] for role in BehaviorFieldRole}
    assert names[BehaviorFieldRole.ADDRESS] == ["occurred_on", "name", "started_at"]
    assert names[BehaviorFieldRole.NUMERIC] == [
        "kind_token",
        "status",
        "status_basis",
        "last_observed_at",
        "onset_available_at",
        "reminded",
    ]
    assert set(names[BehaviorFieldRole.SEMANTIC]) == {
        "goal",
        "summary",
        "subjects",
        "place",
        "original_name",
        "basis",
        "prompted_by",
    }
    assert set(names[BehaviorFieldRole.SYSTEM]) == {"chain_digest", "fusion_version", "reduction_version"}


def test_prompted_by_is_optional_known_values_only_and_agrees_with_reminded() -> None:
    base = occurrence_payload()
    assert "prompted_by" not in base
    REGISTRY.validate(BehaviorKind.OCCURRENCE, base)
    REGISTRY.validate(BehaviorKind.OCCURRENCE, {**base, "prompted_by": "host_agent"})
    REGISTRY.validate(BehaviorKind.OCCURRENCE, {**base, "reminded": True, "prompted_by": "system"})
    REGISTRY.validate(BehaviorKind.OCCURRENCE, {**base, "prompted_by": None})
    for bad in (
        {**base, "prompted_by": "朋友"},
        {**base, "prompted_by": "system"},
        {**base, "reminded": True, "prompted_by": "self"},
    ):
        with pytest.raises(BehaviorSchemaError):
            REGISTRY.validate(BehaviorKind.OCCURRENCE, bad)
    with_field = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, {**base, "prompted_by": "host_agent"})
    assert "宿主助手先通知了他" in with_field and "发起" not in REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, base)
    for field in REGISTRY.get(BehaviorKind.OCCURRENCE).fields:
        if field.name == "prompted_by":
            assert field.required is False


def test_validate_accepts_canonical_and_action_segment_payloads() -> None:
    REGISTRY.validate(BehaviorKind.OCCURRENCE, occurrence_payload())
    REGISTRY.validate(BehaviorKind.OCCURRENCE, action_segment_payload())
    REGISTRY.validate(BehaviorKind.GAP, gap_payload())


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"status": "failed"}, "status"),
        ({"status_basis": "corrected"}, "status_basis"),
        ({"subjects": ()}, "at least one subject"),
        ({"original_name": "洗了手"}, "must differ"),
        ({"last_observed_at": local(19, 0)}, "cannot precede"),
        ({"started_at": local(19, 30, 18).astimezone(UTC)}, "non-zero local"),
        ({"onset_available_at": local(19, 0)}, "cannot precede"),
        ({"chain_digest": "not-a-digest"}, "SHA-256"),
    ],
)
def test_occurrence_cross_field_rules(overrides: dict, match: str) -> None:
    with pytest.raises(BehaviorSchemaError, match=match):
        REGISTRY.validate(BehaviorKind.OCCURRENCE, occurrence_payload(**overrides))


def test_gap_rules_and_provenance() -> None:
    REGISTRY.validate(BehaviorKind.GAP, gap_payload(ended_at=local(20, 10)))
    with pytest.raises(BehaviorSchemaError, match="must not end before"):
        REGISTRY.validate(BehaviorKind.GAP, gap_payload(ended_at=local(20, 9)))
    with pytest.raises(BehaviorSchemaError, match="unreadable gap"):
        REGISTRY.validate(BehaviorKind.GAP, gap_payload(chain_digest=None))
    REGISTRY.validate(BehaviorKind.GAP, gap_payload(gap_kind="未观测", chain_digest=None))
    stray = occurrence_payload()
    steps = list(stray["basis"])
    steps[0] = {**steps[0], "observation_ids": ("f" * 64,)}
    with pytest.raises(BehaviorSchemaError, match="unsupported keys"):
        REGISTRY.validate(BehaviorKind.OCCURRENCE, {**stray, "basis": tuple(steps)})


def test_unknown_and_missing_fields_are_rejected() -> None:
    with pytest.raises(BehaviorSchemaError, match="unknown fields"):
        REGISTRY.validate(BehaviorKind.OCCURRENCE, occurrence_payload(confidence=0.9))
    incomplete = occurrence_payload()
    incomplete.pop("kind_token")
    with pytest.raises(BehaviorSchemaError, match="missing required field"):
        REGISTRY.validate(BehaviorKind.OCCURRENCE, incomplete)


def test_codec_roundtrip_preserves_local_offsets() -> None:
    metadata = DocumentMetadata.initial(NOW)
    document = CODEC.build(BehaviorKind.OCCURRENCE, occurrence_payload(), metadata=metadata)
    assert document.fields["started_at"] == "2026-08-16T19:30:18.000000+08:00"
    assert document.fields["onset_available_at"] == "2026-08-16T19:30:20.000000+08:00"
    assert document.fields["basis"][0]["available_at"] == "2026-08-16T19:30:20.000000+08:00"
    raw = CODEC.encode(document)
    restored = CODEC.decode(raw, expected_address=document.address)
    assert restored == document
    assert CODEC.encode(restored) == raw


@pytest.mark.parametrize("bad", ["true", '"1"', "1.0", "null"])
def test_codec_decode_rejects_a_non_integer_revision(bad: str) -> None:
    document = CODEC.build(
        BehaviorKind.OCCURRENCE, occurrence_payload(), metadata=DocumentMetadata.initial(NOW)
    )
    raw = CODEC.encode(document)
    assert raw.count('"revision": 1,') == 1
    tampered = raw.replace('"revision": 1,', f'"revision": {bad},')
    with pytest.raises(BehaviorDocumentIntegrityError, match="do not satisfy their Schema") as caught:
        CODEC.decode(tampered, expected_address=document.address)
    assert "revision must be a positive integer" in str(caught.value.__cause__)


@pytest.mark.parametrize("bad", ['"true"', "1", "null"])
def test_schema_loader_rejects_a_non_boolean_required(bad: str) -> None:
    from importlib.resources import files

    from habitus.behavior.schema.loader import load_schema

    source = files("habitus.behavior.schema.definitions").joinpath("gaps.yaml").read_text(encoding="utf-8")
    assert "required: true" in source
    with pytest.raises(BehaviorSchemaError, match="field required must be boolean"):
        load_schema(source.replace("required: true", f"required: {bad}", 1), "gaps.yaml")


def _expected_render_fragments(field, payload) -> list[str]:
    from habitus.behavior.schema.model import BehaviorFieldType as T

    if not field.required and field.name not in payload:
        return []
    value = payload[field.name]
    if field.field_type in (T.STRING, T.OPTIONAL_STRING, T.GAP_KIND):
        return [value] if value is not None else []
    if field.field_type is T.DATE:
        return [value.isoformat()]
    if field.field_type is T.DATETIME:
        return [value.isoformat(timespec="seconds")]
    if field.field_type is T.STRING_LIST:
        return list(value)
    if field.field_type is T.OCCURRENCE_STATUS:
        from habitus.behavior.schema.renderers import _STATUS_TEXT

        return [_STATUS_TEXT[value]]
    if field.field_type is T.STATUS_BASIS:
        from habitus.behavior.schema.renderers import _BASIS_TEXT

        return [_BASIS_TEXT[value]]
    if field.field_type is T.KIND_TOKEN:
        return []
    if field.field_type is T.BASIS_LIST:
        fragments: list[str] = []
        for step in value:
            fragments.append(step["semantics"])
            fragments.append(step["started_at"].strftime("%H:%M:%S"))
            fragments.append(step["available_at"].strftime("%H:%M:%S"))
        return fragments
    if field.field_type is T.BOOLEAN:
        return []
    raise AssertionError(f"渲染守卫未登记的字段类型: {field.field_type}")


@pytest.mark.parametrize(
    ("kind", "payload_factory"),
    [
        (BehaviorKind.OCCURRENCE, occurrence_payload),
        (BehaviorKind.GAP, gap_payload),
    ],
)
def test_render_covers_every_non_system_field(kind, payload_factory) -> None:
    payload = payload_factory()
    body = REGISTRY.render_markdown(kind, payload)
    schema = REGISTRY.get(kind)
    for field in schema.fields:
        if field.role is BehaviorFieldRole.SYSTEM:
            continue
        for fragment in _expected_render_fragments(field, payload):
            assert fragment in body, f"渲染缺失字段 {field.name} 的内容: {fragment}"


def test_the_class_id_stays_out_of_the_body() -> None:
    first = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, occurrence_payload(kind_token="s-k0001"))
    moved = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, occurrence_payload(kind_token="s-k0002"))
    assert first == moved and "s-k0001" not in first


def test_the_kind_token_must_be_a_class_id_or_a_marker() -> None:
    for token in ("s-k0001", "p-k0003", "s-待定", "s-非事件"):
        REGISTRY.validate(BehaviorKind.OCCURRENCE, occurrence_payload(kind_token=token))
    with pytest.raises(BehaviorSchemaError, match="class id or a marker"):
        REGISTRY.validate(BehaviorKind.OCCURRENCE, occurrence_payload(kind_token="洗手"))
    for token in ("s-k0000", "s-k00007", "s-k007"):
        with pytest.raises(BehaviorSchemaError, match="class id or a marker"):
            REGISTRY.validate(BehaviorKind.OCCURRENCE, occurrence_payload(kind_token=token))


def test_render_boolean_fields_change_the_body() -> None:
    plain = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, occurrence_payload(reminded=False))
    flagged = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, occurrence_payload(reminded=True))
    assert plain != flagged
    assert "此前被提醒过" in flagged and "此前被提醒过" not in plain
    assert "completed" not in flagged


def test_render_excludes_system_provenance() -> None:
    payload = occurrence_payload()
    body = REGISTRY.render_markdown(BehaviorKind.OCCURRENCE, payload)
    assert OBS_A not in body
    assert payload["fusion_version"] not in body


def test_gap_render_is_honest_about_both_kinds() -> None:
    unreadable = REGISTRY.render_markdown(BehaviorKind.GAP, gap_payload())
    assert "没能读懂" in unreadable
    uncovered = REGISTRY.render_markdown(
        BehaviorKind.GAP,
        gap_payload(gap_kind="未观测", chain_digest=None),
    )
    assert "不知道发生了什么" in uncovered


def test_identity_roundtrip_with_separator_in_name_and_negative_offset() -> None:
    from datetime import datetime, timedelta

    tricky = BehaviorAddress.occurrence(DAY, "热身--拉伸", local(19, 30, 18))
    restored = BehaviorURI.parse(str(BehaviorURI.from_address(tricky, "session"))).to_address()
    assert restored == tricky
    assert restored.name == "热身--拉伸"

    caracas = timezone(timedelta(hours=-4, minutes=-30))
    started = datetime(2026, 8, 16, 22, 30, tzinfo=caracas)
    negative = BehaviorAddress.occurrence(started.date(), "洗手", started)
    uri = BehaviorURI.from_address(negative, "session")
    assert "-0430" in uri.segments[-1]
    parsed = BehaviorURI.parse(str(uri)).to_address()
    assert parsed == negative
    assert parsed.started_at.utcoffset() == timedelta(hours=-4, minutes=-30)


def test_the_vocabulary_is_not_a_node_of_the_tree() -> None:
    with pytest.raises(BehaviorURIError):
        BehaviorURI("habitus://kinds.md")
    with pytest.raises(BehaviorURIError):
        BehaviorURI("habitus://occurrences/session/2026/08/16/kinds.md")


def test_a_behavior_uri_names_its_lane_and_rejects_unknown_ones() -> None:
    address = BehaviorAddress.occurrence(DAY, "洗了手", local(19, 30, 18))
    session = BehaviorURI.from_address(address, "session")
    physical = BehaviorURI.from_address(address, "physical")
    assert session != physical and session.to_address() == physical.to_address()
    assert str(physical).startswith("habitus://occurrences/physical/2026/08/16/")
    with pytest.raises(BehaviorURIError):
        BehaviorURI.from_address(address, "elsewhere")
    with pytest.raises(BehaviorURIError):
        BehaviorURI("habitus://occurrences/2026/08/16")


def test_pagination_cursor_order_matches_enumeration_order(tmp_path) -> None:
    from datetime import datetime as _dt
    from datetime import timedelta as _td
    from datetime import timezone as _tz

    from habitus.behavior import BehaviorTree
    from habitus.behavior.tree.writer import BehaviorDocumentWriter
    from tests.lock_store import ProcessLocalLockStore

    cst = _tz(_td(hours=8))
    tree = BehaviorTree(tmp_path / "behavior-tree", lane="session")
    writer = BehaviorDocumentWriter(tree, ProcessLocalLockStore(), clock=lambda: local(23, 0))
    for name, started in (
        ("x", _dt(2026, 8, 16, 1, 1, 1, tzinfo=cst)),
        ("x--20260816a", _dt(2026, 8, 16, 2, 2, 2, tzinfo=cst)),
    ):
        writer.publish(
            BehaviorKind.OCCURRENCE,
            occurrence_payload(
                name=name,
                kind_token="s-k0001",
                started_at=started,
                last_observed_at=started + _td(minutes=1),
                onset_available_at=started + _td(seconds=2),
                basis=(),
                goal=None,
                summary=name,
            ),
        )
    full = tree.list_addresses(BehaviorKind.OCCURRENCE)
    paged = []
    cursor = None
    while True:
        page = tree.list_addresses(BehaviorKind.OCCURRENCE, limit=1, after=cursor)
        if not page:
            break
        paged.extend(page)
        cursor = page[-1]
    assert [a.identity_name for a in paged] == [a.identity_name for a in full]
    assert len(paged) == 2


def test_paging_resumes_from_the_cursor_day_instead_of_walking_from_the_start(tmp_path) -> None:
    from datetime import date as _date
    from datetime import datetime as _dt
    from datetime import timedelta as _td
    from datetime import timezone as _tz

    from habitus.behavior import BehaviorTree
    from habitus.behavior.tree.writer import BehaviorDocumentWriter
    from tests.lock_store import ProcessLocalLockStore

    cst = _tz(_td(hours=8))
    tree = BehaviorTree(tmp_path / "behavior-tree", lane="session")
    writer = BehaviorDocumentWriter(tree, ProcessLocalLockStore(), clock=lambda: _dt(2027, 1, 5, 23, 0, tzinfo=cst))
    for index, day in enumerate((_date(2026, 11, 30), _date(2026, 12, 1), _date(2027, 1, 2))):
        for minute in (1, 2):
            started = _dt(day.year, day.month, day.day, 9, minute, tzinfo=cst)
            writer.publish(
                BehaviorKind.OCCURRENCE,
                occurrence_payload(
                    occurred_on=day,
                    name=f"事{index}{minute}",
                    kind_token="s-k0001",
                    started_at=started,
                    last_observed_at=started + _td(minutes=1),
                    onset_available_at=started + _td(seconds=2),
                    basis=(),
                    goal=None,
                    summary="一件事",
                ),
            )
    full = tree.list_addresses(BehaviorKind.OCCURRENCE)
    paged, cursor = [], None
    while page := tree.list_addresses(BehaviorKind.OCCURRENCE, limit=1, after=cursor):
        paged.extend(page)
        cursor = page[-1]
    assert paged == list(full) and len(full) == 6
    listed: list[str] = []
    original = tree._files.markdown_names

    def counting(directory):  # type: ignore[no-untyped-def]
        listed.append(Path(directory).as_posix())
        return original(directory)

    tree._files.markdown_names = counting  # type: ignore[method-assign]
    assert tree.list_addresses(BehaviorKind.OCCURRENCE, limit=10, after=full[-2]) == (full[-1],)
    assert listed and all("2027/01/02" in path for path in listed)
