from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.fusion import BehaviorJudgementStore, derive_judgements, judgement_payload
from habitus.behavior.fusion.errors import BehaviorFusionError
from habitus.behavior.fusion.judgement import BehaviorClaim
from habitus.behavior.fusion.lanes.session import SessionMessageRole
from habitus.behavior.fusion.lanes.session.model import decode_turn, encode_turn
from habitus.behavior.kinds.ids import ClassId, Lane
from habitus.behavior.kinds.model import BehaviorKindError
from habitus.behavior.kinds.store import STATE_FILENAME, BehaviorKindStore, BehaviorKindStoreError
from habitus.behavior.kinds.words import initial_words, parse_words
from habitus.behavior.model import BehaviorKind
from habitus.behavior.schema import fields as schema_fields
from habitus.behavior.schema.model import BehaviorFieldType
from habitus.behavior.tree import BehaviorTree
from habitus.behavior.tree.writer import BehaviorDocumentWriter
from habitus.behavior.uri import BehaviorURI
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.runtime.generation_report import GenerationReports
from habitus.runtime.generation_result import generation_attributes
from tests.lock_store import ProcessLocalLockStore
from tests.series_helpers import read_series
from tests.unit.behavior.judgement_builders import batch_from
from tests.unit.behavior.test_fusion_judgement_durability import FRAGMENTS, JUDGED_AT, LANE_VERSION, SOURCE_REFS, body
from tests.unit.behavior.test_fusion_judgement_durability import PROMPT_VERSION as JUDGEMENT_PROMPT_VERSION
from tests.unit.behavior.tree_payloads import occurrence_payload
from tests.unit.word_pick.site import CST, REPOSITORY_ROOT, Site, Word, at
from tests.unit.word_pick.test_in_use import D13, D14, D15, D16, D17, _cap_two, behaviours
from tests.unit.word_pick.test_physical_pick import delivery

WORDS_DIR = REPOSITORY_ROOT / "habitus" / "behavior" / "kinds" / "words"
PICK_NAME = "behavior_word_pick"


@pytest.fixture
def site(tmp_path: Path):  # type: ignore[no-untyped-def]
    built = Site(tmp_path)
    yield built
    built.close()


def test_c18_the_generation_reports_how_many_qualified_words_wait_behind_the_cap(tmp_path: Path) -> None:
    site = Site(tmp_path / "site", edit=_cap_two)
    try:
        site.record("conv-a", at(D13, 9), "帮我写一篇投稿论文", Word("s-k0006"))
        site.record("conv-a", at(D14, 9), "论文再写一节", Word("s-k0006"))
        site.record("conv-b", at(D13, 10), "帮我写一份调研报告", Word("s-k0005"))
        site.record("conv-b", at(D15, 10), "再写一份测试报告", Word("s-k0005"))
        site.record("conv-c", at(D14, 11), "把这个季度的工作写个总结", Word("s-k0003"))
        site.record("conv-c", at(D16, 11), "再写一个项目总结", Word("s-k0003"))

        result = site.generate(D17)
        assert set(behaviours(site)) == {"s-k0006", "s-k0005"}
        assert (result.active_words, result.waiting_words) == (2, 1)
        (counting,) = [step for step in result.steps if step.step == "active"]
        assert counting.report["waiting_words"] == 1 and counting.report["active_words"] == 2
        attributes = generation_attributes(result)
        assert (attributes["active_words"], attributes["waiting_words"]) == (2, 1)
        reports = GenerationReports(tmp_path / "reports", artifact_root=tmp_path)
        reports.write(result, now=datetime(2026, 4, 17, 6, tzinfo=UTC))
        written = reports.read(D17)
        assert written is not None
        inputs = written["inputs"]
        assert isinstance(inputs, dict) and inputs["waiting_words"] == 1
    finally:
        site.close()


def test_d3_one_session_turn_and_one_physical_record_are_each_one_word_pick_call(site: Site) -> None:
    site.router.picks.extend([Word("s-k0002"), Word("p-k0005")])
    site.consume(site.turn("conv-d3", at(D13, 9), "帮我写一份本周周报"))
    site.reduce()
    asyncio.run(site.runtime.deliver_physical(delivery("换衣服")))
    site.reduce(site.physical)
    picks = [call for call in site.router.calls if call.kind == "pick"]
    assert [call.name for call in picks] == [PICK_NAME, PICK_NAME]
    sources = [
        path
        for path in (REPOSITORY_ROOT / "habitus").rglob("*.py")
        if f'"{PICK_NAME}"' in path.read_text(encoding="utf-8")
    ]
    assert [path.relative_to(REPOSITORY_ROOT).as_posix() for path in sources] == [
        "habitus/behavior/kinds/pick/picker.py"
    ]


def _woken_turn(site: Site) -> Any:
    prompt, completion = SessionMessageRole.PROMPT, SessionMessageRole.COMPLETION
    _first, woken = site.turns(
        "conv-codec",
        [
            (0.0, prompt, "帮我在后台把全量测试跑一遍", False),
            (1.0, completion, "已经在后台跑了。", False),
            (5.0, prompt, "<task-notification>后台任务完成</task-notification>", False),
            (6.0, completion, "测试全部通过了。", False),
        ],
        at(D13, 15),
    )
    return woken


def test_the_wake_up_mark_is_structural_and_survives_the_retry_codec(site: Site) -> None:
    woken = _woken_turn(site)
    assert woken.woken and woken.notice_only
    decoded = decode_turn(encode_turn(woken))
    assert decoded == woken and decoded.woken and decoded.notice_only
    encoded = encode_turn(woken)
    encoded.pop("woken")
    with pytest.raises(BehaviorFusionError):
        decode_turn(encoded)
    bad = {**encode_turn(woken), "woken": "true"}
    with pytest.raises(BehaviorFusionError):
        decode_turn(bad)


def _with_token(token: str | None) -> Any:
    batch = batch_from(body())
    first = batch.judgements[0]
    judgement = dataclasses.replace(first, claim=dataclasses.replace(first.claim, kind_token=token))
    return derive_judgements(
        dataclasses.replace(batch, judgements=(judgement,)),
        FRAGMENTS,
        source_refs=SOURCE_REFS,
        judged_at=JUDGED_AT,
        fusion_version=LANE_VERSION,
        prompt_version=JUDGEMENT_PROMPT_VERSION,
    )[0]


def test_the_picked_word_is_part_of_the_judgement_identity_and_round_trips(tmp_path: Path) -> None:
    one, other, none = _with_token("s-k0002"), _with_token("s-k0003"), _with_token(None)
    assert len({one.judgement_id, other.judgement_id, none.judgement_id}) == 3
    store = BehaviorJudgementStore(tmp_path)
    store.put(one)
    store.put(other)
    read = store.read(one.judgement_id)
    assert read is not None and read["kind_token"] == "s-k0002"


def test_the_in_use_state_is_on_disk_with_the_day_it_turned_and_is_not_recounted(site: Site) -> None:
    site.record("conv-a", at(D13, 9), "帮我写一份本周周报", Word("s-k0002"))
    site.record("conv-a", at(D14, 9), "这周的周报也帮我写一下", Word("s-k0002"))
    site.generate(D15)
    store = site.session.kind_store
    assert (store.root / STATE_FILENAME).is_file()
    first = store.read()
    assert dict(first.active) == {ClassId(Lane.SESSION, 2): D15} and first.revision == 1

    site.record("conv-b", at(D15, 9), "再写一份周报", Word("s-k0002"))
    site.generate(D16)
    again = store.read()
    assert dict(again.active) == {ClassId(Lane.SESSION, 2): D15}
    assert again.revision == 1


def test_a_word_in_use_stays_in_use_even_if_the_series_no_longer_shows_two_days(site: Site) -> None:
    store = site.session.kind_store
    store.update(lambda current: current.with_active({ClassId(Lane.SESSION, 4): D13}))
    site.record("conv-a", at(D14, 9), "帮我写一份本周周报", Word("s-k0002"))
    site.generate(D15)
    assert set(behaviours(site)) == {"s-k0004"}
    assert dict(store.read().active) == {ClassId(Lane.SESSION, 4): D13}


def _session_words() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((WORDS_DIR / "session.json").read_text(encoding="utf-8"))
    return loaded


def _second_level(raw: dict[str, Any]) -> dict[str, Any]:
    return next(word for word in raw["words"] if word["parent"] is not None)


def _parse(raw: dict[str, Any]) -> None:
    parse_words(json.dumps(raw, ensure_ascii=False), lane=Lane.SESSION, source="words/session.json")


def test_the_packaged_word_files_parse_and_match_the_expected_counts() -> None:
    assert len(initial_words(Lane.SESSION).words) == 279
    assert len(initial_words(Lane.PHYSICAL).words) == 223
    assert initial_words(Lane.SESSION).active == {} and initial_words(Lane.SESSION).revision == 0


@pytest.mark.parametrize(
    ("label", "corrupt", "pattern"),
    [
        ("missing_parent", lambda raw: _second_level(raw).update(parent="s-k9999"), "unknown parent"),
        ("level_mismatch", lambda raw: _second_level(raw).update(level=3), "does not follow its parent"),
        ("duplicate_id", lambda raw: raw["words"][1].update(id=raw["words"][0]["id"]), "id repeats"),
        ("duplicate_name", lambda raw: raw["words"][1].update(name=raw["words"][0]["name"]), "name repeats"),
        ("unknown_field", lambda raw: raw["words"][0].update(reminder="该写了"), "keys must be"),
        ("truncated", None, "not valid JSON"),
    ],
)
def test_a_broken_initial_word_file_is_refused_and_names_the_file(label: str, corrupt: Any, pattern: str) -> None:
    raw = _session_words()
    if corrupt is None:
        text = json.dumps(raw, ensure_ascii=False)[:500]
        with pytest.raises(BehaviorKindError, match=pattern) as caught:
            parse_words(text, lane=Lane.SESSION, source="words/session.json")
    else:
        corrupt(raw)
        with pytest.raises(BehaviorKindError, match=pattern) as caught:
            _parse(raw)
    assert "words/session.json" in str(caught.value), label


def _state_store(tmp_path: Path) -> tuple[BehaviorKindStore, Path, dict[str, Any]]:
    store = BehaviorKindStore(
        tmp_path, lane=Lane.SESSION, lock_store=SQLiteLockStore(tmp_path / "locks.sqlite3"), lock_ttl_seconds=30
    )
    store.update(lambda current: current.with_active({ClassId(Lane.SESSION, 2): D15}))
    path = tmp_path / STATE_FILENAME
    return store, path, json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("label", "corrupt"),
    [
        ("truncated", lambda text, raw: text[: len(text) // 2]),
        ("unknown_field", lambda text, raw: json.dumps({**raw, "extra": 1})),
        ("unknown_word", lambda text, raw: json.dumps({**raw, "active": [{"id": "s-k9999", "since": "2026-04-15"}]})),
        (
            "other_lane_word",
            lambda text, raw: json.dumps({**raw, "active": [{"id": "p-k0001", "since": "2026-04-15"}]}),
        ),
        ("marker_as_word", lambda text, raw: json.dumps({**raw, "active": [{"id": "s-续话", "since": "2026-04-15"}]})),
        ("bad_since", lambda text, raw: json.dumps({**raw, "active": [{"id": "s-k0002", "since": "昨天"}]})),
        ("negative_revision", lambda text, raw: json.dumps({**raw, "revision": -1})),
    ],
)
def test_a_broken_in_use_state_file_is_refused_and_names_the_file(tmp_path: Path, label: str, corrupt: Any) -> None:
    store, path, raw = _state_store(tmp_path)
    path.write_text(corrupt(path.read_text(encoding="utf-8"), raw), encoding="utf-8")
    with pytest.raises(BehaviorKindStoreError) as caught:
        store.read()
    assert str(path) in str(caught.value), label


def test_a_broken_in_use_state_file_stops_the_generation_count(site: Site) -> None:
    site.record("conv-a", at(D13, 9), "帮我写一份本周周报", Word("s-k0002"))
    site.record("conv-a", at(D14, 9), "这周的周报也帮我写一下", Word("s-k0002"))
    path = site.session.kind_store.root / STATE_FILENAME
    path.write_text('{"schema_version": "behavior_kinds_state_v1", "lane": "session"', encoding="utf-8")
    result = site.generate(D15)
    assert not result.complete
    assert [step.outcome for step in result.steps if step.step == "series"] == ["failed"]
    assert behaviours(site) == {}


@pytest.mark.parametrize("token", ["s-未知", "s-k0002x", "写周报", "s-k00002", "s-k0000", ""])
def test_a_claim_with_an_unknown_kind_token_is_refused(token: str) -> None:
    with pytest.raises(BehaviorFusionError):
        BehaviorClaim(behavior="写周报", goal=None, summary="他让助手写周报", basis=(), kind_token=token)


@pytest.mark.parametrize("token", ["s-未知", "s-k0002x", "写周报", 7])
def test_a_judgement_file_with_an_unknown_kind_token_is_refused_and_names_the_file(
    tmp_path: Path, token: object
) -> None:
    store = BehaviorJudgementStore(tmp_path)
    judgement = _with_token("s-k0002")
    store.put(judgement)
    (path,) = [item for item in tmp_path.rglob("*.json") if judgement.judgement_id in item.name]
    payload = {**judgement_payload(judgement), "kind_token": token}
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update({key: value for key, value in payload.items() if key == "kind_token"})
    path.write_text(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="",
    )
    with pytest.raises(BehaviorFusionError) as caught:
        store.read(judgement.judgement_id)
    assert judgement.judgement_id in str(caught.value) or path.name in str(caught.value)


def _publish_raw(tree: Any, token: str) -> str:
    started = datetime(2026, 4, 13, 10, tzinfo=CST)
    writer = BehaviorDocumentWriter(tree, ProcessLocalLockStore(), clock=lambda: started + timedelta(hours=3))
    payload = occurrence_payload(
        occurred_on=started.date(),
        name="写周报",
        kind_token=token,
        started_at=started,
        last_observed_at=started + timedelta(minutes=10),
        onset_available_at=started + timedelta(seconds=2),
        basis=(),
        goal=None,
    )
    document = writer.publish(BehaviorKind.OCCURRENCE, payload)
    return str(BehaviorURI.from_address(document.address, "session"))


def _chain(error: BaseException | None) -> list[str]:
    found = []
    while error is not None:
        found.append(f"{type(error).__name__}: {error}")
        error = error.__cause__ or error.__context__
    return found


BAD_TOKENS = ["s-垃圾", "s-c0001", "写周报", "s-pending", "s-k0000", "s-k00002"]


@pytest.mark.parametrize("token", BAD_TOKENS)
def test_writing_a_tree_record_with_an_arbitrary_kind_token_is_refused(tmp_path: Path, token: str) -> None:
    tree = BehaviorTree(tmp_path / "tree", lane="session")
    with pytest.raises(Exception) as caught:
        _publish_raw(tree, token)
    assert any("kind_token" in text for text in _chain(caught.value)), _chain(caught.value)


def _bad_record_on_disk(tmp_path: Path, token: str, monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], str]:
    tree = BehaviorTree(tmp_path / "tree", lane="session")
    with monkeypatch.context() as patched:
        patched.setitem(schema_fields._VALIDATORS, BehaviorFieldType.KIND_TOKEN, lambda value, label: value)
        uri = _publish_raw(tree, token)
    with pytest.raises(Exception) as caught:
        read_series(tree, cutoff=date(2026, 4, 14))
    return _chain(caught.value), uri


@pytest.mark.parametrize("token", BAD_TOKENS)
def test_a_tree_record_with_an_arbitrary_kind_token_on_disk_is_refused(
    tmp_path: Path, token: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain, _uri = _bad_record_on_disk(tmp_path, token, monkeypatch)
    assert any("kind_token" in text and repr(token) in text for text in chain), chain


@pytest.mark.xfail(strict=True, reason="树的读路径报出坏值但不点出是哪条记录（URI / 文件）")
def test_a_tree_record_with_an_arbitrary_kind_token_on_disk_names_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain, uri = _bad_record_on_disk(tmp_path, "s-垃圾", monkeypatch)
    leaf = uri.rsplit("/", 1)[-1]
    assert any(uri in text or leaf in text for text in chain), chain


def _records_block(text: str) -> list[str]:
    lines = text.splitlines()
    start = lines.index(next(line for line in lines if line.startswith("【最近的记录】")))
    block: list[str] = []
    for line in lines[start + 1 :]:
        if not line.strip():
            break
        if re.match(r"^\d+\. ", line):
            block.append(line)
    return block


def test_recent_records_survive_a_restart(tmp_path: Path) -> None:
    first = Site(tmp_path)
    try:
        first.router.picks.append(Word("s-k0002"))
        first.consume(first.turn("conv-r", at(D13, 9), "帮我写一份本周周报"))
        first.reduce()
    finally:
        first.close()
    second = Site(tmp_path)
    try:
        second.router.picks.append(Word("s-k0002"))
        second._sequences["conv-r"] = 2
        second.consume(second.turn("conv-r", at(D13, 10), "周报写得怎么样了"))
        (text,) = second.router.texts("pick")
        assert any("帮我写一份本周周报" in line for line in _records_block(text))
    finally:
        second.close()


def test_recent_records_show_the_local_time_when_messages_arrive_in_utc(site: Site) -> None:
    site.router.picks.extend([Word("s-k0002"), Word("s-k0003")])
    site.consume(site.turn("conv-utc", at(D13, 9).astimezone(UTC), "帮我写一份本周周报"))
    site.reduce()
    site.consume(site.turn("conv-utc", at(D13, 10).astimezone(UTC), "把这个季度的工作写个总结"))
    text = site.router.texts("pick")[1]
    (line,) = _records_block(text)
    assert "04-13 09:00" in line, line


def test_an_in_use_state_with_a_non_text_since_is_refused(tmp_path: Path) -> None:
    store, path, raw = _state_store(tmp_path)
    path.write_text(json.dumps({**raw, "active": [{"id": "s-k0002", "since": 20260415}]}), encoding="utf-8")
    with pytest.raises(BehaviorKindStoreError):
        store.read()
