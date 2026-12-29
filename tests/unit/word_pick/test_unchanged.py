from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from habitus.behavior.fusion.lanes.session import SESSION_PROMPT_VERSION, SessionMessageRole, TurnDisposition
from habitus.behavior.fusion.lanes.session.prompt import session_json_schema
from habitus.behavior.model import BehaviorKind
from habitus.behavior.retry import RetryCause, RetryKind
from habitus.model_client import ModelAuthenticationError
from habitus.series.model import SkipReason
from tests.series_helpers import read_series
from tests.unit.word_pick.site import NONE, Raw, Site, at


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


DESCRIBE_SYSTEM_PROMPT_SHA = "eeabe7b2cdb43526039e0faba1939a97372eb38691de2784875e0244dc7e5c16"
DESCRIBE_TURN_MATERIAL_SHA = "02e0d583ce4347d4ab8b141d9b3a140cfdbef4ab07be35f6eeb053672fc39bfd"
DESCRIBE_SCHEMA_SHA = "56b151a5f58629c68b6fc106aa438c0cf286c929024d95084a41169b77e55deb"
DESCRIBE_SCHEMA_WITH_REMINDERS_SHA = "2573d8381a6d4ffcaf6528915505a77ab0de60c19547dbb4c73dec5155091d4c"


def test_s1_the_describe_call_sends_the_same_prompt_material_and_output_shape(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        turn = site.turn("conv-s1", at(date(2026, 4, 13), 9, 30), "把仓库里的测试跑一遍，看看哪些失败了")
        (outcome,) = site.consume(turn)
        assert outcome.disposition is TurnDisposition.RECORDED
        (call,) = [item for item in site.router.calls if item.kind == "describe"]
        roles = [role for role, _ in call.messages]
        assert roles[-2:] == ["system", "user"]
        system, material = call.messages[-2][1], call.messages[-1][1]
        assert sha(system) == DESCRIBE_SYSTEM_PROMPT_SHA
        assert (
            material
            == "【这一轮】2026-04-13 09:30\n他说：把仓库里的测试跑一遍，看看哪些失败了\n助手最后说：好的，已经办好了。"
        )
        assert sha(material) == DESCRIBE_TURN_MATERIAL_SHA
        assert call.schema is not None and sha(canonical(call.schema)) == DESCRIBE_SCHEMA_SHA
    finally:
        site.close()


def test_s1_the_prompt_version_and_the_reminder_answer_shape_are_unchanged() -> None:
    assert SESSION_PROMPT_VERSION == "behavior_session_turn_prompt_v7"
    with_reminders = session_json_schema(reminder_numbers=(1, 2))
    assert with_reminders["required"] == ["name", "summary", "goal", "steps", "responses"]
    assert sha(canonical(with_reminders)) == DESCRIBE_SCHEMA_WITH_REMINDERS_SHA


def test_s2_a_not_event_record_lands_on_the_tree_and_the_series_skips_it(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        site.router.pick_default = NONE
        site.record("conv-s2", at(date(2026, 4, 13), 10), "谢谢你", NONE)
        (address,) = site.session.tree.list_addresses(BehaviorKind.OCCURRENCE)
        assert site.session.tree.read(address).fields["kind_token"] == "s-非事件"
        series = read_series(site.session.tree, cutoff=date(2026, 4, 14))
        assert series.records == ()
        assert [item.reason for item in series.skipped] == [SkipReason.NOT_EVENT]
    finally:
        site.close()


def test_s3_a_turn_without_reply_or_call_is_not_recorded_and_asks_no_model(tmp_path: Path) -> None:
    site = Site(tmp_path)
    try:
        (turn,) = site.turns(
            "conv-s3", [(0.0, SessionMessageRole.PROMPT, "帮我查一下明天的天气", False)], at(date(2026, 4, 13), 11)
        )
        (outcome,) = site.consume(turn)
        assert outcome.disposition is TurnDisposition.UNANSWERED
        assert site.router.calls == []
        assert site.session.judgements.list() == ()
        site.reduce()
        assert site.session.tree.list_addresses(BehaviorKind.OCCURRENCE) == ()
    finally:
        site.close()


def _failed_describe(tmp_path: Path, failure: object, cause: RetryCause) -> None:
    site = Site(tmp_path)
    try:
        site.router.describes = [failure, failure, failure]
        turn = site.turn("conv-s4", at(date(2026, 4, 13), 12), "把这份合同审一遍")
        (outcome,) = site.consume(turn)
        assert outcome.disposition is TurnDisposition.ERROR
        (judgement,) = site.session.judgements.list()
        assert judgement["behavior"] is None
        backlog = site.session.retry_backlog
        assert backlog is not None
        (item,) = backlog.snapshot().items
        assert (item.kind, item.cause) == (RetryKind.TURN, cause)
        assert site.router.count("pick") == 0
    finally:
        site.close()


def test_s4_an_invalid_description_is_an_error_kept_for_the_retry(tmp_path: Path) -> None:
    _failed_describe(tmp_path, Raw("这不是 JSON"), RetryCause.INVALID)


def test_s4_an_unavailable_model_while_describing_is_an_error_kept_for_the_retry(tmp_path: Path) -> None:
    _failed_describe(tmp_path, ModelAuthenticationError("down"), RetryCause.UNAVAILABLE)

