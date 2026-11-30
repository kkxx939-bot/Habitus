"""记内容走整条链：组合根装出的会话一支 → 判断 → 归约 → 行为树 → 序列（共享说明第 3 段）。所有对话都是造的。"""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import pytest

from habitus.behavior.fusion.lanes.session import SessionMessageRole, TurnDisposition
from habitus.behavior.model import BehaviorKind
from habitus.model_client import ModelAuthenticationError, ModelContentSafetyError
from tests.series_helpers import read_series
from tests.unit.turn_contents.site import REPLY_MAIL, ContentsSite, Raw, answer, item
from tests.unit.word_pick.site import NONE, Continue, Word, at

DAY = date(2026, 4, 13)
SAID = "客户的报价发过来了，周五前得回一下。对了今晚约了老张打球。"
TWO = answer(
    item("客户的报价发过来了，周五前得回一下", "回复客户的报价邮件", "别人要他做", [REPLY_MAIL], "周五前"),
    item("今晚约了老张打球", "今晚和老张打球", "他自己要做", [], "今晚"),
)
BAD_CLASS = answer(item("今晚约了老张打球", "打球", "老板要他做"))


@pytest.fixture
def site(tmp_path: Path):  # type: ignore[no-untyped-def]
    built = ContentsSite(tmp_path)
    try:
        yield built
    finally:
        built.close()


def landed(site: ContentsSite) -> list:  # type: ignore[type-arg]
    tree = site.session.tree
    return [tree.read(address) for address in tree.list_addresses(BehaviorKind.OCCURRENCE)]


def judgement_files(site: ContentsSite) -> list[dict]:  # type: ignore[type-arg]
    return [dict(item) for item in site.session.judgements.list()]


def test_two_noted_things_land_on_the_event_and_read_back(site: ContentsSite) -> None:
    site.contents_router.contents = [TWO]
    site.router.picks.append(Word("s-k0002"))
    turn = site.turn("conv-1", at(DAY, 9), SAID)
    (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.RECORDED
    (stored,) = judgement_files(site)
    assert stored["schema_version"] == "behavior_judgement_v4"
    assert [entry["quote"] for entry in stored["contents"]] == [
        "客户的报价发过来了，周五前得回一下",
        "今晚约了老张打球",
    ]
    site.reduce()
    (document,) = landed(site)
    contents = document.fields["contents"]
    assert [{**entry, "words": list(entry["words"])} for entry in contents] == [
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
            "deadline": "今晚",
        },
    ]
    body = document.markdown_body
    for fragment in (
        "客户的报价发过来了，周五前得回一下",
        "回复客户的报价邮件",
        "别人要他做",
        "周五前",
        "今晚和老张打球",
        "他自己要做",
    ):
        assert fragment in body
    assert "s-k0046" not in body  # 词的编号不进正文（裁定 19）
    assert site.router.count("contents") == 1


def test_nothing_pressing_is_written_as_an_empty_field(site: ContentsSite) -> None:
    site.contents_router.contents = [answer()]
    site.record("conv-1", at(DAY, 9), "把测试跑一遍", Word("s-k0002"))
    (document,) = landed(site)
    assert list(document.fields["contents"]) == []


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param([BAD_CLASS, BAD_CLASS], id="whole-answer-out-of-shape"),
        pytest.param([Raw("不是 JSON")] * 2, id="not-json"),
        pytest.param([ModelAuthenticationError("down")] * 4, id="unavailable"),
        pytest.param([ModelContentSafetyError("blocked")] * 4, id="refused"),
    ],
)
def test_a_turn_not_noted_still_lands_as_it_would_without_the_step(site: ContentsSite, failure: list[object]) -> None:
    site.contents_router.contents = list(failure)
    site.router.picks.append(Word("s-k0002"))
    turn = site.turn("conv-1", at(DAY, 9), SAID)
    (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.RECORDED
    (stored,) = judgement_files(site)
    assert stored["contents"] is None and stored["behavior"] is not None and stored["kind_token"] == "s-k0002"
    backlog = site.session.retry_backlog
    assert backlog is not None and backlog.snapshot().items == ()
    site.reduce()
    (document,) = landed(site)
    assert "contents" not in document.fields
    assert document.fields["kind_token"] == "s-k0002"
    assert [record.kind_token for record in read_series(site.session.tree, cutoff=date(2026, 4, 14)).records] == [
        "s-k0002"
    ]


def test_notice_and_error_turns_carry_no_contents_and_ask_nothing(site: ContentsSite) -> None:
    (notice,) = site.turns(
        "conv-1",
        [
            (0.0, SessionMessageRole.PROMPT, "<task-notification>后台任务完成</task-notification>", False),
        ],
        at(DAY, 9),
        reply="后台任务跑完了。",
    )
    site.router.describes = [Raw("不是 JSON"), Raw("还不是 JSON")]
    failed = site.turn("conv-2", at(DAY, 10), SAID)
    outcomes = site.consume(notice, failed)
    assert [item.disposition for item in outcomes] == [TurnDisposition.RECORDED, TurnDisposition.ERROR]
    assert site.router.count("contents") == 0
    assert all(item["contents"] is None for item in judgement_files(site))
    site.reduce()
    assert all("contents" not in document.fields for document in landed(site))


def test_a_continued_turn_still_notes_its_contents(site: ContentsSite) -> None:
    site.contents_router.contents = [answer(), TWO]
    site.router.picks += [Word("s-k0002"), Continue(said="把测试跑一遍")]
    first = site.turn("conv-1", at(DAY, 9), "把测试跑一遍")
    second = site.turn("conv-1", at(DAY, 9, 30), SAID)
    site.consume(first, second)
    site.reduce()
    by_token = {document.fields["kind_token"]: document for document in landed(site)}
    assert len(by_token["s-续话"].fields["contents"]) == 2


def test_a_turn_interrupted_after_its_judgement_is_finished_with_the_same_contents(
    site: ContentsSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.contents_router.contents = [TWO, answer()]
    site.router.picks.append(Word("s-k0002"))
    turn = site.turn("conv-1", at(DAY, 9), SAID)

    def crash(*_: object, **__: object) -> None:
        raise RuntimeError("进程崩溃")

    with monkeypatch.context() as patched:
        patched.setattr(site.session.receipts, "put", crash)
        with pytest.raises(RuntimeError):
            site.consume(turn)
    (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.ALREADY_RECORDED
    assert site.router.count("contents") == 1  # 不再问模型
    (stored,) = judgement_files(site)
    assert len(stored["contents"]) == 2
    site.reduce()
    (document,) = landed(site)
    assert len(document.fields["contents"]) == 2


def test_a_retried_turn_redoes_all_three_calls_and_the_new_event_carries_contents(site: ContentsSite) -> None:
    site.router.describes = [Raw("不是 JSON"), Raw("还不是 JSON")]
    turn = site.turn("conv-1", at(DAY, 9), SAID)
    (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.ERROR
    assert site.router.count("contents") == 0
    site.contents_router.contents = [TWO]
    site.router.picks.append(Word("s-k0002"))
    retried = asyncio.run(site.session.fusion.retry(turn))
    assert retried.disposition is TurnDisposition.RECORDED
    assert site.router.count("contents") == 1
    readable = [item for item in judgement_files(site) if item["behavior"] is not None]
    assert len(readable) == 1 and len(readable[0]["contents"]) == 2


def test_without_the_step_the_judgement_says_null_and_the_event_has_no_field(site: ContentsSite) -> None:
    site.session.fusion.contents = None
    site.router.picks.append(Word("s-k0002"))
    turn = site.turn("conv-1", at(DAY, 9), SAID)
    site.consume(turn)
    assert site.router.count("contents") == 0
    (stored,) = judgement_files(site)
    assert "contents" in stored and stored["contents"] is None
    site.reduce()
    (document,) = landed(site)
    assert "contents" not in document.fields


def test_the_noted_contents_do_not_change_the_series_record(site: ContentsSite) -> None:
    site.contents_router.contents = [TWO]
    site.record("conv-1", at(DAY, 9), SAID, Word("s-k0002"))
    (record,) = read_series(site.session.tree, cutoff=date(2026, 4, 14)).records
    assert not hasattr(record, "contents")
    assert record.kind_token == "s-k0002"


def test_the_not_event_turn_also_notes_its_contents(site: ContentsSite) -> None:
    site.contents_router.contents = [TWO]
    site.record("conv-1", at(DAY, 9), SAID, NONE)
    (document,) = landed(site)
    assert document.fields["kind_token"] == "s-非事件" and len(document.fields["contents"]) == 2


def test_an_unexpected_failure_in_the_third_call_still_lets_the_turn_land_without_contents(
    site: ContentsSite, caplog: pytest.LogCaptureFixture
) -> None:
    """codex 复核 R1：第三次调用抛出没料到的异常（不是模型层分好的那几组），描述与选词照常落、这一轮只是没记成，并且报出来。"""

    class Broken:
        def read(self) -> object:
            raise RuntimeError("boom")

    noter = site.session.fusion.contents
    assert noter is not None
    noter.vocabulary = Broken()  # 我们自己这一侧的意外（不是模型层分好的那几组）
    site.router.picks.append(Word("s-k0002"))
    turn = site.turn("conv-1", at(DAY, 9), SAID)
    with caplog.at_level("WARNING"):
        (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.RECORDED
    (stored,) = judgement_files(site)
    assert stored["contents"] is None and stored["kind_token"] == "s-k0002"
    backlog = site.session.retry_backlog
    assert backlog is not None and backlog.snapshot().items == ()
    assert any("boom" in record.getMessage() for record in caplog.records)
