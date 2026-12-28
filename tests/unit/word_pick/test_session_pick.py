"""第二步甲：会话 lane 每轮在固定初始词表里选一个词（共享说明 3.1、3.2；预期表 D1、D2、C1–C13、C22、C23）。

全部经组合根装出的会话 lane 走：一轮交给 ``branches.session.fusion.consume``（描述 + 选词），再归约落树，看行为树上落了
什么 ``kind_token``、序列里有没有它。模型是确定性替身 ``Router``：描述按现行输出形状答，选词按设计的输出形状答。
旧代码上这些都应当失败：会话 lane 只描述、不选词；``kind_token`` 由归约里的白天归类给。
"""

from __future__ import annotations

import asyncio
import re
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

from habitus.behavior.fusion.lanes.session import SessionMessageRole, TurnDisposition, TurnHandler
from habitus.behavior.kinds.pick.excerpt import head_tail_excerpt
from habitus.behavior.kinds.pick.picker import TurnPickResult
from habitus.behavior.model import BehaviorKind
from habitus.behavior.retry import RetryCause, RetryKind
from habitus.model_client import ModelAuthenticationError, ModelContentSafetyError
from habitus.series.model import SkipReason
from tests.series_helpers import read_series
from tests.unit.word_pick.site import (
    MISSING,
    NONE,
    SESSION_WORDS,
    Continue,
    Pick,
    Raw,
    Site,
    Word,
    at,
    record_lines,
    record_number,
    section,
    vocabulary_block,
)

DAY = date(2026, 4, 13)
NEXT = date(2026, 4, 15)
WORD_ID = re.compile(r"^[a-z]-k\d{4,}$")


def marker(token: str) -> str:
    """``kind_token`` 是词编号就原样给；是占位标记就给标记名（``s-续话`` → ``续话``）。"""

    return token if WORD_ID.match(token) else token.split("-", 1)[1]


def occurrences(site: Site) -> list[dict[str, object]]:
    tree = site.session.tree
    return [dict(tree.read(address).fields) for address in tree.list_addresses(BehaviorKind.OCCURRENCE)]


def only_occurrence(site: Site) -> dict[str, object]:
    (fields,) = occurrences(site)
    return fields


@pytest.fixture
def site(tmp_path: Path):  # type: ignore[no-untyped-def]
    built = Site(tmp_path)
    yield built
    built.close()


# ── D2 / C1：答一个词 ────────────────────────────────────────────────────────


def test_c1_a_picked_word_becomes_the_kind_token_and_the_record_is_classified(site: Site) -> None:
    site.record("conv-c1", at(DAY, 9), "帮我写一份本周周报", Word("s-k0002"))
    assert only_occurrence(site)["kind_token"] == "s-k0002"
    (record,) = read_series(site.session.tree, cutoff=NEXT).records
    assert (record.kind_token, record.classified) == ("s-k0002", True)
    assert (site.router.count("describe"), site.router.count("pick")) == (1, 1)


def test_d2_the_session_lane_picks_with_the_turn_and_the_reduction_asks_no_model(site: Site) -> None:
    """选词在 lane 里紧跟描述之后做、结果随判断存；归约对会话的判断不调模型，``kind_token`` 来自判断上存的选词结果。"""

    site.router.picks.append(Word("s-k0003"))
    turn = site.turn("conv-d2", at(DAY, 9, 20), "把这个季度的工作写个总结")
    (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.RECORDED
    assert (site.router.count("describe"), site.router.count("pick")) == (1, 1)
    before = len(site.router.calls)
    site.router.pick_default = Word("s-k0005")  # 归约里要是再问一次，就会落成另一个词
    site.reduce()
    asked = [call.kind for call in site.router.calls[before:]]
    assert "pick" not in asked and "classify" not in asked
    assert only_occurrence(site)["kind_token"] == "s-k0003"


# ── C2：none ────────────────────────────────────────────────────────────────


def test_c2_none_lands_a_not_event_record_outside_the_series(site: Site) -> None:
    site.record("conv-c2", at(DAY, 10), "谢谢，辛苦了", NONE)
    assert site.router.count("pick") == 1  # 「非事件」由选词答 none 定，不是归约里另问一次
    assert marker(str(only_occurrence(site)["kind_token"])) == "非事件"
    series = read_series(site.session.tree, cutoff=NEXT)
    assert series.records == ()
    assert [item.reason for item in series.skipped] == [SkipReason.NOT_EVENT]


# ── C3 / C16 一半：续话 ─────────────────────────────────────────────────────


def test_c3_continue_lands_a_continuation_outside_the_series_and_leaves_the_record_it_continues_untouched(
    site: Site,
) -> None:
    site.record("conv-c3", at(DAY, 9), "帮我写一份项目方案", Word("s-k0004"))
    (first,) = site.session.tree.list_addresses(BehaviorKind.OCCURRENCE)
    path = site.session.tree.path_for(first)
    original = path.read_bytes()

    site.record("conv-c3", at(DAY, 9, 40), "方案写得怎么样了", Continue(said="帮我写一份项目方案"))

    tokens = sorted(marker(str(item["kind_token"])) for item in occurrences(site))
    assert tokens == ["s-k0004", "续话"]
    assert path.read_bytes() == original  # 被接的那条记录逐字节不变
    series = read_series(site.session.tree, cutoff=NEXT)
    assert [record.kind_token for record in series.records] == ["s-k0004"]
    (skipped,) = series.skipped
    # 续话有自己的跳过原因，不混成「非事件」或撞车重复
    assert skipped.reason not in (SkipReason.NOT_EVENT, SkipReason.DUPLICATE)
    assert site.router.count("pick") == 2


def test_c3b_pick_turn_with_continued_returns_exact_target_without_changing_stored_judgement(site: Site) -> None:
    """``pick_turn_with_continued`` 精确带出所续记录的原始 token，而落盘判断与原树记录逐字节不变。"""

    site.record("conv-c3b", at(DAY, 9), "帮我写一份项目方案", Word("s-k0004"))
    site.record("conv-c3b", at(DAY, 9, 10), "帮我给猫预约绝育手术", MISSING)
    (first_addr,) = [
        addr
        for addr in site.session.tree.list_addresses(BehaviorKind.OCCURRENCE)
        if site.session.tree.read(addr).fields["kind_token"] == "s-k0004"
    ]
    original_bytes = site.session.tree.path_for(first_addr).read_bytes()

    # 1. 直接调 WordPicker.pick_turn_with_continued / pick_turn
    site.router.picks.append(Continue(said="帮我写一份项目方案"))
    direct = asyncio.run(
        site.session.picker.pick_turn_with_continued(
            conversation="conv-c3b", at=at(DAY, 9, 20), material="他说：接着改方案"
        )
    )
    assert direct == TurnPickResult("s-续话", "s-k0004")
    site.router.picks.append(Continue(said="帮我给猫预约绝育手术"))
    missing_cont = asyncio.run(
        site.session.picker.pick_turn_with_continued(
            conversation="conv-c3b", at=at(DAY, 9, 25), material="他说：预约改时间"
        )
    )
    assert missing_cont == TurnPickResult("s-续话", "s-表外")
    site.router.picks.append(NONE)
    plain = asyncio.run(
        site.session.picker.pick_turn(conversation="conv-c3b", at=at(DAY, 9, 28), material="他说：好的谢谢")
    )
    assert plain == "s-非事件"

    # 2. 经 SessionLane 消费：outcome 携带瞬态 continued_token，落盘判断绝不持久化该字段，原树文件逐字节不变
    site.router.picks.append(Continue(said="帮我写一份项目方案"))
    turn = site.turn("conv-c3b", at(DAY, 9, 35), "把方案第三节再展开一点")
    (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.RECORDED
    assert (outcome.kind_token, outcome.continued_token) == ("s-续话", "s-k0004")
    stored = [item for item in site.session.judgements.list() if item["judgement_id"] == outcome.judgement_id]
    assert len(stored) == 1
    assert stored[0]["kind_token"] == "s-续话" and "continued_token" not in stored[0]
    assert site.session.tree.path_for(first_addr).read_bytes() == original_bytes


def test_c3c_two_interleaved_picks_on_one_picker_each_return_their_own_continued_target(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同一个 ``WordPicker`` 上两轮并发选词、模型答复交错回来（先问的后答）：各自带出自己续的那一条，不串。"""

    site.record("conv-a", at(DAY, 9), "帮我写一份项目方案", Word("s-k0004"))
    site.record("conv-b", at(DAY, 9, 10), "帮我写一份本周周报", Word("s-k0002"))
    router = site.router
    original_pick, original_complete = router._pick, router.complete_async
    in_flight = peak = 0
    finished: list[str] = []

    def by_turn(text: str) -> str | BaseException:
        target = "帮我写一份项目方案" if "接着改方案" in text else "帮我写一份本周周报"
        router.picks.insert(0, Continue(said=target))
        return original_pick(text)

    both_entered: asyncio.Event | None = None
    b_finished: asyncio.Event | None = None

    async def interleaved(prepared):  # type: ignore[no-untyped-def]
        nonlocal in_flight, peak
        assert both_entered is not None and b_finished is not None
        text = "\n".join(message.content or "" for message in prepared.request.messages)
        first = "接着改方案" in text
        in_flight += 1
        peak = max(peak, in_flight)
        if in_flight == 2:
            both_entered.set()
        try:
            await asyncio.wait_for(both_entered.wait(), timeout=5.0)
            if first:
                await asyncio.wait_for(b_finished.wait(), timeout=5.0)  # 先问的那一轮等后问的完成后再答
            return await original_complete(prepared)
        finally:
            in_flight -= 1
            finished.append("a" if first else "b")
            if not first:
                b_finished.set()

    monkeypatch.setattr(router, "_pick", by_turn)
    monkeypatch.setattr(router, "complete_async", interleaved)
    picker = site.session.picker

    async def both() -> list[TurnPickResult]:
        nonlocal both_entered, b_finished
        both_entered = asyncio.Event()
        b_finished = asyncio.Event()
        return list(
            await asyncio.gather(
                picker.pick_turn_with_continued(conversation="conv-a", at=at(DAY, 9, 30), material="他说：接着改方案"),
                picker.pick_turn_with_continued(
                    conversation="conv-b", at=at(DAY, 9, 31), material="他说：周报还差最后一段"
                ),
            )
        )

    first, second = asyncio.run(both())

    assert peak == 2 and finished == ["b", "a"]
    assert first == TurnPickResult("s-续话", "s-k0004")
    assert second == TurnPickResult("s-续话", "s-k0002")


# ── C4 / C6 / C7 / C8：不合格就重问 ────────────────────────────────────────


def test_c4_continue_with_a_number_outside_the_list_is_invalid_and_ends_pending(site: Site) -> None:
    site.record("conv-c4", at(DAY, 9), "帮我写一份项目方案", Word("s-k0004"))
    site.router.picks.extend([Continue(number=99), Continue(number=99)])
    site.record("conv-c4", at(DAY, 9, 30), "接着弄", Continue(number=99))
    assert site.router.count("pick") == 1 + 3
    later = [item for item in occurrences(site) if item["kind_token"] != "s-k0004"]
    (fields,) = later
    assert marker(str(fields["kind_token"])) == "待定"
    pending = [record for record in read_series(site.session.tree, cutoff=NEXT).records if not record.classified]
    assert len(pending) == 1


def test_c5_missing_lands_an_out_of_vocabulary_record_that_stays_in_the_series_unclassified(site: Site) -> None:
    site.record("conv-c5", at(DAY, 11), "帮我给猫预约绝育手术", MISSING)
    assert marker(str(only_occurrence(site)["kind_token"])) == "表外"
    (record,) = read_series(site.session.tree, cutoff=NEXT).records
    assert record.classified is False


def test_c6_three_unparseable_answers_end_pending_after_exactly_three_pick_calls(site: Site) -> None:
    site.router.picks.extend([Raw("我觉得是写周报"), Raw("{坏的")])
    site.record("conv-c6", at(DAY, 12), "帮我写一份本周周报", Raw("还是不对"))
    assert site.router.count("pick") == 3
    assert marker(str(only_occurrence(site)["kind_token"])) == "待定"
    (record,) = read_series(site.session.tree, cutoff=NEXT).records
    assert record.classified is False


def test_c7_an_id_that_is_not_in_the_vocabulary_is_asked_again(site: Site) -> None:
    site.router.picks.append(Pick("s-k0999"))
    site.record("conv-c7", at(DAY, 13), "把这个季度的工作写个总结", Word("s-k0003"))
    assert site.router.count("pick") == 2
    assert only_occurrence(site)["kind_token"] == "s-k0003"


def test_c8_a_domain_heading_is_not_a_word_and_is_asked_again(site: Site) -> None:
    site.router.picks.append(Pick("文档"))
    site.record("conv-c8", at(DAY, 14), "帮我新写一份文档", Word("s-k0001"))
    assert site.router.count("pick") == 2
    assert only_occurrence(site)["kind_token"] == "s-k0001"


# ── C9 / C10：后台通知轮 ───────────────────────────────────────────────────


def _woken(site: Site, *, he_speaks: bool):  # type: ignore[no-untyped-def]
    prompt, completion = SessionMessageRole.PROMPT, SessionMessageRole.COMPLETION
    messages = [
        (0.0, prompt, "帮我在后台把全量测试跑一遍", False),
        (1.0, completion, "已经在后台跑了，跑完告诉你。", False),
        (5.0, prompt, "<task-notification>后台任务完成：全部测试通过</task-notification>", False),
    ]
    if he_speaks:
        messages.append((5.5, prompt, "那顺便把覆盖率也看一下", True))
    messages.append((6.0, completion, "测试全部通过了。", False))
    return site.turns("conv-wake", messages, at(DAY, 15))


def test_c9_a_wake_up_turn_without_his_words_is_a_not_event_written_by_code_without_any_model_call(
    site: Site,
) -> None:
    site.router.picks.append(Word("s-k0005"))
    first, woken = _woken(site, he_speaks=False)
    outcomes = site.consume(first, woken)
    assert (site.router.count("describe"), site.router.count("pick")) == (1, 1)  # 只有第一轮问了模型
    assert outcomes[1].disposition is TurnDisposition.RECORDED
    site.reduce()
    by_start = {
        address.started_at: dict(site.session.tree.read(address).fields)
        for address in site.session.tree.list_addresses(BehaviorKind.OCCURRENCE)
    }
    assert len(by_start) == 2
    wake = by_start[woken.instructed_at]
    assert marker(str(wake["kind_token"])) == "非事件"
    described = {str(fields["name"]) for fields in by_start.values() if fields is not wake}
    assert wake["name"] not in described and str(wake["name"]).strip()
    assert str(wake["summary"]).strip()
    # 同一轮重放：认得出写过，不再写、仍不问模型
    calls = len(site.router.calls)
    again = site.consume(first, woken)
    assert {item.disposition for item in again} == {TurnDisposition.ALREADY_RECORDED}
    assert len(site.router.calls) == calls
    site.reduce()
    assert len(site.session.tree.list_addresses(BehaviorKind.OCCURRENCE)) == 2


def test_c10_a_wake_up_turn_where_he_speaks_goes_the_ordinary_way(site: Site) -> None:
    site.router.picks.extend([Word("s-k0005"), Word("s-k0005")])
    first, woken = _woken(site, he_speaks=True)
    site.consume(first, woken)
    assert (site.router.count("describe"), site.router.count("pick")) == (2, 2)


# ── C11 / C12 / C12b / C13：失败与重做 ────────────────────────────────────


def test_c11_an_unavailable_model_while_picking_is_an_error_and_the_retry_redoes_describe_and_pick(
    site: Site,
) -> None:
    site.router.picks.extend([ModelAuthenticationError("down"), Word("s-k0002")])
    turn = site.turn("conv-c11", at(DAY, 16), "帮我写一份本周周报")
    (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.ERROR
    backlog = site.session.retry_backlog
    assert backlog is not None
    (item,) = backlog.snapshot().items
    assert (item.kind, item.cause) == (RetryKind.TURN, RetryCause.UNAVAILABLE)
    assert (site.router.count("describe"), site.router.count("pick")) == (1, 1)

    # 密钥错属于"要人处理"：熔断直接打开（裁定 108）；人改好之后到了试探的时候，重试才会真去问模型
    breaker = site.runtime.components.models.chat.breaker
    breaker._monotonic = lambda: time.monotonic() + 86_400.0
    asyncio.run(TurnHandler(site.session.fusion).attempt(item))
    assert (site.router.count("describe"), site.router.count("pick")) == (2, 2)
    site.reduce()
    tokens = [fields["kind_token"] for fields in occurrences(site)]
    assert tokens == ["s-k0002"]


def test_c12_a_refused_pick_is_an_error_not_retried_and_leaves_no_description_only_judgement(site: Site) -> None:
    site.router.picks.append(ModelContentSafetyError("blocked"))
    turn = site.turn("conv-c12", at(DAY, 17), "帮我写一份本周周报")
    (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.ERROR
    assert [judgement["behavior"] for judgement in site.session.judgements.list()] == [None]
    backlog = site.session.retry_backlog
    assert backlog is not None
    (item,) = backlog.snapshot().items
    assert item.cause is RetryCause.REFUSED


def test_c12b_a_turn_killed_after_its_judgement_landed_is_finished_without_asking_again(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.router.picks.extend([Word("s-k0005"), Word("s-k0006")])
    turn = site.turn("conv-c12b", at(DAY, 18), "帮我写一份调研报告")

    def killed(*_: object, **__: object) -> None:
        raise RuntimeError("进程被杀")

    with monkeypatch.context() as patched:
        patched.setattr(site.session.receipts, "put", killed)
        with pytest.raises(RuntimeError):
            site.consume(turn)
    assert (site.router.count("describe"), site.router.count("pick")) == (1, 1)

    (outcome,) = site.consume(turn)
    assert outcome.disposition is TurnDisposition.ALREADY_RECORDED
    assert (site.router.count("describe"), site.router.count("pick")) == (1, 1)
    site.reduce()
    assert only_occurrence(site)["kind_token"] == "s-k0005"


def test_c13_redoing_a_written_turn_asks_no_model_and_writes_nothing_twice(site: Site) -> None:
    site.router.picks.append(Word("s-k0002"))
    turn = site.turn("conv-c13", at(DAY, 19), "帮我写一份本周周报")
    site.consume(turn)
    judgements = len(site.session.judgements.list())
    asked = (site.router.count("describe"), site.router.count("pick"))
    assert asked == (1, 1)
    (again,) = site.consume(turn)
    assert again.disposition is TurnDisposition.ALREADY_RECORDED
    assert (site.router.count("describe"), site.router.count("pick")) == asked
    assert len(site.session.judgements.list()) == judgements
    site.reduce()
    (repeat,) = site.consume(turn)
    assert repeat.disposition is TurnDisposition.ALREADY_RECORDED
    assert (site.router.count("describe"), site.router.count("pick")) == asked
    assert len(occurrences(site)) == 1


# ── D1 / C22：提示词里的词表 ───────────────────────────────────────────────


def _session_pick_prompt(site: Site) -> str:
    site.record("conv-vocab", at(DAY, 20), "帮我写一份本周周报", Word("s-k0002"))
    (text,) = site.router.texts("pick")
    return text


def test_c22_d1_the_session_vocabulary_block_is_the_initial_279_word_table(site: Site) -> None:
    block = vocabulary_block(_session_pick_prompt(site))
    assert block.unparsed == ()
    assert len(block.words) == 279
    assert block.headings and "文档" in block.headings  # 领域标题行（只分组，不是词）
    levels = block.levels()
    assert sorted(levels.values()).count(1) == 135 and sorted(levels.values()).count(2) == 144
    ids = [word.id for word in block.words]
    assert len(set(ids)) == 279  # 编号不重复
    assert ids == [f"s-k{number:04d}" for number in range(1, 280)] or ids == [str(n) for n in range(1, 280)]
    seen: dict[str, int] = {}
    for word in block.words:
        level = levels[word.id]
        if level == 1:
            assert word.parent_id is None and word.indent == 0
        else:
            # 第 2 层缩进一级并带"（上级 的下级）"；上级在它前面、层数 = 上级层数 + 1
            assert word.parent_id in seen and seen[word.parent_id] == level - 1
            parent = next(item for item in block.words if item.id == word.parent_id)
            assert word.parent_name == parent.name
        assert word.definition.strip()
        seen[word.id] = level
    names = {word.id: word.name for word in block.words}
    for token, name in SESSION_WORDS.items():
        number = token if token in names else str(int(token.removeprefix("s-k")))
        assert names[number] == name


def test_c22_the_session_pick_prompt_keeps_the_fixed_choices_and_the_new_node_section(site: Site) -> None:
    text = _session_pick_prompt(site)
    for choice in ('"none"', '"continue"', '"missing"'):
        assert choice in text
    assert "【新节点：new】" in text  # 二乙加回来（逐字对照见 word_grow/test_prompt.py）
    assert "【最近的记录】" in text and "【这场对话里之前的几轮】" in text and "【这一轮】" in text


# ── C23：最近的记录 ────────────────────────────────────────────────────────


def test_c23_recent_records_are_the_last_eight_plus_the_last_three_of_this_conversation(site: Site) -> None:
    """10 条已有记录，第 2、6、9 条与这一轮同会话：给最近 8 条（3–10）加同会话最近 3 条（2、6、9），去重；
    分两段——"这场对话里的"（2、6、9）在前按 ``1..3`` 编号供 continue 续接，"别的对话里的"（3、4、5、7、8、10）在后
    以 ``- `` 列出仅作参考不带编号；第 1 条不在里面。"""

    long_said = (
        "请把下面这一大段会议录音整理成要点并按议题分组然后标出每个议题的负责人和截止时间"
        "最后再附一份待办清单发给我看看另外把上周那次评审会的结论也补进去顺便核对一下人名有没有写错"
    )
    assert len(long_said) > 61
    said = {index: f"第{index}件事请帮我整理材料编号{index:02d}" for index in range(1, 11)}
    said[10] = long_said
    same = {2, 6, 9}
    for index in range(1, 11):
        conversation = "conv-main" if index in same else f"conv-other-{index}"
        site.record(conversation, at(DAY, 8) + timedelta(minutes=10 * index), said[index], Word("s-k0005"))
    site.record("conv-main", at(DAY, 11), "这次换个事：帮我写一份项目方案", Word("s-k0004"))

    text = site.router.texts("pick")[-1]
    lines = record_lines(text)
    assert len(lines) == 9
    for index, line in zip((2, 6, 9, 3, 4, 5, 7, 8, 10), lines, strict=True):
        assert head_tail_excerpt(said[index], 60) in line
        assert "写报告" in line  # 归到的词名
    assert not any(said[1] in line for line in lines)
    expected_long = head_tail_excerpt(long_said, 60)
    assert len(expected_long) == 60 and "…" in expected_long
    assert expected_long in lines[-1] and long_said[:61] not in lines[-1]
    mine_numbers = [int(re.match(r"^\s*(\d+)\. ", line)[1]) for line in lines[:3]]  # type: ignore[index]
    assert mine_numbers == [1, 2, 3]
    assert all(line.startswith("- ") for line in lines[3:])
    assert "只有「这场对话里的」带编号" in text and "「别的对话里的」仅作参考、不带编号" in text
    block = section(text, "【最近的记录】")
    assert block[0] == "这场对话里的：" and block[4] == "别的对话里的："


def test_c23b_with_nothing_from_this_conversation_yet_cross_conversation_continue_is_rejected(
    tmp_path: Path,
) -> None:
    """这场对话里还没有记录时"这场对话里的"一段写"（还没有）"，"别的对话里的"用 ``- `` 不带编号；
    即使模型仍幻觉输出 continue 编号，边界校验仍拒绝并重问：
    ① 重问后改选合法词成功；② 连续 3 次用尽重问落「待定」；③ 已有 1 条本对话记录时越界编号 2 同样被拒。"""

    retry_site = Site(tmp_path / "retry-word")
    try:
        retry_site.record("conv-a", at(DAY, 9), "帮我写一份本周周报", Word("s-k0005"))
        retry_site.router.picks.append(Continue(number=1))
        retry_site.record("conv-b", at(DAY, 10), "周报写得怎么样了", Word("s-k0002"))
        text = retry_site.router.texts("pick")[-1]
        block = section(text, "【最近的记录】")
        assert block[:3] == ["这场对话里的：", "（还没有）", "别的对话里的："]
        assert block[3].startswith("- ") and "帮我写一份本周周报" in block[3]
        with pytest.raises(AssertionError, match="no number"):
            record_number(text, "帮我写一份本周周报")
        assert retry_site.router.count("pick") == 1 + 2
        assert sorted(marker(str(item["kind_token"])) for item in occurrences(retry_site)) == ["s-k0002", "s-k0005"]
    finally:
        retry_site.close()

    exhaust_site = Site(tmp_path / "exhaust-pending")
    try:
        exhaust_site.record("conv-a", at(DAY, 9), "帮我写一份本周周报", Word("s-k0005"))
        exhaust_site.router.picks.extend([Continue(number=1), Continue(number=1)])
        exhaust_site.record("conv-b", at(DAY, 10), "周报写得怎么样了", Continue(number=1))
        assert exhaust_site.router.count("pick") == 1 + 3
        assert sorted(marker(str(item["kind_token"])) for item in occurrences(exhaust_site)) == ["s-k0005", "待定"]
    finally:
        exhaust_site.close()

    # 这场对话自己已有记录（编号 1），别的对话用 `- ` 无编号；模型越界答编号 2 同样被拒并重问
    mixed_site = Site(tmp_path / "mixed-mine-and-other")
    try:
        mixed_site.record("conv-a", at(DAY, 9), "帮我写一份本周周报", Word("s-k0005"))
        mixed_site.record("conv-b", at(DAY, 9, 10), "帮我写一份项目方案", Word("s-k0004"))
        mixed_site.router.picks.append(Continue(number=2))
        mixed_site.record("conv-b", at(DAY, 10), "顺便看看周报", Word("s-k0002"))
        text = mixed_site.router.texts("pick")[-1]
        assert record_number(text, "帮我写一份项目方案") == 1
        with pytest.raises(AssertionError, match="no number"):
            record_number(text, "帮我写一份本周周报")
        assert mixed_site.router.count("pick") == 2 + 2
        assert sorted(marker(str(item["kind_token"])) for item in occurrences(mixed_site)) == [
            "s-k0002",
            "s-k0004",
            "s-k0005",
        ]
    finally:
        mixed_site.close()


# ── BUG-21①：待定（pending）绝不漏出【最近的记录】 ────────────────────────────


def test_bug21_1_select_records_explicitly_blocks_pending_even_with_abnormal_missing_arg() -> None:
    from habitus.behavior.kinds.pick.picker import PastRecord
    from habitus.behavior.kinds.pick.recent import select_records

    found = (
        PastRecord(at(DAY, 9, 0), "conv-a", "合法词记录", "s-k0002"),
        PastRecord(at(DAY, 9, 1), "conv-a", "表外记录", "s-表外"),
        PastRecord(at(DAY, 9, 2), "conv-a", "会话待定记录", "s-待定"),
        PastRecord(at(DAY, 9, 3), "conv-b", "物理待定记录", "p-待定"),
        PastRecord(at(DAY, 9, 4), "conv-a", "非事件记录", "s-非事件"),
        PastRecord(at(DAY, 9, 5), "conv-a", "续话记录", "s-续话"),
    )
    normal = select_records(
        found, "conv-a", at(DAY, 10), recent_records=10, recent_same_conversation=10, missing="s-表外"
    )
    assert [item.token for item in normal] == ["s-k0002", "s-表外"]

    for bogus_missing in ("s-待定", "p-待定", "s-非事件", "s-续话", ""):
        guarded = select_records(
            found, "conv-a", at(DAY, 10), recent_records=10, recent_same_conversation=10, missing=bogus_missing
        )
        assert [item.token for item in guarded] == ["s-k0002"], bogus_missing


@pytest.mark.parametrize("reduced", [False, True], ids=["unsealed", "on-tree"])
def test_bug21_1_pending_turn_never_leaks_into_recent_records(tmp_path: Path, reduced: bool) -> None:
    site = Site(tmp_path)
    try:
        site.router.picks.extend([Raw("坏1"), Raw("坏2"), Raw("坏3")])
        site.consume(site.turn("conv-p", at(DAY, 9, 0), "三轮不合格落待定的话"))
        if reduced:
            site.reduce()
            assert [marker(str(item["kind_token"])) for item in occurrences(site)] == ["待定"]

        site.router.picks.extend([Word("s-k0002"), Word("s-k0003")])
        site.consume(site.turn("conv-p", at(DAY, 9, 10), "同会话下一轮"))
        site.consume(site.turn("conv-other", at(DAY, 9, 15), "另一场对话"))

        for pick_text in site.router.texts("pick")[-2:]:
            block = "\n".join(section(pick_text, "【最近的记录】"))
            assert "三轮不合格落待定的话" not in block
    finally:
        site.close()


# ── BUG-25② + zone 预留：提示词动态反映 max_level / max_name_chars ────────────


def test_bug25_2_prompt_reflects_configured_max_level_and_max_name_chars(tmp_path: Path) -> None:
    from habitus.behavior.kinds.ids import Lane
    from habitus.behavior.kinds.pick.prompt import physical_system, session_system
    from habitus.behavior.kinds.words import initial_words
    from tests.unit.word_pick.site import CST

    vocab_s = initial_words(Lane.SESSION)
    vocab_p = initial_words(Lane.PHYSICAL)

    # max_level=1, max_name_chars=3：不自相矛盾（不提“四个字左右”）
    for fn, vocab in ((session_system, vocab_s), (physical_system, vocab_p)):
        p1 = fn(vocab, max_level=1, max_name_chars=3)
        assert "词表一共最多 1 层" in p1 and "不能写新节点（new 一律填 null）" in p1
        assert "不超过 3 个字" in p1 and "四个字左右" not in p1
        assert "最多 3 层" not in p1 and "不超过 6 个字" not in p1

        p2 = fn(vocab, max_level=2, max_name_chars=4)
        assert "词表一共最多 2 层" in p2 and "选中的词在第 1 层，只能填 first；在第 2 层，不能写新节点。" in p2
        assert "四个字左右，不超过 4 个字" in p2

        p4 = fn(vocab, max_level=4, max_name_chars=10)
        assert "词表一共最多 4 层" in p4
        assert (
            "选中的词在第 1 至第 2 层，可以填 first 和 second；在第 3 层，只能填 first；在第 4 层，不能写新节点。" in p4
        )
        assert "四个字左右，不超过 10 个字" in p4

        p5 = fn(vocab, max_level=5, max_name_chars=12)
        assert (
            "词表一共最多 5 层" in p5
            and "第 1 至第 3 层，可以填 first 和 second；在第 4 层，只能填 first；在第 5 层，不能写新节点。" in p5
        )
        assert "不超过 12 个字" in p5

    # 端到端通过配置透传到 WordPicker -> session_system，并验证 WordPicker.zone 可选参数预留
    site = Site(tmp_path, behavior={"kinds_max_level": 4, "kinds_max_name_chars": 10})
    try:
        site.record("conv-cfg", at(DAY, 9), "帮我写一份本周周报", Word("s-k0002"))
        (pick_call,) = [call for call in site.router.calls if call.kind == "pick"]
        sys_text = next(content for role, content in pick_call.messages if role == "system" and "【词表】" in content)
        assert "词表一共最多 4 层" in sys_text and "不超过 10 个字" in sys_text
        assert "最多 3 层" not in sys_text and "不超过 6 个字" not in sys_text

        from habitus.behavior.kinds.pick.picker import WordPicker

        assert site.session.picker._zone == site.runtime.config.locale.zone()
        default_zone = WordPicker(site.session.picker.caller, vocab_s, state=site.session.picker.state)
        assert default_zone._zone is None
        with_zone = WordPicker(site.session.picker.caller, vocab_s, state=site.session.picker.state, zone=CST)
        assert with_zone._zone is CST
    finally:
        site.close()
