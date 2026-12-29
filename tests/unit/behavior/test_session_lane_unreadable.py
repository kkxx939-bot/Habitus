from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from habitus.behavior.fusion.errors import BehaviorFusionLimitError
from habitus.behavior.fusion.lanes.session import TurnDisposition, split_turns
from habitus.behavior.fusion.lanes.session.model import decode_turn
from habitus.behavior.retry import RetryCause, RetryKind
from habitus.model_client import MODEL_UNAVAILABLE, ModelCircuitOpenError, ModelErrorKind
from tests.unit.behavior.session_fixtures import Stores, description, lane, prompt, reply

CONVERSATION = "codex-rollout-unreadable"


def _turn():
    (turn,) = split_turns(CONVERSATION, (prompt(0, "统计一下行数"), reply(1, "8,792 行。", minutes=3)))
    return turn


def test_an_oversized_receipt_turns_the_round_into_an_unreadable_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    original = stores.receipts.put
    calls = {"n": 0}

    def put(receipt):
        calls["n"] += 1
        if calls["n"] == 1:
            raise BehaviorFusionLimitError("fusion receipt exceeds its configured file bound")
        return original(receipt)

    monkeypatch.setattr(stores.receipts, "put", put)
    turn = _turn()

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.ERROR
    (judgement,) = stores.judgements.list()
    assert judgement["behavior"] is None
    assert judgement["judgement_id"] == outcome.judgement_id
    (item,) = stores.backlog.snapshot().items
    assert (item.kind, item.cause) == (RetryKind.TURN, RetryCause.DETERMINISTIC)
    assert decode_turn(item.payload) == turn
    recorder = stores.recorder()
    assert recorder.is_recorded(turn)
    again, _ = lane(stores, [])
    (repeat,) = asyncio.run(again.consume((turn,)))
    assert repeat.disposition is TurnDisposition.ALREADY_RECORDED
    assert provider.calls == 1


def test_a_description_that_deterministically_cannot_be_written_is_recorded_as_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = Stores(tmp_path)
    session, _provider = lane(stores, [description()])

    async def over_limit(_turn, _reminders=()):
        raise BehaviorFusionLimitError("description exceeds its bound")

    monkeypatch.setattr(session.describer, "describe", over_limit)
    (outcome,) = asyncio.run(session.consume((_turn(),)))
    assert outcome.disposition is TurnDisposition.ERROR
    (judgement,) = stores.judgements.list()
    assert judgement["behavior"] is None


def test_a_crash_after_the_unreadable_judgement_landed_is_finished_on_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    original = stores.receipts.put
    calls = {"n": 0}

    def put(receipt):
        calls["n"] += 1
        if calls["n"] == 1:
            raise BehaviorFusionLimitError("fusion receipt exceeds its configured file bound")
        if calls["n"] == 2:
            raise RuntimeError("process killed")
        return original(receipt)

    monkeypatch.setattr(stores.receipts, "put", put)
    turn = _turn()
    with pytest.raises(RuntimeError):
        asyncio.run(session.consume((turn,)))
    (landed,) = stores.judgements.list()
    assert landed["behavior"] is None

    again, _ = lane(stores, [])
    (outcome,) = asyncio.run(again.consume((turn,)))

    assert outcome.disposition is TurnDisposition.ERROR
    assert outcome.judgement_id == landed["judgement_id"]
    assert [item["judgement_id"] for item in stores.judgements.list()] == [landed["judgement_id"]]
    assert stores.recorder().is_recorded(turn)
    assert provider.calls == 1


def test_a_given_up_turn_goes_to_the_backlog_and_the_generation_retry_adds_its_judgement(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    turn = _turn()
    (outcome,) = asyncio.run(session.abandon((turn,), reason="recovery given up"))
    assert outcome.disposition is TurnDisposition.ERROR and provider.calls == 0
    (item,) = stores.backlog.snapshot().items
    assert item.cause is RetryCause.GIVEN_UP
    assert stores.recorder().is_recorded(turn)

    retried = asyncio.run(session.retry(decode_turn(item.payload)))

    assert retried.disposition is TurnDisposition.RECORDED and provider.calls == 1
    behaviors = sorted((judgement["behavior"] is None) for judgement in stores.judgements.list())
    assert behaviors == [False, True]


def test_salvaging_a_broken_source_only_marks_the_turns_never_written(tmp_path: Path) -> None:
    from dataclasses import replace
    from datetime import timedelta

    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    written, on_tree_only, fresh, settled = (
        split_turns(CONVERSATION, (prompt(n * 10, f"第 {n} 件"), reply(n * 10 + 1, "好的", minutes=n * 10 + 2)))[0]
        for n in range(4)
    )
    asyncio.run(session.consume((written,)))
    earlier = timedelta(days=3)
    settled = replace(
        settled,
        instructed_at=settled.instructed_at - earlier,
        completed_at=settled.completed_at - earlier,
        messages=tuple(replace(message, occurred_at=message.occurred_at - earlier) for message in settled.messages),
    )
    settled_day = settled.instructed_at.astimezone(stores.recorder().zone).date()

    session._landed = lambda turn: turn.key == on_tree_only.key  # type: ignore[method-assign]
    stores.backlog.advance(settled_day)
    outcomes = session.salvage((written, on_tree_only, fresh, settled))

    assert [outcome.disposition for outcome in outcomes] == [
        TurnDisposition.ALREADY_RECORDED,
        TurnDisposition.ALREADY_RECORDED,
        TurnDisposition.ERROR,
        TurnDisposition.ERROR,
    ]
    assert provider.calls == 1
    assert [decode_turn(item.payload).key for item in stores.backlog.snapshot().items] == [fresh.key]


def test_a_turn_has_landed_when_something_on_its_branch_starts_at_its_opening_moment(tmp_path: Path) -> None:
    from datetime import UTC
    from types import SimpleNamespace

    from habitus.behavior.tree import BehaviorKind

    stores = Stores(tmp_path)
    session, _provider = lane(stores, [])
    turn = _turn()
    seen: list[object] = []

    class Tree:
        def __init__(self, starts) -> None:  # type: ignore[no-untyped-def]
            self.starts = starts

        def list_day_addresses(self, kind, day):  # type: ignore[no-untyped-def]
            seen.append(day)
            return tuple(SimpleNamespace(started_at=start) for start in self.starts.get(kind, ()))

    assert not session._landed(turn)
    session.tree = Tree({BehaviorKind.GAP: (turn.instructed_at.astimezone(UTC),)})  # type: ignore[assignment]
    assert session._landed(turn)
    session.tree = Tree({BehaviorKind.OCCURRENCE: (turn.instructed_at + timedelta(seconds=1),)})  # type: ignore[assignment]
    assert not session._landed(turn)
    assert set(seen) == {turn.instructed_at.astimezone(stores.recorder().zone).date()}


def test_a_retry_killed_after_its_judgement_landed_is_finished_without_asking_again(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description(), description("换了说法")])
    turn = _turn()
    asyncio.run(session.abandon((turn,), reason="model unavailable"))
    original = stores.receipts.put
    calls = {"n": 0}

    def killed(receipt):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt("process killed")
        return original(receipt)

    stores.receipts.put = killed  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(session.retry(turn))
    stores.receipts.put = original  # type: ignore[method-assign]
    assert provider.calls == 1

    outcome = asyncio.run(session.retry(turn))

    assert outcome.disposition is TurnDisposition.RECORDED and provider.calls == 1
    readable = [item["behavior"] for item in stores.judgements.list() if item["behavior"] is not None]
    assert readable == ["统计本地项目代码行数"]


def test_a_failed_retry_is_withdrawn_so_nothing_uncovered_is_left_behind(tmp_path: Path) -> None:
    from habitus.behavior.fusion.coverage import BehaviorCoverageIndex

    stores = Stores(tmp_path)
    stores.coverage = BehaviorCoverageIndex(tmp_path, settled=lambda _source: True)
    session, _provider = lane(stores, [description()])
    turn = _turn()
    asyncio.run(session.abandon((turn,), reason="model unavailable", sources=("source-1",)))
    (unreadable,) = stores.judgements.list()
    stores.judgements.discard(unreadable["judgement_id"])
    for envelope in stores.observations.list():
        stores.observations.discard(envelope.source_id)
    stores.coverage.expire(stores.now + timedelta(days=1))
    assert not stores.recorder().is_recorded(turn)

    def broken(_receipt):  # type: ignore[no-untyped-def]
        raise OSError("disk full")

    stores.receipts.put = broken  # type: ignore[method-assign]
    with pytest.raises(OSError):
        asyncio.run(session.retry(turn))

    assert stores.judgements.list() == ()
    assert stores.observations.list() == ()


@pytest.mark.parametrize("error", ["ModelContentSafetyError", "ModelInputTooLargeError"])
def test_a_turn_the_model_refuses_becomes_unreadable_without_taking_the_next_turn_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    import habitus.model_client as model_client

    stores = Stores(tmp_path)
    session, provider = lane(stores, [description("统计代码行数"), description("整理会议记录")])
    real = provider.complete_async
    calls = {"n": 0}

    async def second_refused(request):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 2:
            raise getattr(model_client, error)("refused")
        return await real(request)

    monkeypatch.setattr(provider, "complete_async", second_refused)
    turns = split_turns(
        CONVERSATION,
        (
            prompt(0, "统计一下行数"),
            reply(1, "8,792 行。", minutes=3),
            prompt(2, "这段日志是什么意思", minutes=5),
            reply(3, "无法回答。", minutes=6),
            prompt(4, "整理一下会议记录", minutes=8),
            reply(5, "整理好了。", minutes=10),
        ),
    )

    outcomes = asyncio.run(session.consume(turns))

    assert [item.disposition for item in outcomes] == [
        TurnDisposition.RECORDED,
        TurnDisposition.ERROR,
        TurnDisposition.RECORDED,
    ]
    assert calls["n"] == 3
    (item,) = stores.backlog.snapshot().items
    refused = error == "ModelContentSafetyError"
    assert decode_turn(item.payload) == turns[1]
    assert item.cause is (RetryCause.REFUSED if refused else RetryCause.DETERMINISTIC) and not item.cause.retried


def _turn_at(text: str, start: datetime):  # type: ignore[no-untyped-def]
    from habitus.behavior.fusion.lanes.session import SessionMessage, SessionMessageRole

    messages = (
        SessionMessage(0, start, SessionMessageRole.PROMPT, text),
        SessionMessage(1, start + timedelta(minutes=2), SessionMessageRole.COMPLETION, "好的"),
    )
    (turn,) = split_turns(f"c-{text}", messages)
    return turn


def test_a_turn_goes_to_the_backlog_under_the_subjects_local_day(tmp_path: Path) -> None:
    from habitus.foundation.lifecycle import DeterministicFailure

    stores = Stores(tmp_path)
    session, _provider = lane(stores, [])

    async def broken(_turn, _reminders=()):  # type: ignore[no-untyped-def]
        raise DeterministicFailure("input exceeds the limit")

    session.describer.describe = broken  # type: ignore[method-assign]
    asyncio.run(session.consume((_turn_at("凌晨的一轮", datetime(2026, 10, 19, 20, 0, tzinfo=UTC)),)))

    (item,) = stores.backlog.snapshot().items
    assert item.day == date(2026, 10, 20)


def test_the_identity_of_an_unreadable_judgement_does_not_depend_on_when_it_is_written(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    recorder = stores.recorder()
    turn = _turn_at("超长的一轮", datetime(2026, 10, 20, 2, 0, tzinfo=UTC))
    first = recorder.record_error(turn)
    stores.now = stores.now + timedelta(hours=5)
    assert recorder.record_error(turn) == first


@pytest.mark.parametrize("error", MODEL_UNAVAILABLE)
def test_a_turn_the_model_cannot_take_now_is_unreadable_and_kept_for_the_generation_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    stores = Stores(tmp_path)
    session, provider = lane(stores, [description()])
    real = session.describer.describe

    async def unavailable(_turn, _reminders=()):
        if error is ModelCircuitOpenError:
            raise ModelCircuitOpenError("paused", opened_by=ModelErrorKind.QUOTA, retry_after_seconds=60.0)
        raise error("quota exhausted")

    monkeypatch.setattr(session.describer, "describe", unavailable)
    turn = _turn()

    (outcome,) = asyncio.run(session.consume((turn,)))

    assert outcome.disposition is TurnDisposition.ERROR
    (judgement,) = stores.judgements.list()
    assert judgement["behavior"] is None and judgement["judgement_id"] == outcome.judgement_id
    assert stores.recorder().is_recorded(turn)
    (item,) = stores.backlog.snapshot().items
    assert (item.kind, item.cause) == (RetryKind.TURN, RetryCause.UNAVAILABLE)
    assert decode_turn(item.payload) == turn

    monkeypatch.setattr(session.describer, "describe", real)
    retried = asyncio.run(session.retry(decode_turn(item.payload)))
    assert retried.disposition is TurnDisposition.RECORDED and provider.calls == 1
    assert sorted((judgement["behavior"] is None) for judgement in stores.judgements.list()) == [False, True]


def test_retry_without_commit_runs_shadow_and_commits_on_retried_or_discards_on_withdraw(tmp_path: Path) -> None:
    class _LifecyclePicker:
        def __init__(self) -> None:
            self.events: list[tuple[str, str]] = []

        async def pick_turn(self, *, turn_id: str | None = None, **_kwargs: object) -> str:
            self.events.append(("pick", str(turn_id)))
            return "s-k0001"

        def commit_thread(self, turn_id: str) -> None:
            self.events.append(("commit", turn_id))

        def discard_thread(self, turn_id: str) -> None:
            self.events.append(("discard", turn_id))

        async def run_shadow(self, turn_id: str) -> None:
            self.events.append(("shadow", turn_id))

    stores = Stores(tmp_path)
    picker = _LifecyclePicker()
    session, _provider = lane(stores, [description(), description()], picker=picker)
    turn_ok = _turn()
    asyncio.run(session.abandon((turn_ok,), reason="down"))
    picker.events.clear()

    asyncio.run(session.retry(turn_ok, commit=False))
    assert picker.events == [("pick", turn_ok.key), ("shadow", turn_ok.key)]
    assert session.retried(turn_ok) is True
    assert picker.events == [("pick", turn_ok.key), ("shadow", turn_ok.key), ("commit", turn_ok.key)]

    turn_drop = _turn_at("被撤回的一轮", datetime(2026, 10, 20, 3, 0, tzinfo=UTC))
    asyncio.run(session.abandon((turn_drop,), reason="down"))
    picker.events.clear()
    asyncio.run(session.retry(turn_drop, commit=False))
    assert picker.events == [("pick", turn_drop.key), ("shadow", turn_drop.key)]
    session.withdraw(turn_drop)
    assert picker.events == [("pick", turn_drop.key), ("shadow", turn_drop.key), ("discard", turn_drop.key)]
