from __future__ import annotations

import asyncio
from datetime import timedelta

from habitus.behavior.fusion.lanes.session import (
    SessionLane,
    SessionTurnDescriber,
    SessionTurnRecorder,
    TurnHandler,
    split_turns,
)
from habitus.behavior.model import BehaviorKind
from habitus.behavior.reduction.failed import ChainHandler
from habitus.behavior.retry import Reduction, RetryBranch, RetryKind, RetryStage
from tests.series_helpers import read_series
from tests.unit.behavior import session_fixtures as sf
from tests.unit.behavior.test_reduction_runner import Harness

NAME = "统计本地项目代码行数"


class Site:
    def __init__(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        self.h = Harness(tmp_path, known_kinds=(NAME,))
        self.backlog = self.h.runner.failed_chains.backlog
        self.h.now = sf.at(180)
        self.recorder = SessionTurnRecorder(
            observations=self.h.observations,
            judgements=self.h.judgements,
            receipts=self.h.receipts,
            coverage=self.h.runner.coverage,
            primary_subject=sf.SUBJECT,
            zone=sf.ZONE,
            clock=lambda: self.h.now,
        )

    def lane(self, bodies):  # type: ignore[no-untyped-def]
        chat, provider = sf.client(bodies)
        session = SessionLane(
            SessionTurnDescriber(chat, zone=sf.ZONE),
            self.recorder,
            picker=sf.FixedPicker(),
            backlog=self.backlog,
            tree=self.h.tree,
        )
        return session, provider

    def stage(self, session) -> RetryStage:  # type: ignore[no-untyped-def]
        async def reduce() -> Reduction:
            await self.h.runner.run_once()
            return Reduction.DONE

        handlers = {RetryKind.TURN: TurnHandler(session), RetryKind.CHAIN: ChainHandler(self.h.runner.failed_chains)}
        return RetryStage([RetryBranch("session", self.backlog, handlers, reduce)])

    def has_gap(self, turn) -> bool:  # type: ignore[no-untyped-def]

        start, end = turn.instructed_at, turn.completed_at
        series = read_series(self.h.tree, cutoff=end.astimezone(sf.ZONE).date() + timedelta(days=1))
        return any(gap.started_at < end and gap.ended_at > start for gap in series.gaps)

    def occurrences(self) -> list[str]:
        return [address.name for address in self.h.tree.list_addresses(BehaviorKind.OCCURRENCE)]


def _turn(text: str, start: int, conversation: str | None = None):  # type: ignore[no-untyped-def]
    (turn,) = split_turns(
        conversation or f"c-{text}",
        (sf.prompt(start, text, minutes=start), sf.reply(start + 1, "好的", minutes=start + 2)),
    )
    return turn


def _day(turn):  # type: ignore[no-untyped-def]
    return turn.instructed_at.astimezone(sf.ZONE).date()


def test_a_given_up_turn_is_recovered_by_the_generation_and_the_gap_stops_counting(tmp_path) -> None:  # type: ignore[no-untyped-def]
    site = Site(tmp_path)
    turn = _turn("统计一下行数", 0)
    day_lane, _ = site.lane([])
    asyncio.run(day_lane.abandon([turn], reason="quota"))
    assert asyncio.run(site.h.runner.run_once()).published_gaps == 1
    assert site.has_gap(turn) and site.backlog.count() == 1

    retry_lane, provider = site.lane([sf.description(NAME)])
    site.h.now = sf.at(600)
    report = asyncio.run(site.stage(retry_lane).run_once(through=_day(turn)))

    assert (report.recovered, report.taken, report.ready) == (1, 1, True)
    assert provider.calls == 1 and site.occurrences() == [NAME]
    assert not site.has_gap(turn)
    assert site.backlog.count() == 0 and site.h.judgements.list() == () and site.h.observations.list() == ()
    after = asyncio.run(site.h.runner.run_once())
    assert (after.published_occurrences, after.published_gaps) == (0, 0)


def test_a_failed_retry_does_not_pin_the_seal_once_the_original_coverage_is_gone(tmp_path) -> None:  # type: ignore[no-untyped-def]

    site = Site(tmp_path)
    site.h.runner.coverage.settled = lambda _source: True
    turn = _turn("统计一下行数", 0)
    day_lane, _ = site.lane([])
    asyncio.run(day_lane.abandon([turn], reason="quota", sources=("session-source-1",)))
    asyncio.run(site.h.runner.run_once())
    asyncio.run(site.h.runner.run_once())
    assert not site.recorder.is_recorded(turn)

    original = site.h.receipts.put

    def broken(_receipt):  # type: ignore[no-untyped-def]
        raise OSError("disk full")

    site.h.receipts.put = broken  # type: ignore[method-assign]
    retry_lane, _ = site.lane([sf.description(NAME)])
    site.h.now = sf.at(600)
    report = asyncio.run(site.stage(retry_lane).run_once(through=_day(turn)))
    assert report.deterministic == 1 and report.recovered == 0
    site.h.receipts.put = original  # type: ignore[method-assign]
    assert site.h.observations.list() == () and site.h.judgements.list() == ()

    tomorrow = _turn("再看一下", 700, conversation="c-next")
    next_lane, _ = site.lane([sf.description(NAME)])
    asyncio.run(next_lane.consume([tomorrow], sources=("session-source-2",)))
    site.h.now = sf.at(1000) + timedelta(hours=1)
    assert asyncio.run(site.h.runner.run_once()).published_occurrences == 1


def test_a_turn_whose_evidence_a_concurrent_sweep_released_mid_retry_is_not_counted_as_recovered(tmp_path) -> None:  # type: ignore[no-untyped-def]

    site = Site(tmp_path)
    turn = _turn("统计一下行数", 0)
    day_lane, _ = site.lane([])
    asyncio.run(day_lane.abandon([turn], reason="quota"))
    asyncio.run(site.h.runner.run_once())
    retry_lane, provider = site.lane([sf.description(NAME)])
    site.h.now = sf.at(600)
    original = site.h.judgements.put_payload
    raced: list[int] = []

    def put_after_a_concurrent_sweep(payload):  # type: ignore[no-untyped-def]
        if not raced:
            raced.append(1)
            asyncio.run(site.h.runner.run_once())
        return original(payload)

    site.h.judgements.put_payload = put_after_a_concurrent_sweep  # type: ignore[method-assign]
    report = asyncio.run(site.stage(retry_lane).run_once(through=_day(turn)))

    assert raced and provider.calls == 1
    assert site.occurrences() == [] and site.has_gap(turn)
    assert (report.taken, report.recovered, report.deterministic) == (1, 0, 1)
