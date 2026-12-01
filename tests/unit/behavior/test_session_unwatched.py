"""会话一支的「未观测」（实时化方案第 6 节）：系统没在跑的那一段写成一条空判断（依据 ``unobserved``、两条凭据、回执照常），
身份由起止派生、重写幂等，归约认成「未观测」空白。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from habitus.behavior.fusion.lanes.session import SessionUnwatchedRecorder, judge_unwatched
from habitus.behavior.fusion.lanes.session.protocol import SESSION_PROTOCOL
from habitus.behavior.fusion.lanes.session.recorder import session_observer
from habitus.behavior.observation import BehaviorObservation, BehaviorObservationBatch, BehaviorObservationEnvelope
from habitus.behavior.reduction.ledger import BehaviorReductionLedger
from habitus.behavior.reduction.payloads import UNOBSERVED_GAP_KIND, gap_kind_of
from habitus.behavior.reduction.pending import pending_judgements
from tests.unit.behavior.session_fixtures import SUBJECT, ZONE, Stores, at


def test_an_unwatched_span_is_one_empty_judgement_the_reduction_reads_as_unobserved(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    recorder = SessionUnwatchedRecorder(
        observations=stores.observations,
        judgements=stores.judgements,
        receipts=stores.receipts,
        coverage=stores.coverage,
        primary_subject=SUBJECT,
        zone=ZONE,
        clock=lambda: stores.now,
    )
    first = recorder.record(at(0), at(240))
    assert first is not None
    (payload,) = stores.judgements.list()
    assert payload["behavior"] is None and payload["status_basis"] == "unobserved"
    assert len(payload["observation_ids"]) == 2  # 这一段的开头与结尾
    assert recorder.record(at(0), at(240)) is None and len(stores.judgements.list()) == 1  # 写完过：不再写
    (gap,) = pending_judgements(stores.judgements, BehaviorReductionLedger(tmp_path / "reduction")).gaps
    assert gap_kind_of(gap) == UNOBSERVED_GAP_KIND and gap.started_at == at(0) and gap.last_observed_at == at(240)
    with pytest.raises(ValueError):
        recorder.record(at(10), at(10))


# ── 补完写到一半的「未观测」（裁定 121）──

SEAMS = ("put", "put_payload", "receipts", "coverage")


def _recorder(stores: Stores, zone: object = ZONE) -> SessionUnwatchedRecorder:
    return SessionUnwatchedRecorder(
        observations=stores.observations,
        judgements=stores.judgements,
        receipts=stores.receipts,
        coverage=stores.coverage,
        primary_subject=SUBJECT,
        zone=zone,  # type: ignore[arg-type]
        clock=lambda: stores.now,
    )


def _broken(stores: Stores, monkeypatch: pytest.MonkeyPatch, seam: str) -> None:
    target = {
        "put": (stores.observations, "put"),
        "put_payload": (stores.judgements, "put_payload"),
        "receipts": (stores.receipts, "put"),
        "coverage": (stores.coverage, "record"),
    }[seam]

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError(f"broken at {seam}")

    monkeypatch.setattr(*target, fail)


@pytest.mark.parametrize("seam", SEAMS)
def test_complete_finishes_a_half_written_span_from_the_stored_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seam: str
) -> None:
    stores = Stores(tmp_path)
    recorder = _recorder(stores)
    with monkeypatch.context() as patch:
        _broken(stores, patch, seam)
        with pytest.raises(OSError):
            recorder.record(at(0), at(240))
    stores.now = at(300)
    done = recorder.complete()
    if seam == "put":
        assert done == ()  # 什么都没落：没有要补的
        return
    assert [(start.astimezone(ZONE), end.astimezone(ZONE)) for start, end in done] == [(at(0), at(240))]
    (payload,) = stores.judgements.list()
    assert payload["status_basis"] == "unobserved"
    covered = stores.coverage.covered_observation_ids()
    assert set(payload["observation_ids"]) <= covered
    assert recorder.complete() == ()  # 补完了：下一次没有要补的
    assert recorder.record(at(0), at(240)) is None


def test_complete_reuses_the_stored_envelope_after_the_zone_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = Stores(tmp_path)
    with monkeypatch.context() as patch:
        _broken(stores, patch, "put_payload")
        with pytest.raises(OSError):
            _recorder(stores).record(at(0), at(240))
    moved = _recorder(stores, ZoneInfo("Asia/Tokyo"))
    stores.now = at(300)
    (span,) = moved.complete()  # 不抛 delivery_id conflicts
    assert span == (at(0), at(240))
    assert len(stores.observations.list()) == 1 and len(stores.judgements.list()) == 1


def test_complete_leaves_other_writers_envelopes_alone(tmp_path: Path) -> None:
    """会话的一轮写到一半（只落了凭据）：观察者不是 ``system:unwatched``，补完不认它，原样留着。"""

    stores = Stores(tmp_path)
    observer = session_observer("conv-x")
    evidence = BehaviorObservation.create(
        observer_id=observer,
        occurred_at=at(0),
        available_at=at(0),
        modality="session",
        semantics="一轮",
        participants=[SUBJECT],
        knowledge_state="observed",
        confidence=1.0,
        evidence_refs=["unwatched#x#y"],
        config=stores.observations.config,
    )
    stores.observations.put(
        BehaviorObservationEnvelope.create(
            observer_id=observer,
            protocol=SESSION_PROTOCOL,
            batch=BehaviorObservationBatch(observer_id=observer, observations=(evidence,)),
            delivery_id="a" * 64,
            recorded_at=at(0),
            config=stores.observations.config,
        )
    )
    assert _recorder(stores).complete() == ()
    assert not stores.judgements.list() and len(stores.observations.list()) == 1


# ── 判法（纯函数）──

TOLERANCE = timedelta(minutes=30)
NOW = datetime(2026, 4, 14, 8, 0, tzinfo=ZONE)


def test_nothing_known_is_a_first_start_that_writes_no_span() -> None:
    verdict = judge_unwatched(NOW, filed=None, finished=None, completed=(), tolerance=TOLERANCE)
    assert verdict.span is None and verdict.mark == NOW


@pytest.mark.parametrize("source", ["filed", "finished", "completed"])
def test_any_one_of_the_three_is_where_watching_is_known_to_reach(source: str) -> None:
    since = NOW - timedelta(hours=10)
    kwargs: dict[str, object] = {"filed": None, "finished": None, "completed": ()}
    kwargs[source] = (since,) if source == "completed" else since
    verdict = judge_unwatched(NOW, tolerance=TOLERANCE, **kwargs)  # type: ignore[arg-type]
    assert verdict.span == (since, NOW) and verdict.mark == NOW


@pytest.mark.parametrize("latest", ["filed", "finished", "completed"])
def test_the_latest_of_the_three_wins(latest: str) -> None:
    early, late = NOW - timedelta(hours=10), NOW - timedelta(hours=1)
    values = {"filed": early, "finished": early, "completed": early}
    values[latest] = late
    verdict = judge_unwatched(
        NOW,
        filed=values["filed"],
        finished=values["finished"],
        completed=(values["completed"],),
        tolerance=TOLERANCE,
    )
    assert verdict.span == (late, NOW)


def test_exactly_the_tolerance_or_a_clock_behind_writes_nothing_and_never_moves_the_mark_back() -> None:
    edge = judge_unwatched(NOW, filed=NOW - TOLERANCE, finished=None, completed=(), tolerance=TOLERANCE)
    assert edge.span is None and edge.mark == NOW
    over = judge_unwatched(
        NOW + timedelta(microseconds=1), filed=NOW - TOLERANCE, finished=None, completed=(), tolerance=TOLERANCE
    )
    assert over.span == (NOW - TOLERANCE, NOW + timedelta(microseconds=1))
    ahead = NOW + timedelta(seconds=2)
    behind = judge_unwatched(NOW, filed=ahead, finished=None, completed=(), tolerance=TOLERANCE)
    assert behind.span is None and behind.mark == ahead
    quiet = judge_unwatched(NOW, filed=None, finished=NOW - timedelta(minutes=5), completed=(), tolerance=TOLERANCE)
    assert quiet.span is None and quiet.mark == NOW
