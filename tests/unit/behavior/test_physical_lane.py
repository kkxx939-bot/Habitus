from __future__ import annotations

import copy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.fusion.lanes.physical import (
    PHYSICAL_FUSION_VERSION,
    PHYSICAL_PROTOCOL,
    CoverageState,
    PhysicalDeliveryError,
    PhysicalLane,
    PhysicalSegmentLedger,
    PhysicalSegmentRecorder,
    UnitDisposition,
    parse_delivery,
    physical_observer,
)
from tests.unit.behavior.session_fixtures import SUBJECT, Stores

DAY = "2026-10-11"


def moment(clock: str) -> str:
    return f"{DAY}T{clock}+08:00"


def delivery(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "source": "physical/s12",
        "device": "watch-01",
        "delivery_id": "delivery-0001",
        "sent_at": moment("22:05:00"),
        "segments": [
            {"id": "seg-000812", "behavior": "洗手", "started_at": moment("09:12:03"), "ended_at": moment("09:12:41")},
            {
                "id": "seg-000813",
                "behavior": "跑步",
                "started_at": moment("18:30:10"),
                "ended_at": moment("19:02:44"),
                "facts": ["3.2 公里"],
            },
        ],
        "coverage": [
            {"started_at": moment("07:40:00"), "ended_at": moment("13:05:00"), "state": "observing"},
            {"started_at": moment("13:05:00"), "ended_at": moment("14:20:00"), "state": "charging"},
            {"started_at": moment("14:20:00"), "ended_at": moment("22:00:00"), "state": "observing"},
        ],
    }
    body.update(changes)
    return body


def edited(path: tuple[Any, ...], value: Any) -> dict[str, Any]:
    body = copy.deepcopy(delivery())
    target: Any = body
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return body


def wired(tmp_path: Path) -> tuple[PhysicalLane, Stores]:
    stores = Stores(tmp_path)
    stores.now = datetime.fromisoformat(moment("22:10:00"))
    recorder = PhysicalSegmentRecorder(
        observations=stores.observations,
        judgements=stores.judgements,
        receipts=stores.receipts,
        coverage=stores.coverage,
        ledger=PhysicalSegmentLedger(tmp_path),
        primary_subject=SUBJECT,
        clock=lambda: stores.now,
    )
    return PhysicalLane(recorder, max_backfill_days=7), stores


def readable(stores: Stores) -> list[dict[str, Any]]:
    return [item for item in stores.judgements.list() if item["behavior"] is not None]


def blanks(stores: Stores) -> list[dict[str, Any]]:
    return [item for item in stores.judgements.list() if item["behavior"] is None]


def test_a_delivery_that_keeps_the_contract_is_read_as_is() -> None:
    parsed = parse_delivery(delivery())
    assert [item.behavior for item in parsed.segments] == ["洗手", "跑步"]
    assert parsed.segments[1].facts == ("3.2 公里",)
    assert [item.state for item in parsed.gaps] == [CoverageState.CHARGING]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (delivery(source="session/claude"), "not a physical-lane delivery"),
        (edited(("segments", 0, "heart_rate"), 92), "outside the contract"),
        (edited(("segments", 0, "confidence"), 0.83), "outside the contract"),
        (delivery(model_version="rf-3"), "outside the contract"),
        (edited(("segments", 0, "started_at"), f"{DAY}T09:12:03"), "must carry its UTC offset"),
        (edited(("segments", 0, "ended_at"), moment("09:00:00")), "ends before it starts"),
        (edited(("segments", 1, "started_at"), moment("09:12:30")), "must not overlap"),
        (edited(("segments", 0, "started_at"), moment("07:00:00")), "outside the observed coverage"),
        (edited(("segments", 1, "started_at"), moment("13:30:00")), "outside the observed coverage"),
        (edited(("coverage", 2, "started_at"), moment("14:30:00")), "must be contiguous"),
        (edited(("coverage", 1, "state"), "asleep"), "not a known coverage state"),
        (edited(("segments", 1, "id"), "seg-000812"), "must be unique"),
        (
            edited(
                ("segments", 0),
                {"id": "z", "behavior": "洗手", "started_at": moment("13:05:00"), "ended_at": moment("13:05:00")},
            ),
            "outside the observed coverage",
        ),
        (delivery(sent_at=moment("18:40:00")), "had not ended"),
        (delivery(device="w" * 300), "at most 120 characters"),
        (edited(("segments", 0, "id"), "s" * 600), "at most 200 characters"),
        (delivery(device="watch\x00"), "printable text"),
        (edited(("segments", 0, "behavior"), "  "), "must be non-empty text"),
    ],
)
def test_a_delivery_that_breaks_the_contract_is_refused_whole(body: dict[str, Any], message: str) -> None:
    with pytest.raises(PhysicalDeliveryError, match=message):
        parse_delivery(body)


def test_a_segment_may_run_across_two_adjoining_observed_spans() -> None:
    body = delivery(
        coverage=[
            {"started_at": moment("07:40:00"), "ended_at": moment("09:12:20"), "state": "observing"},
            {"started_at": moment("09:12:20"), "ended_at": moment("22:00:00"), "state": "observing"},
        ]
    )
    assert len(parse_delivery(body).segments) == 2


def test_two_behaviours_may_meet_at_the_same_instant() -> None:
    body = delivery(
        segments=[
            {"id": "a", "behavior": "吃饭", "started_at": moment("12:10:00"), "ended_at": moment("12:35:00")},
            {"id": "b", "behavior": "接电话", "started_at": moment("12:35:00"), "ended_at": moment("12:41:00")},
        ]
    )
    assert [item.behavior for item in parse_delivery(body).segments] == ["吃饭", "接电话"]


def test_each_segment_becomes_one_judgement_that_only_restates_what_upstream_said(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    outcomes = lane.consume(parse_delivery(delivery()))

    assert [item.disposition for item in outcomes] == [UnitDisposition.RECORDED] * 3
    wash, run = sorted(readable(stores), key=lambda item: item["started_at"])
    assert wash["behavior"] == "洗手"
    assert wash["summary"] == "洗手，09:12–09:12"
    assert run["summary"] == "跑步，18:30–19:02；3.2 公里"
    assert (wash["goal"], wash["basis"]) == (None, [])
    assert "relations" not in wash
    assert wash["started_at"].startswith(f"{DAY}T09:12:03")
    assert wash["last_observed_at"].startswith(f"{DAY}T09:12:41")
    assert wash["subjects"] == [SUBJECT]
    assert wash["fusion_version"] == PHYSICAL_FUSION_VERSION
    assert (wash["status"], wash["status_basis"]) == ("completed", "observed")


def test_a_behaviour_keeps_the_local_time_of_where_it_happened(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    body = {
        "source": "physical/s12",
        "device": "watch-01",
        "delivery_id": "tokyo",
        "sent_at": "2026-10-12T08:00:00+09:00",
        "segments": [
            {
                "id": "t1",
                "behavior": "洗手",
                "started_at": "2026-10-12T00:30:00+09:00",
                "ended_at": "2026-10-12T00:31:00+09:00",
            }
        ],
        "coverage": [
            {"started_at": "2026-10-12T00:00:00+09:00", "ended_at": "2026-10-12T07:00:00+09:00", "state": "observing"}
        ],
    }
    stores.now = datetime.fromisoformat("2026-10-12T08:05:00+09:00")
    lane.consume(parse_delivery(body))
    (wash,) = readable(stores)
    assert wash["started_at"] == "2026-10-12T00:30:00.000000+09:00"
    assert wash["summary"] == "洗手，00:30–00:31"


def test_the_evidence_names_the_device_and_the_segment_and_nothing_raw(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    envelopes = stores.observations.list()
    assert {item.protocol for item in envelopes} == {PHYSICAL_PROTOCOL}
    assert {item.observer_id for item in envelopes} == {physical_observer("watch-01")}
    refs = {ref for item in envelopes for observation in item.batch.observations for ref in observation.evidence_refs}
    assert "watch-01#segment#seg-000812" in refs


def test_time_nobody_was_watching_becomes_a_blank_not_a_behaviour(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    (blank,) = blanks(stores)
    assert blank["started_at"].startswith(f"{DAY}T13:05:00")
    assert blank["last_observed_at"].startswith(f"{DAY}T14:20:00")
    assert blank["subjects"] == []
    assert blank["summary"] is None


def test_watched_time_with_no_segment_writes_nothing(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery(segments=[])))
    assert readable(stores) == []
    assert len(blanks(stores)) == 1


def test_path_symbols_in_a_behaviour_are_replaced_the_same_way_every_time(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(edited(("segments", 0, "behavior"), "洗手/擦手")))
    assert "洗手 擦手" in {item["behavior"] for item in readable(stores)}


def test_a_behaviour_that_cannot_be_a_name_is_left_out_and_the_rest_still_lands(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    outcomes = lane.consume(parse_delivery(edited(("segments", 0, "behavior"), "..")))
    assert outcomes[0].disposition is UnitDisposition.UNUSABLE_NAME
    assert [item["behavior"] for item in readable(stores)] == ["跑步"]


def test_the_same_segment_sent_again_in_another_delivery_is_not_written_twice(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    stores.now += timedelta(hours=3)
    again = lane.consume(parse_delivery(delivery(delivery_id="delivery-0002", sent_at=moment("23:59:00"))))

    assert {item.disposition for item in again} == {UnitDisposition.ALREADY_RECORDED}
    assert len(readable(stores)) == 2
    assert len(blanks(stores)) == 1


def test_a_segment_changed_after_it_was_sent_is_refused(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    renamed = lane.consume(parse_delivery(edited(("segments", 0, "behavior"), "洗碗")))
    moved = lane.consume(parse_delivery(edited(("segments", 0, "ended_at"), moment("09:13:30"))))

    assert renamed[0].disposition is UnitDisposition.REVISION_REJECTED
    assert moved[0].disposition is UnitDisposition.REVISION_REJECTED
    assert sorted(item["behavior"] for item in readable(stores)) == ["洗手", "跑步"]


def test_what_counts_as_the_same_segment_depends_only_on_what_upstream_sent(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    lane.recorder.primary_subject = "改了名字的主体"
    again = lane.consume(parse_delivery(delivery(delivery_id="delivery-0002")))
    assert {item.disposition for item in again} == {UnitDisposition.ALREADY_RECORDED}
    changed = lane.consume(parse_delivery(edited(("segments", 1, "facts"), ["4.0 公里"])))
    assert changed[1].disposition is UnitDisposition.REVISION_REJECTED


def test_the_same_delivery_arriving_twice_at_once_is_written_once(tmp_path: Path) -> None:
    import threading

    lane, stores = wired(tmp_path)
    results: list[set[UnitDisposition]] = []

    def send() -> None:
        results.append({item.disposition for item in lane.consume(parse_delivery(delivery()))})

    threads = [threading.Thread(target=send) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(len(item) for item in results) == [1, 1, 1, 1]
    assert results.count({UnitDisposition.RECORDED}) == 1
    assert len(readable(stores)) == 2 and len(blanks(stores)) == 1


def later(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "source": "physical/s12",
        "device": "watch-01",
        "delivery_id": "delivery-later",
        "sent_at": moment("23:30:00"),
        "segments": [],
        "coverage": [],
    }
    body.update(changes)
    return body


def test_a_behaviour_inside_time_already_recorded_as_unobserved_is_refused(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    contradicting = later(
        segments=[{"id": "x1", "behavior": "洗手", "started_at": moment("13:30:00"), "ended_at": moment("13:30:40")}],
        coverage=[{"started_at": moment("13:00:00"), "ended_at": moment("15:00:00"), "state": "observing"}],
    )
    with pytest.raises(PhysicalDeliveryError, match="already recorded as unobserved"):
        lane.consume(parse_delivery(contradicting))
    assert sorted(item["behavior"] for item in readable(stores)) == ["洗手", "跑步"]


def test_a_behaviour_overlapping_one_already_recorded_under_another_id_is_refused(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    observed = [{"started_at": moment("07:40:00"), "ended_at": moment("13:05:00"), "state": "observing"}]
    same_again = later(
        segments=[
            {"id": "new-id", "behavior": "洗手", "started_at": moment("09:12:03"), "ended_at": moment("09:12:41")}
        ],
        coverage=observed,
    )
    with pytest.raises(PhysicalDeliveryError, match="overlaps a segment already recorded"):
        lane.consume(parse_delivery(same_again))
    touching = later(
        delivery_id="delivery-touching",
        segments=[{"id": "next", "behavior": "擦手", "started_at": moment("09:12:41"), "ended_at": moment("09:13:00")}],
        coverage=observed,
    )
    assert [item.disposition for item in lane.consume(parse_delivery(touching))] == [UnitDisposition.RECORDED]
    assert sorted(item["behavior"] for item in readable(stores)) == ["擦手", "洗手", "跑步"]


def test_unobserved_time_over_a_behaviour_already_recorded_is_refused(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    contradicting = later(
        coverage=[{"started_at": moment("09:00:00"), "ended_at": moment("09:30:00"), "state": "no_data"}]
    )
    with pytest.raises(PhysicalDeliveryError, match="covers the start of a segment"):
        lane.consume(parse_delivery(contradicting))
    assert len(blanks(stores)) == 1


def test_unobserved_time_reported_twice_is_recorded_as_its_union(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    longer = later(coverage=[{"started_at": moment("13:03:00"), "ended_at": moment("15:00:00"), "state": "charging"}])
    (outcome,) = lane.consume(parse_delivery(longer))
    assert outcome.disposition is UnitDisposition.RECORDED
    spans = sorted((item["started_at"][11:19], item["last_observed_at"][11:19]) for item in blanks(stores))
    assert spans == [("13:03:00", "13:05:00"), ("13:05:00", "14:20:00"), ("14:20:00", "15:00:00")]
    same = later(
        delivery_id="delivery-again",
        coverage=[
            {"started_at": "2026-10-11T05:05:00+00:00", "ended_at": "2026-10-11T06:20:00+00:00", "state": "not_worn"}
        ],
    )
    (outcome,) = lane.consume(parse_delivery(same))
    assert outcome.disposition is UnitDisposition.ALREADY_RECORDED
    assert len(blanks(stores)) == 3


def test_resends_and_revisions_are_still_recognised_after_the_evidence_is_released(tmp_path: Path) -> None:
    import shutil

    from habitus.behavior.fusion.lanes.physical.model import PhysicalDeliveryError

    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    for envelope in stores.observations.list():
        stores.observations.discard(envelope.source_id)
    stores.now += timedelta(days=6)
    shutil.rmtree(tmp_path / "fusion" / "coverage")

    resent = lane.consume(parse_delivery(delivery(delivery_id="delivery-late")))
    revised = lane.consume(parse_delivery(edited(("segments", 0, "behavior"), "洗脸")))

    assert {item.disposition for item in resent} == {UnitDisposition.ALREADY_RECORDED}
    assert revised[0].disposition is UnitDisposition.REVISION_REJECTED
    assert sorted(item["behavior"] for item in readable(stores)) == ["洗手", "跑步"]
    stores.now += timedelta(days=24)
    with pytest.raises(PhysicalDeliveryError, match="backfill"):
        lane.consume(parse_delivery(delivery(delivery_id="delivery-far-too-late")))


def test_the_ledger_forgets_whole_utc_days_past_the_backfill_span(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    ledger = lane.recorder.ledger
    segment_days = [path.name for path in (tmp_path / "fusion" / "physical" / "segments").iterdir() if path.is_dir()]
    assert segment_days == [DAY]
    assert ledger.expire(stores.now + timedelta(days=8), backfill_days=7) == 0
    removed = ledger.expire(stores.now + timedelta(days=9), backfill_days=7)
    assert removed >= 2
    assert not any((tmp_path / "fusion" / "physical" / "segments").iterdir())


def test_a_delivery_that_arrives_days_late_lands_on_the_day_it_happened(tmp_path: Path) -> None:
    lane, stores = wired(tmp_path)
    stores.now += timedelta(days=3)
    lane.consume(parse_delivery(delivery()))
    assert all(item["started_at"].startswith(DAY) for item in stores.judgements.list())


@pytest.mark.parametrize("crash_at", ["judgements.put_payload", "receipts.put", "coverage.record"])
def test_a_segment_interrupted_halfway_is_finished_not_written_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_at: str
) -> None:
    lane, stores = wired(tmp_path)
    store, method = crash_at.split(".")

    def crash(*_: object, **__: object) -> None:
        raise RuntimeError("进程崩溃")

    with monkeypatch.context() as patched:
        patched.setattr(getattr(stores, store), method, crash)
        with pytest.raises(RuntimeError):
            lane.consume(parse_delivery(delivery()))

    stores.now += timedelta(minutes=7)
    lane.consume(parse_delivery(delivery()))

    assert sorted(item["behavior"] for item in readable(stores)) == ["洗手", "跑步"]
    assert len(blanks(stores)) == 1
    assert len(stores.receipts.list()) == 3
    assert {item.disposition for item in lane.consume(parse_delivery(delivery()))} == {UnitDisposition.ALREADY_RECORDED}


def test_a_segment_interrupted_before_a_rule_upgrade_is_finished_under_the_version_it_was_written_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from habitus.behavior.fusion.lanes.physical import recorder as recorder_module

    lane, stores = wired(tmp_path)

    def crash(*_: object) -> None:
        raise RuntimeError("进程崩溃")

    with monkeypatch.context() as patched:
        patched.setattr(stores.receipts, "put", crash)
        with pytest.raises(RuntimeError):
            lane.consume(parse_delivery(delivery()))
    monkeypatch.setattr(recorder_module, "PHYSICAL_FUSION_VERSION", f"{PHYSICAL_FUSION_VERSION}+upgraded")
    stores.now += timedelta(minutes=7)

    outcomes = lane.consume(parse_delivery(delivery()))

    assert outcomes[0].disposition is UnitDisposition.ALREADY_RECORDED
    (wash,) = [item for item in readable(stores) if item["behavior"] == "洗手"]
    assert wash["fusion_version"] == PHYSICAL_FUSION_VERSION
    assert sorted(item["behavior"] for item in readable(stores)) == ["洗手", "跑步"]


def test_a_revision_of_a_segment_whose_ledger_entry_was_lost_is_refused_after_its_evidence_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, stores = wired(tmp_path)
    ledger = lane.recorder.ledger
    accept = ledger.accept

    def crash_on_the_first_segment(device: str, key: str, digest: str, span: Any) -> None:
        if key == "segment#seg-000812":
            raise RuntimeError("进程崩溃")
        accept(device, key, digest, span)

    with monkeypatch.context() as patched:
        patched.setattr(ledger, "accept", crash_on_the_first_segment)
        with pytest.raises(RuntimeError):
            lane.consume(parse_delivery(delivery()))
    for envelope in stores.observations.list():
        stores.observations.discard(envelope.source_id)

    revised = edited(("segments", 0, "behavior"), "洗脸")
    revised["delivery_id"] = "delivery-0002"
    outcomes = lane.consume(parse_delivery(revised))

    assert outcomes[0].disposition is UnitDisposition.REVISION_REJECTED
    assert sorted(item["behavior"] for item in readable(stores)) == ["洗手", "跑步"]


def test_a_half_written_segment_that_upstream_then_corrects_is_replaced_not_left_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, stores = wired(tmp_path)

    def crash(*_: object) -> None:
        raise RuntimeError("进程崩溃")

    with monkeypatch.context() as patched:
        patched.setattr(stores.receipts, "put", crash)
        with pytest.raises(RuntimeError):
            lane.consume(parse_delivery(delivery()))

    corrected = edited(("segments", 0, "ended_at"), moment("09:13:30"))
    outcomes = lane.consume(parse_delivery(corrected))

    assert outcomes[0].disposition is UnitDisposition.RECORDED
    (wash,) = [item for item in readable(stores) if item["behavior"] == "洗手"]
    assert wash["last_observed_at"].startswith(f"{DAY}T09:13:30")
    covered = stores.coverage.covered_observation_ids()
    stored = {item.observation_id for envelope in stores.observations.list() for item in envelope.batch.observations}
    assert stored <= covered


@pytest.mark.parametrize("facts", [["🏃‍♂️ 3.2 公里"], ["3.2​公里"], ["配速 \x1b[31m5:30\x1b[0m"]])
def test_facts_the_tree_could_not_hold_are_refused_at_the_door(facts: list[str]) -> None:
    with pytest.raises(PhysicalDeliveryError, match="plain text"):
        parse_delivery(edited(("segments", 1, "facts"), facts))


@pytest.mark.parametrize("together", [True, False])
def test_two_zero_length_segments_at_the_same_instant_are_refused_however_they_are_sent(
    tmp_path: Path, together: bool
) -> None:
    first = {"id": "z1", "behavior": "按按钮", "started_at": moment("09:12:03"), "ended_at": moment("09:12:03")}
    second = {"id": "z2", "behavior": "按开关", "started_at": moment("09:12:03"), "ended_at": moment("09:12:03")}
    if together:
        with pytest.raises(PhysicalDeliveryError, match="must not overlap"):
            parse_delivery(delivery(segments=[first, second]))
        return
    lane, _stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery(segments=[first])))
    observed = [{"started_at": moment("07:40:00"), "ended_at": moment("13:05:00"), "state": "observing"}]
    with pytest.raises(PhysicalDeliveryError, match="overlaps a segment already recorded"):
        lane.consume(parse_delivery(later(segments=[second], coverage=observed)))


def _cover(*spans: tuple[str, str, str]) -> list[dict[str, Any]]:
    return [{"started_at": moment(start), "ended_at": moment(end), "state": state} for start, end, state in spans]


def test_an_unobserved_span_across_utc_midnight_still_blocks_a_later_behaviour_inside_it(tmp_path: Path) -> None:
    lane, _stores = wired(tmp_path)
    first = delivery(
        segments=[],
        coverage=_cover(
            ("06:00:00", "07:00:00", "observing"),
            ("07:00:00", "10:00:00", "not_worn"),
            ("10:00:00", "12:00:00", "observing"),
        ),
    )
    lane.consume(parse_delivery(first))
    second = delivery(
        delivery_id="d-2",
        coverage=_cover(("08:30:00", "09:45:00", "observing")),
        segments=[
            {"id": "seg-x", "behavior": "喝水", "started_at": moment("09:00:00"), "ended_at": moment("09:05:00")}
        ],
    )
    with pytest.raises(PhysicalDeliveryError):
        lane.consume(parse_delivery(second))


def test_a_behaviour_starting_exactly_where_unobserved_time_starts_is_refused(tmp_path: Path) -> None:
    lane, _stores = wired(tmp_path)
    lane.consume(parse_delivery(delivery()))
    second = delivery(
        delivery_id="d-2",
        coverage=_cover(("13:05:00", "13:30:00", "observing")),
        segments=[
            {"id": "seg-y", "behavior": "喝水", "started_at": moment("13:05:00"), "ended_at": moment("13:06:00")}
        ],
    )
    with pytest.raises(PhysicalDeliveryError):
        lane.consume(parse_delivery(second))


def test_a_segment_resent_after_a_crash_before_the_ledger_and_its_release_is_not_written_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, stores = wired(tmp_path)
    accept = lane.recorder.ledger.accept
    calls = {"n": 0}

    def crash_once(*args: Any, **kwargs: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("killed before the ledger entry")
        accept(*args, **kwargs)

    monkeypatch.setattr(lane.recorder.ledger, "accept", crash_once)
    body = delivery(segments=delivery()["segments"][:1], coverage=_cover(("07:40:00", "13:05:00", "observing")))
    with pytest.raises(OSError):
        lane.consume(parse_delivery(body))
    for item in list(stores.judgements.list()):
        stores.judgements.discard(item["judgement_id"])
    for envelope in list(stores.observations.list()):
        stores.observations.discard(envelope.source_id)

    outcomes = lane.consume(parse_delivery(body))

    assert outcomes[0].disposition is UnitDisposition.ALREADY_RECORDED
    assert readable(stores) == []


def test_a_revision_of_a_segment_whose_ledger_entry_was_lost_is_refused_before_its_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, stores = wired(tmp_path)
    accept = lane.recorder.ledger.accept

    def crash_on_the_first_segment(device: str, key: str, digest: str, span: Any) -> None:
        if key == "segment#seg-000812":
            raise RuntimeError("进程崩溃")
        accept(device, key, digest, span)

    with monkeypatch.context() as patched:
        patched.setattr(lane.recorder.ledger, "accept", crash_on_the_first_segment)
        with pytest.raises(RuntimeError):
            lane.consume(parse_delivery(delivery()))

    outcomes = lane.consume(parse_delivery(edited(("segments", 0, "behavior"), "洗脸")))

    assert outcomes[0].disposition is UnitDisposition.REVISION_REJECTED
    assert sorted(item["behavior"] for item in readable(stores)) == ["洗手", "跑步"]
