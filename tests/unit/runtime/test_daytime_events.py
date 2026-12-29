from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from habitus.behavior.kinds.ids import Lane, missing_token
from habitus.runtime.daytime_gate import today_events
from habitus.series.reader import SeriesReader
from tests.unit.kind_ids import kind_id
from tests.unit.runtime.daytime_site import DAY, YESTERDAY, A, DaytimeSite, at
from tests.unit.scene.fixtures import Site, publish
from tests.unit.series.test_reader_days import _row

WEEKLY = kind_id("写周报")


def _site(tmp_path: Path) -> Site:
    return Site(tmp_path, now=datetime(2026, 3, 3, tzinfo=at("0:00").tzinfo))


def test_a_turn_both_on_the_tree_and_still_unsealed_counts_once(tmp_path: Path) -> None:
    site = _site(tmp_path)
    publish(site.behavior_tree, DAY, "写周报", 9, 0, kind="写周报", chain_digest="a" * 64)
    tree, chains = SeriesReader(site.behavior_tree).read_days([YESTERDAY, DAY])

    events = today_events(
        [_row(WEEKLY, "a" * 64, 9, day=DAY)], tree, chains, resolve=None, parents={}, days=(YESTERDAY, DAY)
    )

    assert [(event.word, event.started_at) for event in events] == [(WEEKLY, at("9:00"))]


def test_a_skipped_twin_on_the_tree_still_drops_the_unsealed_judgement(tmp_path: Path) -> None:
    site = _site(tmp_path)
    publish(site.behavior_tree, DAY, "写周报", 9, 0, kind="写周报", chain_digest="b" * 64)
    publish(site.behavior_tree, DAY, "写周报-2", 9, 0, kind="写周报", chain_digest="a" * 64, original_name="写周报")
    tree, chains = SeriesReader(site.behavior_tree).read_days([DAY])

    events = today_events([_row(WEEKLY, "a" * 64, 9, day=DAY)], tree, chains, resolve=None, parents={}, days=(DAY,))

    assert len(events) == 1


def test_two_different_things_starting_at_the_same_moment_both_stay(tmp_path: Path) -> None:
    site = _site(tmp_path)
    publish(site.behavior_tree, DAY, "写周报", 9, 0, kind="写周报", chain_digest="a" * 64)
    tree, chains = SeriesReader(site.behavior_tree).read_days([DAY])
    other = kind_id("写方案")

    events = today_events([_row(other, "c" * 64, 9, day=DAY)], tree, chains, resolve=None, parents={}, days=(DAY,))

    assert sorted(event.word for event in events) == sorted([WEEKLY, other])


def test_only_the_two_days_are_kept_and_parents_come_from_the_mapping(tmp_path: Path) -> None:
    site = _site(tmp_path)
    tree, chains = SeriesReader(site.behavior_tree).read_days([YESTERDAY, DAY])
    rows = [
        _row(WEEKLY, "a" * 64, 9, day=DAY),
        _row(WEEKLY, "b" * 64, 9, day=DAY - timedelta(days=5)),
    ]

    (event,) = today_events(
        rows, tree, chains, resolve=None, parents={WEEKLY: ("s-k0001", WEEKLY)}, days=(YESTERDAY, DAY)
    )

    assert event.parents == ("s-k0001",) and event.reminded is False


def test_the_bridge_hands_over_plain_values_of_unsealed_worded_judgements(tmp_path: Path) -> None:
    site = DaytimeSite(tmp_path)
    try:
        site.record(at("8:00"), at("8:05"), A)
        site.record(at("9:00"), at("9:05"), None)
        bridge = site.hook.unsealed

        rows = bridge.worded()

        assert [row["kind_token"] for row in rows] == [A, missing_token(Lane.SESSION)]
        first = rows[0]
        assert set(first) == {"chain_digest", "name", "summary", "started_at", "last_observed_at", "kind_token"}
        assert first["started_at"] == at("8:00") and first["last_observed_at"] == at("8:05")
        for value in first.values():
            assert isinstance(value, str | datetime)
        site.reduce()
        assert bridge.worded() == ()
        tree, chains = SeriesReader(site.session.tree).read_days([DAY])
        assert first["chain_digest"] in chains
    finally:
        site.close()
