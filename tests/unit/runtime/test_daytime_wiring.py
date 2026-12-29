from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from habitus.behavior.fusion.lanes.session.lane import NoTurnRecorded
from habitus.behavior.fusion.lanes.session.reminders import NoReminders, ScopedReminderFeedback
from habitus.runtime import pipeline_assembly
from habitus.runtime.daytime_gate import DaytimeGate
from habitus.runtime.session_lane import _OutletReminderFeedback
from habitus.runtime.unsealed import WordedFromJudgements
from tests.unit.runtime.daytime_site import DAY, MISSING, A, DaytimeSite, W, at, entry
from tests.unit.word_pick.site import Site


@pytest.fixture
def site(tmp_path: Path) -> Any:
    built = DaytimeSite(tmp_path)
    yield built
    built.close()


def test_with_foresight_and_scene_on_only_the_session_lane_carries_the_real_hook(site: DaytimeSite) -> None:
    branches = site.site.branches
    outlet = site.runtime.components.outlet

    assert isinstance(branches.session_lane.turn_recorded, DaytimeGate)
    assert not hasattr(branches.physical_lane, "turn_recorded")
    assert isinstance(branches.session_lane.reminders, _OutletReminderFeedback)
    assert isinstance(branches.session_lane.reminders, ScopedReminderFeedback)
    assert not isinstance(branches.session_lane.reminders, NoReminders)
    assert branches.session_lane.reminders.outlet is outlet
    assert site.runtime.components.conversation.behavior_session_consumer.observe_envelope is not None


def test_the_hook_and_the_generations_share_one_calendar(site: DaytimeSite) -> None:
    components = site.runtime.components
    session, physical = components.pipeline("session"), components.pipeline("physical")
    assert session is not None and physical is not None

    assert site.hook.calendar is session.scene.calendar
    assert site.hook.calendar is physical.scene.calendar


def test_the_hook_reads_unsealed_judgements_without_the_downstream_bridge(site: DaytimeSite) -> None:
    session = site.runtime.components.pipeline("session")
    assert session is not None

    assert isinstance(site.hook.unsealed, WordedFromJudgements) and not hasattr(session, "unsealed")
    assert site.hook.unsealed.judgements is site.session.judgements
    assert site.hook.unsealed.ledger is site.session.reduction_runner.ledger


def test_the_hook_writes_to_the_one_outlet_and_counts_from_its_said_directory(site: DaytimeSite) -> None:
    outlet = site.runtime.components.outlet
    assert outlet is not None and site.hook.outlet is outlet
    assert site.hook.said.directory == outlet.said["session"].directory
    assert site.hook.kinds is site.session.kind_store


def test_with_only_the_scene_on_the_session_lane_runs_the_do_nothing_default(tmp_path: Path) -> None:
    built = Site(tmp_path)
    try:
        assert isinstance(built.branches.session_lane.turn_recorded, NoTurnRecorded)
        assert isinstance(built.branches.session_lane.reminders, NoReminders)
        assert built.runtime.components.conversation.behavior_session_consumer.observe_envelope is None
    finally:
        built.close()


def test_nothing_is_attached_after_assembly() -> None:
    assert not hasattr(pipeline_assembly, "_attach_daytime_gate")


def test_a_day_looked_at_without_any_word_reaching_the_line_still_gets_an_empty_file(site: DaytimeSite) -> None:
    site.table(entry(W))

    site.record(at("8:00"), at("8:05"), A)

    assert site.lines() == []
    assert site.path().exists() and site.path().read_text(encoding="utf-8") == ""


def test_no_file_without_a_table(site: DaytimeSite) -> None:
    site.record(at("8:00"), at("8:05"), A)

    assert not site.path().exists()
    assert not site.open_path().exists()


def test_no_file_with_a_table_too_new(site: DaytimeSite) -> None:
    site.table(entry(W), through=DAY)

    site.record(at("8:00"), at("8:05"), A)

    assert not site.path().exists()


def test_a_turn_without_a_real_word_still_runs_the_hook_and_starts_the_day_file(site: DaytimeSite) -> None:
    site.table(entry(W))

    site.record(at("8:00"), at("8:05"), MISSING)

    assert site.path().exists() and site.path().read_text(encoding="utf-8") == ""
    assert site.open_path().exists() and site.rows() == []
