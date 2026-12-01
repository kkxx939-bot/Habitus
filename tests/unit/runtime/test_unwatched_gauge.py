"""量空当那一块（``runtime/session_lane.py`` 的 ``UnwatchedGauge``，裁定 121）：照"量空当的规矩"那张表逐步测；记号文件的读写
与解码校验。用真实的行为侧存储与 ``SessionUnwatchedRecorder``，钟由测试拨。"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from habitus.behavior.fusion.lanes.session import SessionUnwatchedRecorder
from habitus.foundation.observability import ObservationEvent
from habitus.runtime.session_lane import UnwatchedGauge, UnwatchedMark, UnwatchedMarkError
from tests.unit.behavior.session_fixtures import SUBJECT, ZONE, Stores

TOLERANCE = timedelta(minutes=30)
T0 = datetime(2026, 4, 13, 22, 0, tzinfo=ZONE)


class Events:
    def __init__(self) -> None:
        self.events: list[ObservationEvent] = []

    def record(self, event: ObservationEvent) -> None:
        self.events.append(event)


class Site:
    def __init__(self, root: Path) -> None:
        self.stores = Stores(root)
        self.now = T0
        self.recorder = SessionUnwatchedRecorder(
            observations=self.stores.observations,
            judgements=self.stores.judgements,
            receipts=self.stores.receipts,
            coverage=self.stores.coverage,
            primary_subject=SUBJECT,
            zone=ZONE,
            clock=lambda: self.now,
        )
        self.mark = UnwatchedMark(root)
        self.events = Events()
        self.gauge = UnwatchedGauge(self.recorder, self.mark, tolerance=TOLERANCE, observer=self.events)

    def spans(self) -> list[tuple[datetime, datetime]]:
        """判断存储里的「未观测」空判断（起、止）。"""

        return sorted(
            (datetime.fromisoformat(payload["started_at"]), datetime.fromisoformat(payload["last_observed_at"]))
            for payload in self.stores.judgements.list()
        )

    def measure(self, now: datetime, finished: datetime | None = None) -> None:
        self.now = now
        self.gauge.measure(finished)


def fail(*_args: object, **_kwargs: object) -> None:
    raise OSError("disk hiccup")


# ── 记号文件 ──


def test_the_mark_round_trips_one_field_and_is_absent_on_a_first_start(tmp_path: Path) -> None:
    mark = UnwatchedMark(tmp_path)
    assert mark.read() is None
    mark.write(T0)
    assert json.loads(mark.path.read_text(encoding="utf-8")) == {"watched_until": T0.isoformat()}
    assert mark.read() == T0
    assert mark.path == tmp_path / "unwatched_mark.json"


@pytest.mark.parametrize(
    "raw",
    [
        '{"watched_until": "2026-04',
        "hello",
        "{}",
        json.dumps({"watched_until": T0.isoformat(), "pending": None}),
        json.dumps({"watched_until": T0.isoformat()[:19]}),
        json.dumps({"watched_until": 5}),
        json.dumps([T0.isoformat()]),
        '{{"watched_until": "{0}", "watched_until": "{0}"}}'.format(T0.isoformat()),
        json.dumps({"watched_until": "not a time"}),
    ],
    ids=["truncated", "not_json", "missing", "extra", "naive", "number", "list", "repeated_key", "not_a_time"],
)
def test_a_mark_that_cannot_be_read_is_refused(tmp_path: Path, raw: str) -> None:
    mark = UnwatchedMark(tmp_path)
    mark.path.write_text(raw, encoding="utf-8")
    with pytest.raises(UnwatchedMarkError):
        mark.read()


# ── 那张表 ──


def test_step_4_a_first_start_writes_the_mark_and_no_span(tmp_path: Path) -> None:
    site = Site(tmp_path)
    site.measure(T0)
    assert site.spans() == [] and site.mark.read() == T0


def test_step_5_a_stretch_longer_than_the_tolerance_is_written_and_the_mark_moves(tmp_path: Path) -> None:
    site = Site(tmp_path)
    site.mark.write(T0)
    later = T0 + timedelta(hours=10)
    site.measure(later)
    assert site.spans() == [(T0, later)] and site.mark.read() == later


def test_step_5_prime_a_short_stretch_moves_the_mark_only_forward(tmp_path: Path) -> None:
    site = Site(tmp_path)
    site.mark.write(T0)
    site.measure(T0 + timedelta(minutes=20))
    assert site.spans() == [] and site.mark.read() == T0 + timedelta(minutes=20)
    site.measure(T0 + timedelta(minutes=19))  # 钟往回拨了一点
    assert site.mark.read() == T0 + timedelta(minutes=20)


def test_step_4_the_previous_round_counts_as_watched(tmp_path: Path) -> None:
    site = Site(tmp_path)
    site.mark.write(T0)
    finished = T0 + timedelta(hours=9, minutes=55)
    site.measure(T0 + timedelta(hours=10), finished=finished)
    assert site.spans() == []


def test_step_5_a_failed_write_is_owed_raised_and_leaves_the_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = Site(tmp_path)
    site.mark.write(T0)
    woke = T0 + timedelta(hours=10)
    with monkeypatch.context() as patch:
        patch.setattr(site.stores.observations, "put", fail)
        with pytest.raises(OSError):
            site.measure(woke)
        assert site.mark.read() == T0
        with pytest.raises(OSError):  # 第 2 步：欠着的那一段原样再写，又没成
            site.measure(woke + timedelta(minutes=5), finished=woke)
    site.measure(woke + timedelta(minutes=10), finished=woke + timedelta(minutes=5))
    assert site.spans() == [(T0, woke)]  # 原样补的是同一段，没有往后延长
    assert site.mark.read() == woke + timedelta(minutes=10)


def test_step_1_a_half_written_span_is_completed_before_the_mark_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = Site(tmp_path)
    site.mark.write(T0)
    woke = T0 + timedelta(hours=10)
    with monkeypatch.context() as patch:
        patch.setattr(site.stores.receipts, "put", fail)
        with pytest.raises(OSError):
            site.measure(woke)
    restarted = UnwatchedGauge(site.recorder, site.mark, tolerance=TOLERANCE, observer=site.events)
    site.mark.path.write_text("hello", encoding="utf-8")  # 记号坏了也照补
    site.now = woke + timedelta(hours=3)
    restarted.measure(None)
    assert site.spans() == [(T0, woke), (woke, woke + timedelta(hours=3))]


def test_step_1_a_failing_completion_fails_the_measurement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site = Site(tmp_path)
    site.mark.write(T0)
    monkeypatch.setattr(site.recorder, "complete", fail)
    with pytest.raises(OSError):
        site.measure(T0 + timedelta(minutes=5))


@pytest.mark.parametrize("ahead", [timedelta(seconds=61), timedelta(hours=1)])
def test_step_3_a_mark_in_the_future_is_reported_and_treated_as_unreadable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, ahead: timedelta
) -> None:
    site = Site(tmp_path)
    site.mark.write(T0 + ahead)
    with caplog.at_level(logging.WARNING):
        site.measure(T0)
    assert site.spans() == [] and site.mark.read() == T0
    assert [record for record in caplog.records if record.levelno == logging.WARNING]
    assert [event.operation for event in site.events.events] == ["unwatched_mark"]


def test_step_3_a_mark_less_than_a_minute_ahead_is_kept(tmp_path: Path) -> None:
    site = Site(tmp_path)
    site.mark.write(T0 + timedelta(seconds=30))
    site.measure(T0)
    assert site.mark.read() == T0 + timedelta(seconds=30) and site.events.events == []


def test_step_3_an_unreadable_mark_is_reported_and_measuring_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    site = Site(tmp_path)
    site.mark.path.parent.mkdir(parents=True, exist_ok=True)
    site.mark.path.write_text("{}", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        site.measure(T0 + timedelta(hours=10), finished=T0)
    assert site.spans() == [(T0, T0 + timedelta(hours=10))]
    assert site.mark.read() == T0 + timedelta(hours=10)
    assert [event.operation for event in site.events.events] == ["unwatched_mark"]
