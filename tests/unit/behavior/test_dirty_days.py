from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from habitus.behavior.tree import dirty_days
from habitus.behavior.tree.dirty_days import DirtyDayLog

_FIRST = date(2026, 10, 1)


def test_a_log_that_would_outgrow_its_bound_folds_into_one_entry_and_always_reads_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dirty_days, "_MAX_BYTES", 400)
    log = DirtyDayLog(tmp_path / "reduction")
    days = [_FIRST + timedelta(days=offset) for offset in range(20)]

    numbers = [log.record([day]) for day in days]

    assert numbers == list(range(1, 21))
    assert log.path.stat().st_size <= 400
    assert log.after(0) == (20, frozenset(days))
    last, since_three = log.after(3)
    assert last == 20 and set(days[3:]) <= since_three
    assert log.after(20) == (20, frozenset())


def test_two_readers_keep_their_own_watermarks_and_the_log_is_cut_at_the_lowest(tmp_path: Path) -> None:
    log = DirtyDayLog(tmp_path / "reduction")
    log.advance("a", log.last())
    log.advance("b", log.last())
    changed = log.record([_FIRST])
    _last, seen_by_b = log.after(log.watermark("b") or 0)
    log.advance("b", changed)
    assert seen_by_b == frozenset({_FIRST})
    reopened = DirtyDayLog(tmp_path / "reduction")
    assert reopened.watermark("a") == 0 and reopened.watermark("b") == changed
    assert reopened.after(reopened.watermark("a") or 0) == (changed, frozenset({_FIRST}))
    reopened.advance("a", changed)
    assert reopened.after(0) == (changed, frozenset())


def test_a_reader_watermark_file_with_a_repeated_key_is_refused(tmp_path: Path) -> None:
    from habitus.behavior.tree.dirty_days import DirtyDayLogError

    log = DirtyDayLog(tmp_path / "reduction")
    log.advance("a", 0)
    log.readers_path.write_text('{"a": 5, "a": 0}', encoding="utf-8")
    with pytest.raises(DirtyDayLogError):
        log.watermark("a")
