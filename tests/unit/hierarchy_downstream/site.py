from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from habitus.behavior.kinds.ids import ClassId, Lane
from habitus.behavior.kinds.model import Vocabulary, Word, WordOrigin
from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.conditions import LocalCalendar
from habitus.config import HabitusConfig
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.runtime.generation_weights import scene_branch_root
from habitus.runtime.scene import build_scene_step
from habitus.runtime.scene_step import SceneStep, SceneStepReport
from tests.series_helpers import read_series
from tests.unit.runtime.concept_layer_site import SUBJECT, example_mapping
from tests.unit.scene.fixtures import CST, Site, publish

WRITE_DOC = "s-k0001"
WEEKLY = "s-k0002"
SUMMARY = "s-k0003"
PLAN = "s-k0004"
ABSTRACT = "s-k0019"
MAIL = "s-k0043"
REPLY = "s-k0046"
QUERY = "s-k0098"
ACCOUNT = "s-k0192"
NAMES = {
    WRITE_DOC: "写文档",
    WEEKLY: "写周报",
    SUMMARY: "写总结",
    PLAN: "写方案",
    ABSTRACT: "写摘要",
    MAIL: "看邮件",
    REPLY: "回邮件",
    QUERY: "查数据",
    ACCOUNT: "记账",
}


def at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=CST)


def workdays(start: date, count: int) -> list[date]:
    found: list[date] = []
    current = start
    while len(found) < count:
        if current.weekday() < 5:
            found.append(current)
        current += timedelta(days=1)
    return found


class World:
    def __init__(self, root: Path, *, edit: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.root = root
        self.clock_at = at(date(2026, 4, 1), 1)
        self.site = Site(root, now=self.clock_at)
        self.tree = self.site.behavior_tree
        self.store = BehaviorKindStore(
            root / "kinds",
            lane=Lane.SESSION,
            lock_store=SQLiteLockStore(root / "locks.sqlite3"),
            lock_ttl_seconds=30,
        )
        payload = example_mapping(root)
        payload["behavior"] = {"primary_subject": SUBJECT}
        payload["scene"] = {"enabled": True}
        payload["foresight"] = {"enabled": True}
        if edit is not None:
            edit(payload)
        self.config = HabitusConfig.from_mapping(payload)
        self.calendar = LocalCalendar()
        run = build_scene_step(
            self.config,
            root=scene_branch_root(self.config, "session"),
            behavior_tree=self.tree,
            kind_store=self.store,
            calendar=self.calendar,
        )
        assert run is not None
        self.scene: SceneStep = run
        self.closed: list[date] = []

    def clock(self) -> datetime:
        return self.clock_at

    def set_clock(self, moment: datetime) -> None:
        self.clock_at = moment

    def vocabulary(self) -> Vocabulary:
        return self.store.read()

    def use(self, *tokens: str, since: date = date(2026, 3, 1)) -> None:
        def change(current: Vocabulary) -> Vocabulary:
            active = dict(current.active)
            active.update({ClassId.parse(token): since for token in tokens})
            return current.with_active(active)

        self.store.update(change)

    def stop_using(self, *tokens: str) -> None:
        drop = {ClassId.parse(token) for token in tokens}

        def change(current: Vocabulary) -> Vocabulary:
            active = {key: value for key, value in current.active.items() if key not in drop}
            exited = {**current.exited, **dict.fromkeys(drop, self.clock_at.date())}
            return current.with_active(active, exited)

        self.store.update(change)

    def grow(self, parent: str, name: str, *, written: datetime | None = None) -> str:
        made: list[str] = []

        def change(current: Vocabulary) -> Vocabulary:
            upper = current.get(ClassId.parse(parent))
            word = Word(
                id=current.next_id(),
                level=upper.level + 1,
                name=name,
                parent=upper.id,
                definition=f"{name}这一种",
                domain=upper.domain,
                origin=WordOrigin.GROWN,
                created_at=written or self.clock_at,
            )
            made.append(str(word.id))
            return current.with_word(word)

        self.store.update(change)
        return made[-1]

    def descendants(self, token: str) -> set[str]:
        vocabulary = self.vocabulary()
        found: set[str] = set()
        pending = [ClassId.parse(token)]
        while pending:
            for child in vocabulary.children(pending.pop()):
                found.add(str(child.id))
                pending.append(child.id)
        return found

    def record(self, token: str, moment: datetime, *, lasts: int = 10, **fields: Any) -> str:
        return publish(
            self.tree,
            moment.date(),
            NAMES.get(token, token),
            moment.hour,
            moment.minute,
            kind=token,
            lasts_minutes=lasts,
            **fields,
        )

    def generate(self, through: date) -> SceneStepReport:
        self.set_clock(at(through, 1))
        return asyncio.run(
            self.scene.generate(
                series=read_series(self.tree, cutoff=through),
                words=self.scene.syncing.catalog.current(),
                now=self.clock_at,
            )
        )

