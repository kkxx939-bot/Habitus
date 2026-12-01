"""第二步丙一（下游认上下级、停用后不说；上下级分工按裁定 105）测试共用的现场。

一份真实的盘：真实行为树（记录直接发布进去，``kind_token`` 用会话初始词表的编号）、真实词表状态（``BehaviorKindStore``，在用与
自己长的节点直接写进状态）、组合根装的语义树（``runtime.scene.build_scene_nightly``）。时钟由现场拨。

断言只落在这些口子与盘上：换代的语义树一步写下的概念集与交出的复现。
"""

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
from habitus.runtime.scene import build_scene_nightly
from habitus.runtime.scene_night import NightReport, SceneNightlyRun
from tests.series_helpers import read_series
from tests.unit.runtime.concept_layer_site import SUBJECT, example_mapping
from tests.unit.scene.fixtures import CST, Site, publish

WRITE_DOC = "s-k0001"  # 写文档（第 1 层）
WEEKLY = "s-k0002"  # 写周报（第 2 层，写文档的下级）
SUMMARY = "s-k0003"  # 写总结（第 2 层，写文档的下级）
PLAN = "s-k0004"  # 写方案（第 2 层，写周报的兄弟）
ABSTRACT = "s-k0019"  # 写摘要（第 1 层，没有下级）
MAIL = "s-k0043"  # 看邮件（第 1 层，没有下级）
REPLY = "s-k0046"  # 回邮件（第 1 层，没有下级）
QUERY = "s-k0098"  # 查数据（第 1 层，另一个领域）
ACCOUNT = "s-k0192"  # 记账（第 1 层，没有下级）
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
    """一份盘：行为树、词表状态、语义树（组合根装）、预测层（组合根装，用到才建）、可拨的时钟与定稿日。"""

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
        run = build_scene_nightly(
            self.config,
            root=scene_branch_root(self.config, "session"),
            behavior_tree=self.tree,
            kind_store=self.store,
            calendar=self.calendar,
        )
        assert run is not None
        self.scene: SceneNightlyRun = run
        self.closed: list[date] = []

    # ── 时钟 ──
    def clock(self) -> datetime:
        return self.clock_at

    def set_clock(self, moment: datetime) -> None:
        self.clock_at = moment

    # ── 词表 ──
    def vocabulary(self) -> Vocabulary:
        return self.store.read()

    def use(self, *tokens: str, since: date = date(2026, 3, 1)) -> None:
        """这几个编号在用（其余在用的照旧）。"""

        def change(current: Vocabulary) -> Vocabulary:
            active = dict(current.active)
            active.update({ClassId.parse(token): since for token in tokens})
            return current.with_active(active)

        self.store.update(change)

    def stop_using(self, *tokens: str) -> None:
        """这几个编号退出在用（记退出那天）。"""

        drop = {ClassId.parse(token) for token in tokens}

        def change(current: Vocabulary) -> Vocabulary:
            active = {key: value for key, value in current.active.items() if key not in drop}
            exited = {**current.exited, **dict.fromkeys(drop, self.clock_at.date())}
            return current.with_active(active, exited)

        self.store.update(change)

    def grow(self, parent: str, name: str, *, written: datetime | None = None) -> str:
        """在 ``parent`` 下面写一个自己长的节点（候选，不在用），返回它的编号。"""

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
        """词表里挂在 ``token`` 下面、活着的全部节点（下级的下级也算）。"""

        vocabulary = self.vocabulary()
        found: set[str] = set()
        pending = [ClassId.parse(token)]
        while pending:
            for child in vocabulary.children(pending.pop()):
                found.add(str(child.id))
                pending.append(child.id)
        return found

    # ── 记录 ──
    def record(self, token: str, moment: datetime, *, lasts: int = 10, **fields: Any) -> str:
        """发布一条挂在 ``token`` 上的记录，返回它的 URI。"""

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

    # ── 换代的语义树一步 ──
    def generate(self, night: date) -> NightReport:
        """换代的语义树一步，序列截止到 ``night``（``night`` 之前的日子已封口），此刻是 ``night`` 的 01:00。"""

        self.set_clock(at(night, 1))
        return asyncio.run(
            self.scene.generate(
                series=read_series(self.tree, cutoff=night),
                words=self.scene.syncing.catalog.current(),
                now=self.clock_at,
            )
        )

