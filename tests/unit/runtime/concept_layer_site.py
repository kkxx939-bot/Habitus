from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from habitus.behavior.kinds.ids import ClassId, Lane
from habitus.behavior.kinds.store import BehaviorKindStore
from habitus.conditions import LocalCalendar
from habitus.config import HabitusConfig
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.model_client import ChatClient
from habitus.model_client.structured import StructuredChatClient
from habitus.runtime.generation_weights import scene_branch_root
from habitus.runtime.scene import build_scene_step
from habitus.runtime.scene_step import SceneStep, SceneStepReport
from tests.series_helpers import read_series
from tests.unit.runtime.scripted_model import ScriptedProvider, model_config
from tests.unit.scene.fixtures import Site

CST = timezone(timedelta(hours=8))
SUBJECT = "家庭成员A"
RUN, EXPENSE, DIARY = "s-k0023", "s-k0016", "s-k0031"
CLASSES = {
    RUN: ("跑步", "户外或跑步机上跑步"),
    EXPENSE: ("记账", "记一笔支出或收入"),
    DIARY: ("写日记", "写当天的日记"),
}
LEGACY = Path(__file__).resolve().parents[2] / "fixtures" / "scene_legacy"
EXAMPLE_CONFIG = Path(__file__).resolve().parents[3] / "habitus" / "config" / "example.yaml"
NOW = datetime(2026, 4, 1, 12, 0, tzinfo=CST)


class ModelMustNotBeCalled(StructuredChatClient):
    def __init__(self) -> None:
        super().__init__(ChatClient(model_config(), ScriptedProvider([{}])), validation_retries=0)
        self.names: list[str] = []

    def _refuse(self, kwargs: dict[str, Any]) -> None:
        self.names.append(str(kwargs.get("name")))
        raise RuntimeError(f"the dialogue model must not be called (name={kwargs.get('name')!r})")

    def complete_json(self, *args: Any, **kwargs: Any) -> Any:
        self._refuse(kwargs)

    async def complete_json_async(self, *args: Any, **kwargs: Any) -> Any:
        self._refuse(kwargs)

    def complete_model(self, *args: Any, **kwargs: Any) -> Any:
        self._refuse(kwargs)

    async def complete_model_async(self, *args: Any, **kwargs: Any) -> Any:
        self._refuse(kwargs)


def example_mapping(tmp_path: Path) -> dict[str, Any]:
    payload: dict[str, Any] = yaml.safe_load(EXAMPLE_CONFIG.read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    return payload


def scene_config(tmp_path: Path) -> HabitusConfig:
    payload = example_mapping(tmp_path)
    payload["behavior"] = {"primary_subject": SUBJECT}
    payload["scene"] = {"enabled": True}
    return HabitusConfig.from_mapping(payload)


def vocabulary(tmp_path: Path) -> BehaviorKindStore:
    store = BehaviorKindStore(
        tmp_path / "kinds",
        lane=Lane.SESSION,
        lock_store=SQLiteLockStore(tmp_path / "locks.sqlite3"),
        lock_ttl_seconds=30,
    )
    active = {ClassId.parse(token): NOW.date() for token in CLASSES}
    store.update(lambda current: current.with_active(active))
    return store


def scene_run(tmp_path: Path, site: Site) -> SceneStep:
    config = scene_config(tmp_path)
    run = build_scene_step(
        config,
        root=scene_branch_root(config, "session"),
        behavior_tree=site.behavior_tree,
        kind_store=vocabulary(tmp_path),
        calendar=LocalCalendar(),
    )
    assert run is not None
    return run


def generate(run: SceneStep, through: date, now: datetime) -> SceneStepReport:
    return asyncio.run(
        run.generate(series=read_series(run.behavior_tree, cutoff=through), words=run.syncing.catalog.current(), now=now)
    )


__all__ = [
    "CLASSES",
    "CST",
    "DIARY",
    "EXPENSE",
    "LEGACY",
    "RUN",
    "SUBJECT",
    "ModelMustNotBeCalled",
    "example_mapping",
    "generate",
    "scene_config",
    "scene_run",
    "vocabulary",
]
