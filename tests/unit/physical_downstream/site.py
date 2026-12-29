from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

from habitus.behavior.kinds.ids import ClassId
from habitus.behavior.model import BehaviorKind
from habitus.pre.conversation.adapters import ConversationAdapterRegistry
from tests.unit.word_grow.site import Grow, GrowRouter, Literal, Named
from tests.unit.word_pick.site import CST, RECORDS_HEADER, Pick, Raw, config, runtime_of, vocabulary_block, word_number

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
WORDS = REPOSITORY_ROOT / "habitus" / "behavior" / "kinds" / "words"


def _ids(lane: str) -> dict[str, str]:
    body = json.loads((WORDS / f"{lane}.json").read_text(encoding="utf-8"))
    return {item["name"]: item["id"] for item in body["words"]}


PHYSICAL = _ids("physical")
SESSION = _ids("session")
MEDICINE = PHYSICAL["吃药"]
RUN = PHYSICAL["跑步"]
DOG = PHYSICAL["遛狗"]
WEEKLY = SESSION["写周报"]
HOST = ConversationAdapterRegistry.with_builtins().question_tools()[0].host


_REAL = datetime


class _Meta(type):
    def __instancecheck__(cls, instance: object) -> bool:
        return isinstance(instance, _REAL)

    def __subclasscheck__(cls, subclass: type) -> bool:
        return issubclass(subclass, _REAL)


class FrozenDatetime(_REAL, metaclass=_Meta):
    moment: ClassVar[datetime] = _REAL(2026, 4, 1, tzinfo=CST)

    @classmethod
    def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
        if tz is None:
            return cls.moment.astimezone().replace(tzinfo=None)
        return cls.moment.astimezone(tz)


class TickingDatetime(FrozenDatetime):
    @classmethod
    def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
        value = super().now(tz)
        FrozenDatetime.moment = FrozenDatetime.moment + timedelta(microseconds=1)
        return value


class Clock:
    def __init__(self, moment: datetime, *, ticking: bool = False) -> None:
        self.kind: type[FrozenDatetime] = TickingDatetime if ticking else FrozenDatetime
        self.patched: dict[str, Any] = {}
        self.set(moment)

    def set(self, moment: datetime) -> None:
        FrozenDatetime.moment = moment
        for name, module in list(sys.modules.items()):
            if not name.startswith("habitus") or module is None or name in self.patched:
                continue
            if getattr(module, "datetime", None) is _REAL:
                module.datetime = self.kind  # type: ignore[attr-defined]
                self.patched[name] = module

    def close(self) -> None:
        for module in self.patched.values():
            module.datetime = _REAL
        self.patched.clear()


PHYSICAL_HEADER = "【这一段】"


def segment_name(text: str) -> str:
    tail = text.rsplit(PHYSICAL_HEADER, 1)[1].lstrip("\n")
    return tail.splitlines()[0].split("　｜")[0].strip()


class PhysRouter(GrowRouter):
    def __init__(self) -> None:
        super().__init__()
        self.physical: list[object] = []

    def physical_calls(self) -> list[Any]:
        return [call for call in self.calls if call.kind == "pick" and RECORDS_HEADER not in call.text]

    def _describe(self, schema: dict[str, Any] | None = None) -> str | BaseException:
        if self.describes and isinstance(self.describes[0], dict) and "responses" in self.describes[0]:
            properties = (self.calls[-1].schema or {}).get("properties", {})
            if "responses" not in properties:
                self.describes[0] = {k: v for k, v in self.describes[0].items() if k != "responses"}
        return super()._describe(schema)

    def _pick(self, text: str) -> str | BaseException:
        if RECORDS_HEADER in text:
            return super()._pick(text)
        scripted = self.physical.pop(0) if self.physical else None
        if isinstance(scripted, BaseException):
            return scripted
        if isinstance(scripted, Raw):
            return scripted.text
        new: object = None
        explicit = False
        if scripted is None:
            name = segment_name(text)
            known = {word.name for word in vocabulary_block(text).words}
            body: dict[str, object] = {"pick": word_number(text, name) if name in known else "missing"}
        elif isinstance(scripted, Named):
            body = {"pick": word_number(text, scripted.name)}
        elif isinstance(scripted, Grow):
            body = {"pick": word_number(text, scripted.name)}
            new, explicit = _new(scripted.first, scripted.second), True
        elif isinstance(scripted, Literal):
            pick = word_number(text, scripted.pick.name) if isinstance(scripted.pick, Named) else scripted.pick
            body = {"pick": pick}
            new, explicit = scripted.new, True
        elif isinstance(scripted, Pick):
            body = {"pick": scripted.value}
        else:
            raise AssertionError(f"unknown scripted physical pick {scripted!r}")
        if explicit or self._asks_new():
            body["new"] = new
        return json.dumps(body, ensure_ascii=False)


def _new(first: tuple[str, str] | None, second: tuple[str, str] | None) -> object:
    if first is None and second is None:
        return None
    return {
        "first": None if first is None else {"name": first[0], "definition": first[1]},
        "second": None if second is None else {"name": second[0], "definition": second[1]},
    }


def at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=CST)


def delivery(
    delivery_id: str,
    segments: Sequence[tuple[str, datetime, datetime]],
    coverage: Sequence[tuple[datetime, datetime, str]],
    *,
    sent_at: datetime,
    device: str = "watch-01",
) -> dict[str, object]:
    return {
        "source": "physical/s12",
        "device": device,
        "delivery_id": delivery_id,
        "sent_at": sent_at.isoformat(),
        "segments": [
            {"id": f"{delivery_id}-{index}", "behavior": name, "started_at": a.isoformat(), "ended_at": b.isoformat()}
            for index, (name, a, b) in enumerate(segments)
        ],
        "coverage": [{"started_at": a.isoformat(), "ended_at": b.isoformat(), "state": s} for a, b, s in coverage],
    }


def day_delivery(
    day: date, behaviors: Sequence[tuple[str, int, int, int]], *, state: str = "observing"
) -> dict[str, object]:
    start = at(day, 0)
    end = start + timedelta(days=1)
    segments = [(name, at(day, h, m), at(day, h, m) + timedelta(minutes=lasts)) for name, h, m, lasts in behaviors]
    return delivery(f"d-{day.isoformat()}", segments, [(start, end, state)], sent_at=end)


class World:
    def __init__(self, tmp_path: Path, *, start: datetime, edit: Any = None, ticking: bool = False) -> None:
        self.clock = Clock(start, ticking=ticking)

        def options(raw: dict[str, Any]) -> None:
            raw["foresight"] = {"enabled": True}
            if edit is not None:
                edit(raw)

        self.config = config(tmp_path, edit=options)
        self.runtime, router = runtime_of(self.config, PhysRouter())
        assert isinstance(router, PhysRouter)
        self.router = router
        self.clock.set(start)
        branches = self.runtime.components.behavior
        assert branches is not None
        self.session, self.physical = branches.session, branches.physical
        self._sequences: dict[str, int] = {}
        self.slots: list[Any] = []

    @property
    def scene_root(self) -> Path:
        return self.config.scene_root

    @property
    def foresight_root(self) -> Path:
        return self.config.foresight_root

    def scene(self, lane: str) -> Path:
        return self.scene_root / lane

    def foresight(self, lane: str) -> Path:
        return self.foresight_root / lane

    def session_scene(self) -> Path:
        moved = self.scene("session")
        return moved if (moved / "generation").is_dir() else self.scene_root

    def marks(self, lane: str) -> list[str]:
        folder = (self.session_scene() if lane == "session" else self.scene(lane)) / "generation"
        return sorted(item.stem for item in folder.glob("*.json")) if folder.is_dir() else []

    def branch(self, lane: str) -> Any:
        return self.session if lane == "session" else self.physical

    def set_clock(self, moment: datetime) -> None:
        self.clock.set(moment)

    def deliver(self, payload: dict[str, object], *, now: datetime | None = None) -> Any:
        if now is not None:
            self.set_clock(now)
        return asyncio.run(self.runtime.deliver_physical(payload))

    def turn(self, conversation: str, moment: datetime, said: str) -> Any:
        from habitus.behavior.fusion.lanes.session import SessionMessage, SessionMessageRole, split_turns

        start = self._sequences.get(conversation, 0)
        messages = [
            SessionMessage(start, moment, SessionMessageRole.PROMPT, said),
            SessionMessage(start + 1, moment + timedelta(minutes=1), SessionMessageRole.COMPLETION, "好的，办好了。"),
        ]
        self._sequences[conversation] = start + 2
        (turn,) = split_turns(conversation, messages)
        return asyncio.run(self.session.fusion.consume((turn,)))

    def reduce(self) -> None:
        for branch in (self.session, self.physical):
            asyncio.run(branch.reduction_runner.run_once())

    def slot(self, moment: datetime) -> Any:
        errors = self.round(moment)
        self.slots.append(errors)
        return errors

    def loop(self, lane: str) -> Any:
        return next(item for item in self.runtime.components.behavior_loops if item.lane == lane)

    def round(self, moment: datetime, *, lanes: Sequence[str] = ("session", "physical")) -> dict[str, Any]:
        self.set_clock(moment)
        errors = {}
        for lane in lanes:
            loop = self.loop(lane)
            asyncio.run(loop.run_once())
            errors[lane] = loop.last_error
        return errors

    def rounds(self, start: datetime, end: datetime, *, every: timedelta = timedelta(minutes=5)) -> None:
        moment = start
        while moment <= end:
            self.round(moment)
            moment += every

    @property
    def mark_path(self) -> Path:
        return self.config.behavior_root / "session" / "unwatched_mark.json"

    def watched_until(self) -> datetime | None:
        if not self.mark_path.is_file():
            return None
        return datetime.fromisoformat(json.loads(self.mark_path.read_text(encoding="utf-8"))["watched_until"])

    def slots_between(self, start: datetime, end: datetime) -> list[Any]:
        found = []
        moment = start
        while moment <= end:
            found.append(self.slot(moment))
            moment += timedelta(minutes=15)
        return found

    def generation_hours(self, day: date, *, until: tuple[int, int] = (1, 30)) -> list[Any]:
        return self.slots_between(at(day, 0), at(day, *until))

    def physical_days(
        self, start: date, plan: Sequence[Sequence[tuple[str, int, int, int]]], *, session: str | None = None
    ) -> None:
        for offset, behaviors in enumerate(plan):
            day = start + timedelta(days=offset)
            if session is not None:
                self.set_clock(at(day, 9, 2))
                self.turn("conv", at(day, 9), session)
            self.deliver(day_delivery(day, behaviors), now=at(day + timedelta(days=1), 0, 5))
            self.generation_hours(day + timedelta(days=1))

    def drain(self, moment: datetime | None = None) -> Any:
        if moment is not None:
            self.set_clock(moment)
        queue = self.runtime.components.model_queue
        assert queue is not None
        try:
            return asyncio.run(queue.drain())
        except Exception as exc:  # noqa: BLE001 - 记下，测试看盘
            return exc

    def claim(self, moment: datetime, *, session: str = "s1", limit: int = 3) -> tuple[Any, ...]:
        self.set_clock(moment)
        return asyncio.run(self.runtime.claim_reminders(host=HOST, session=session, at=moment, limit=limit))

    def kinds_state(self, lane: str) -> dict[str, Any]:
        path = Path(self.branch(lane).kind_store.root) / "kinds.state.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def in_use(self, lane: str) -> set[str]:
        return {item["id"] for item in self.kinds_state(lane).get("active", [])}

    def grown(self, lane: str) -> dict[str, dict[str, Any]]:
        return {item["id"]: item for item in self.kinds_state(lane).get("grown", [])}

    def deleted(self, lane: str) -> set[str]:
        return {item["id"] for item in self.kinds_state(lane).get("deleted", [])}

    def use(self, lane: str, *tokens: str, since: date = date(2026, 3, 1)) -> None:
        self.branch(lane).kind_store.update(
            lambda current: current.with_active({**current.active, **{ClassId.parse(t): since for t in tokens}})
        )

    def tokens(self, lane: str) -> dict[str, str]:
        tree = self.branch(lane).tree
        found = {}
        for address in tree.list_addresses(BehaviorKind.OCCURRENCE):
            fields = tree.read(address).fields
            found[f"{fields['started_at']} {fields['name']}"] = str(fields["kind_token"])
        return found

    def gaps(self, lane: str) -> list[dict[str, Any]]:
        tree = self.branch(lane).tree
        return [dict(tree.read(address).fields) for address in tree.list_addresses(BehaviorKind.GAP)]

    def close(self) -> None:
        try:
            asyncio.run(self.runtime.close())
        finally:
            self.clock.close()


def texts_under(root: Path) -> str:
    parts = []
    for item in sorted(root.rglob("*")) if root.is_dir() else ():
        if item.is_file():
            try:
                parts.append(item.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, OSError):
                continue
    return "\n".join(parts)


def files_under(root: Path) -> list[str]:
    return sorted(item.relative_to(root).as_posix() for item in root.rglob("*") if item.is_file()) if root.is_dir() else []


__all__ = [
    "CST",
    "DOG",
    "HOST",
    "MEDICINE",
    "PHYSICAL",
    "RUN",
    "SESSION",
    "WEEKLY",
    "Clock",
    "Grow",
    "Literal",
    "Named",
    "PhysRouter",
    "Pick",
    "World",
    "at",
    "day_delivery",
    "delivery",
    "files_under",
    "texts_under",
]
