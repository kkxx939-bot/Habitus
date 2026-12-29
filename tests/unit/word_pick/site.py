from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from habitus.behavior.fusion.lanes.session import SessionMessage, SessionMessageRole, SessionTurn, split_turns
from habitus.config import HabitusConfig
from habitus.infrastructure.store.contracts import PathLock
from habitus.model_client import ModelResponse, ProviderCapabilities, ProviderFactory
from habitus.runtime import build_runtime
from tests.lock_store import ProcessLocalLockStore
from tests.model_helpers import prepare_chat_request

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_CONFIG = REPOSITORY_ROOT / "habitus" / "config" / "example.yaml"
CST = timezone(timedelta(hours=8))
SUBJECT = "家庭成员A"
DESCRIBE_NAME = "behavior_session_turn"
OLD_CLASSIFY_NAME = "behavior_kind_classify"
VERIFY_NAME = "behavior_cross_session_verify"
VOCABULARY_HEADER = "【词表】"
RECORDS_HEADER = "【最近的记录】"

SESSION_WORDS = {
    "s-k0001": "写文档",
    "s-k0002": "写周报",
    "s-k0003": "写总结",
    "s-k0004": "写方案",
    "s-k0005": "写报告",
    "s-k0006": "写论文",
}
PHYSICAL_WORDS = {"p-k0001": "睡觉", "p-k0003": "起床", "p-k0005": "穿衣"}
WORD_NAMES = {**SESSION_WORDS, **PHYSICAL_WORDS}


@dataclass(frozen=True)
class Word:
    token: str

    @property
    def name(self) -> str:
        return WORD_NAMES[self.token]


@dataclass(frozen=True)
class Pick:
    value: object
    continues: object = None


@dataclass(frozen=True)
class Continue:
    said: str | None = None
    number: int | None = None


@dataclass(frozen=True)
class Raw:
    text: str


@dataclass(frozen=True)
class Verify:
    attach: int | None = None
    reason: str = "不同任务"


NONE = Pick("none")
MISSING = Pick("missing")


@dataclass
class Call:
    kind: str
    name: str
    text: str
    messages: tuple[tuple[str, str], ...] = ()
    schema: dict[str, Any] | None = None


class Router:
    capabilities = ProviderCapabilities()
    is_remote = False
    prepare = staticmethod(prepare_chat_request)

    def __init__(self, provider_name: str = "fake", model: str = "fake-1") -> None:
        self.provider_name = provider_name
        self.model = model
        self.calls: list[Call] = []
        self.picks: list[object] = []
        self.pick_default: object = NONE
        self.verifies: list[object] = []
        self.verify_default: object = Verify(None, "默认不挂载")
        self.describes: list[object] = []
        self.describe_count = 0

    def count(self, kind: str) -> int:
        return sum(1 for call in self.calls if call.kind == kind)

    def texts(self, kind: str) -> list[str]:
        return [call.text for call in self.calls if call.kind == kind]

    async def complete_async(self, prepared: Any) -> ModelResponse:
        request = prepared.request
        name = request.response_format.name if request.response_format is not None else ""
        text = "\n".join(message.content or "" for message in request.messages)
        kind = (
            "describe"
            if name == DESCRIBE_NAME
            else "classify"
            if name == OLD_CLASSIFY_NAME
            else "verify"
            if name == VERIFY_NAME
            else "pick"
            if VOCABULARY_HEADER in text
            else "other"
        )
        messages = tuple((str(message.role), message.content or "") for message in request.messages)
        schema = dict(request.response_format.schema) if request.response_format is not None else None
        self.calls.append(Call(kind, name, text, messages, schema))
        if kind == "describe":
            answer = self._describe(schema)
        elif kind == "verify":
            answer = self._verify(text)
        elif kind == "pick":
            answer = self._pick(text)
        elif kind == "classify":
            answer = _old_not_event(text)
        else:
            answer = "{}"
        if isinstance(answer, BaseException):
            raise answer
        return ModelResponse(content=answer, model=self.model, provider=self.provider_name, finish_reason="stop")

    def _describe(self, schema: dict[str, Any] | None = None) -> str | BaseException:
        self.describe_count += 1
        scripted = self.describes.pop(0) if self.describes else None
        if isinstance(scripted, BaseException):
            return scripted
        if isinstance(scripted, Raw):
            return scripted.text
        body = scripted if isinstance(scripted, dict) else description(f"办事第{self.describe_count}件")
        if schema is not None and "responses" in schema.get("required", ()) and "responses" not in body:
            body = {**body, "responses": []}
        return json.dumps(body, ensure_ascii=False)

    def _verify(self, text: str) -> str | BaseException:
        scripted = self.verifies.pop(0) if self.verifies else self.verify_default
        if callable(scripted):
            scripted = scripted(text)
        if isinstance(scripted, BaseException):
            return scripted
        if isinstance(scripted, Raw):
            return scripted.text
        if isinstance(scripted, Verify):
            body: dict[str, object] = {"attach": scripted.attach, "reason": scripted.reason}
            return json.dumps(body, ensure_ascii=False)
        if isinstance(scripted, dict):
            return json.dumps(scripted, ensure_ascii=False)
        raise AssertionError(f"unknown scripted verify {scripted!r}")

    def _pick(self, text: str) -> str | BaseException:
        scripted = self.picks.pop(0) if self.picks else self.pick_default
        if isinstance(scripted, BaseException):
            return scripted
        if isinstance(scripted, Raw):
            return scripted.text
        if isinstance(scripted, Word):
            body: dict[str, object] = {"pick": word_number(text, scripted.name), "continues": None}
        elif isinstance(scripted, Continue):
            number = scripted.number if scripted.said is None else record_number(text, scripted.said)
            body = {"pick": "continue", "continues": number}
        elif isinstance(scripted, Pick):
            body = {"pick": scripted.value, "continues": scripted.continues}
        else:
            raise AssertionError(f"unknown scripted pick {scripted!r}")
        if RECORDS_HEADER not in text:
            body = {"pick": body["pick"], "new": None}
        else:
            body["new"] = None
        return json.dumps(body, ensure_ascii=False)

    def complete(self, request: Any) -> ModelResponse:
        raise NotImplementedError

    def stream(self, request: Any) -> Any:
        raise NotImplementedError

    def stream_async(self, request: Any) -> Any:
        raise NotImplementedError

    def health_check(self) -> dict[str, object]:
        return {}

    async def aclose(self) -> None:
        return None


def description(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "summary": f"他让助手{name}；助手做完了。",
        "goal": f"把{name}这件事办好",
        "steps": [f"按要求{name}"],
    }


def _old_not_event(text: str) -> str:
    records = sorted(set(re.findall(r"\bR\d+\b", text)), key=lambda item: int(item[1:])) or ["R1"]
    items = [{"record": record, "reason": "不是一件事", "choice": "不是一件事", "proposed": None} for record in records]
    return json.dumps({"items": items}, ensure_ascii=False)


def section(text: str, header: str) -> list[str]:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip().startswith(header):
            body: list[str] = []
            for item in lines[index + 1 :]:
                if not item.strip():
                    break
                body.append(item)
            return body
    raise AssertionError(f"the prompt has no {header} section")


_WORD_LINE = re.compile(
    r"^(?P<indent>\s*)(?P<id>\S+) (?P<name>[^（：\s]+)(?:（(?P<pid>\S+) (?P<pname>\S+) 的下级）)?：(?P<definition>.*)$"
)


@dataclass(frozen=True)
class VocabularyLine:
    indent: int
    id: str
    name: str
    parent_id: str | None
    parent_name: str | None
    definition: str


@dataclass(frozen=True)
class VocabularyBlock:
    headings: tuple[str, ...]
    words: tuple[VocabularyLine, ...]
    unparsed: tuple[str, ...] = field(default=())

    def levels(self) -> dict[str, int]:
        widths = sorted({word.indent for word in self.words})
        return {word.id: widths.index(word.indent) + 1 for word in self.words}


def vocabulary_block(text: str) -> VocabularyBlock:
    headings: list[str] = []
    words: list[VocabularyLine] = []
    unparsed: list[str] = []
    for line in section(text, VOCABULARY_HEADER):
        if line.startswith("# "):
            headings.append(line[2:].strip())
            continue
        match = _WORD_LINE.match(line)
        if match is None:
            unparsed.append(line)
            continue
        words.append(
            VocabularyLine(
                len(match["indent"]),
                match["id"],
                match["name"],
                match["pid"],
                match["pname"],
                match["definition"],
            )
        )
    return VocabularyBlock(tuple(headings), tuple(words), tuple(unparsed))


def _number(token: str) -> object:
    return int(token) if token.isdigit() else token


def word_number(text: str, name: str) -> object:
    for word in vocabulary_block(text).words:
        if word.name == name:
            return _number(word.id)
    raise AssertionError(f"the vocabulary in the prompt has no word {name!r}")


def record_lines(text: str) -> list[str]:
    return [line for line in section(text, RECORDS_HEADER) if re.match(r"^\s*(?:\d+\. |- )", line)]


def record_number(text: str, said: str) -> int:
    for line in record_lines(text):
        if said in line:
            match = re.match(r"^\s*(\d+)\. ", line)
            if match is None:
                raise AssertionError(f"record line has no number: {line!r}")
            return int(match[1])
    raise AssertionError(f"no recent record mentions {said!r}")


def example_mapping(tmp_path: Path) -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(EXAMPLE_CONFIG.read_text(encoding="utf-8"))
    raw["storage"]["root"] = str(tmp_path / "data")
    raw["observability"]["tracing"]["enabled"] = False
    raw["models"]["chat"]["route"].update(provider="fake", adapter="fake_chat", credential_ref="")
    return raw


def config(
    tmp_path: Path,
    *,
    scene: bool = True,
    behavior: dict[str, Any] | None = None,
    edit: Callable[[dict[str, Any]], None] | None = None,
) -> HabitusConfig:
    raw = example_mapping(tmp_path)
    raw["behavior"] = {"primary_subject": SUBJECT, **(behavior or {})}
    if scene:
        raw["scene"] = {"enabled": True}
    if edit is not None:
        edit(raw)
    return HabitusConfig.from_mapping(raw)


def dependencies(router: Router) -> ProviderFactory:
    providers = ProviderFactory()

    def chat(context: Any) -> Router:
        router.provider_name, router.model = context.route.provider, context.route.model
        return router

    providers.register_adapter("chat", "fake_chat", chat)
    return providers


def runtime_of(habitus_config: HabitusConfig, router: Router | None = None) -> tuple[Any, Router]:
    router = router if router is not None else Router()
    providers = dependencies(router)
    runtime = build_runtime(habitus_config, providers=providers, path_lock=PathLock(ProcessLocalLockStore()))
    runtime.initialize()
    return runtime, router


class Site:
    def __init__(self, tmp_path: Path, *, scene: bool = True, **options: Any) -> None:
        self.runtime, self.router = runtime_of(config(tmp_path, scene=scene, **options))
        branches = self.runtime.components.behavior
        assert branches is not None
        self.branches = branches
        self.session = branches.session
        self.physical = branches.physical
        self._sequences: dict[str, int] = {}

    def turn(
        self,
        conversation: str,
        moment: datetime,
        said: str,
        *,
        reply: str = "好的，已经办好了。",
        extra: Sequence[tuple[float, SessionMessageRole, str, bool]] = (),
    ) -> SessionTurn:
        (turn,) = self.turns(conversation, [(0.0, SessionMessageRole.PROMPT, said, False), *extra], moment, reply)
        return turn

    def turns(
        self,
        conversation: str,
        messages: Sequence[tuple[float, SessionMessageRole, str, bool]],
        moment: datetime,
        reply: str | None = None,
    ) -> tuple[SessionTurn, ...]:
        start = self._sequences.get(conversation, 0)
        built: list[SessionMessage] = []
        sequence = start
        for minutes, role, content, mid_turn in messages:
            built.append(
                SessionMessage(sequence, moment + timedelta(minutes=minutes), role, content, mid_turn=mid_turn)
            )
            sequence += 1
        if reply is not None:
            last = max((item[0] for item in messages), default=0.0)
            built.append(
                SessionMessage(sequence, moment + timedelta(minutes=last + 1), SessionMessageRole.COMPLETION, reply)
            )
            sequence += 1
        self._sequences[conversation] = sequence
        return split_turns(conversation, built)

    def consume(self, *turns: SessionTurn) -> tuple[Any, ...]:
        return asyncio.run(self.session.fusion.consume(turns))

    def reduce(self, branch: Any | None = None) -> Any:
        return asyncio.run((branch or self.session).reduction_runner.run_once())

    def record(self, conversation: str, moment: datetime, said: str, pick: object) -> SessionTurn:
        self.router.picks.append(pick)
        turn = self.turn(conversation, moment, said)
        self.consume(turn)
        self.reduce()
        return turn

    def generate(self, day: date) -> Any:
        generation = self.runtime.components.pipelines[0].generation
        assert generation is not None, "the scene must be enabled for a generation"
        return asyncio.run(generation.generation.run(day))

    def close(self) -> None:
        asyncio.run(self.runtime.close())


def at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=CST)


__all__ = [
    "CST",
    "MISSING",
    "NONE",
    "PHYSICAL_WORDS",
    "SESSION_WORDS",
    "SUBJECT",
    "Continue",
    "Pick",
    "Raw",
    "Router",
    "Site",
    "Verify",
    "Word",
    "at",
    "config",
    "description",
    "record_lines",
    "record_number",
    "runtime_of",
    "section",
    "vocabulary_block",
]
