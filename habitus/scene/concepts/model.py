"""概念定义：语义树的词汇层，一个概念一份。只有行为概念一种：

- 词表里一个在用的节点原样对应的概念（裁定 20），身份 = 节点编号（``s-k0004``），显示名是节点名，判据是节点判据；同步词表时
  自动生成，不调模型。它管的编号（``classes``）是自己加词表里它全部活着的下级（第一个是自己）。
  一条记录只算给它自己的概念（``base_for``）；对它的每一个在用上级，这条记录是"不知道"（``above``）：不算做了，也不算没做
  （裁定 105）。上下级关系由 ``related`` 判。
- 显示名不许重：给人看的是名字不是编号（裁定 21），同一条 lane 的在用概念名字不许重。
- 没有版本。
- 停用：概念停用时 ``retired`` 置真（不再命中）。来源是词表：词 20 天没被选中退出在用、或自己长的节点被删（裁定 101），
  下一次同步词表停用它；又在用了改回来。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from functools import cached_property
from types import MappingProxyType

from habitus.behavior.model import semantic_name
from habitus.foundation.ids import canonical_path_identity, canonical_text_identity, require_safe_path_segment

MAX_DEFINITION_CHARS = 400
MAX_NOTE_CHARS = 400


class ConceptError(ValueError):
    """概念定义或概念集与自己的约束矛盾。"""


class ConceptLookupError(ConceptError, KeyError):
    """按名字查不到概念——同时是 ``KeyError``，让 ``Mapping.get`` 照常返回默认值。"""

    def __str__(self) -> str:  # KeyError 会给消息加引号，这里还原成普通文本
        return ValueError.__str__(self)


class ConceptRole(str, Enum):
    """概念的种类：只有行为概念。"""

    BEHAVIOR = "behavior"


class ConceptOrigin(str, Enum):
    """概念从哪来：同步词表自动生成。"""

    VOCABULARY = "vocabulary"


@dataclass(frozen=True)
class ConceptSource:
    """概念从哪来。"""

    origin: ConceptOrigin

    def __post_init__(self) -> None:
        object.__setattr__(self, "origin", ConceptOrigin(self.origin))


def concept_identity(name: object) -> str:
    """概念名的规范身份：与行为树叶名同一套做法（NFC + casefold，拒隐藏名与 ``.md`` 后缀）。"""

    try:
        return canonical_path_identity(
            _identity_token(semantic_name(name, "concept name"), "concept name", None), "concept name"
        )
    except (TypeError, ValueError) as exc:
        raise ConceptError(str(exc)) from exc


@dataclass(frozen=True)
class ConceptDefinition:
    name: str
    definition: str
    role: ConceptRole
    source: ConceptSource
    created_at: datetime
    #: 管的编号：第一个是它自己，其余是词表里它全部活着的下级。
    classes: tuple[str, ...] = ()
    #: 所在的 lane。
    lane: str | None = None
    #: 显示名（类名）；``name`` 是类编号，类改名身份不变。
    title: str | None = None
    #: 它的类在词表里不在用了（退出在用或被删）：它不再命中。
    retired: bool = False

    def __post_init__(self) -> None:
        identity = concept_identity(self.name)
        object.__setattr__(
            self, "definition", _single_line(self.definition, "concept definition", MAX_DEFINITION_CHARS)
        )
        object.__setattr__(self, "role", ConceptRole(self.role))
        if self.created_at.utcoffset() is None:
            raise ConceptError("concept created_at must be a timezone-aware datetime")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        classes = tuple(_single_line(item, "concept class", MAX_NOTE_CHARS) for item in self.classes)
        object.__setattr__(self, "classes", classes)
        if self.title is not None:
            object.__setattr__(self, "title", _single_line(self.title, "concept title", MAX_DEFINITION_CHARS))
        object.__setattr__(self, "lane", _single_line(self.lane, "concept lane", MAX_NOTE_CHARS))
        if not classes or identity != concept_identity(classes[0]) or self.title is None:
            raise ConceptError(
                "a behaviour concept is named by its own class id (its first class) and titled with its name"
            )
        if len(set(classes)) != len(classes):
            raise ConceptError(f"behaviour concept {self.name!r} manages a class twice")
        prefix = _lane_prefix(classes[0])
        if any(_lane_prefix(item) != prefix for item in classes[1:]):
            raise ConceptError(f"behaviour concept {self.name!r} manages a class of another lane")

    @cached_property
    def identity(self) -> str:
        """规范身份。定义不可变，算一次就记住。"""

        return concept_identity(self.name)

    @property
    def label(self) -> str:
        """给人和模型看的名字：类名。"""

        return self.title if self.title is not None else self.name


class ConceptSet(Mapping[str, ConceptDefinition]):
    """一组自洽的概念：身份不重、一个类最多一个行为概念（以它为自己）、两个行为概念管同一个编号时一个必是另一个的上级、
    同一条 lane 能一起出现的在用概念显示名不重。键是规范身份。"""

    def __init__(self, definitions: Iterable[ConceptDefinition]) -> None:
        resolved: dict[str, ConceptDefinition] = {}
        for definition in definitions:
            if definition.identity in resolved:
                raise ConceptError(f"concept {definition.name!r} appears twice in the set")
            resolved[definition.identity] = definition
        base = {definition.classes[0]: identity for identity, definition in resolved.items() if definition.classes}
        above: dict[str, list[str]] = {}
        managers: dict[str, list[str]] = {}
        for identity, definition in sorted(resolved.items()):
            for index, item in enumerate(definition.classes):
                managers.setdefault(item, []).append(identity)
                if index > 0 and not definition.retired:
                    above.setdefault(item, []).append(identity)
        for item, names in managers.items():
            for index, first in enumerate(names):
                for second in names[index + 1 :]:
                    if not _nested(resolved[first], resolved[second]):
                        raise ConceptError(
                            f"concepts {first!r} and {second!r} both manage class {item!r} but neither is above the other"
                        )
        self._items: Mapping[str, ConceptDefinition] = MappingProxyType(resolved)
        self._base: Mapping[str, str] = MappingProxyType(base)
        self._above: Mapping[str, tuple[str, ...]] = MappingProxyType(
            {item: tuple(names) for item, names in above.items()}
        )
        for lane in {item.lane for item in resolved.values() if item.lane is not None}:
            self._require_unique_labels(lane)

    def _require_unique_labels(self, lane: str) -> None:
        """给模型看的是名字不是编号（裁定 21）：同一条 lane 的概念名字不许重。

        停用了的不算（与词表同一口径：词表只要求在用的类不重名）：它们不再给模型看，并掉的「吃饭」之后又长出一个
        「吃饭」，两个概念各自留着、只有在用的那个会被问到。
        """

        seen: dict[str, str] = {}
        for item in self._items.values():
            if item.lane != lane or item.retired:
                continue
            key = canonical_text_identity(item.label, "concept label")
            if key in seen:
                raise ConceptError(
                    f"concepts {seen[key]!r} and {item.name!r} both show as {item.label!r} in lane {lane!r}"
                )
            seen[key] = item.name

    def __getitem__(self, key: str) -> ConceptDefinition:
        # 已是规范身份的直接命中，不再每次重新校验身份串；别的写法照常规范化
        found = self._items.get(key) if isinstance(key, str) else None
        if found is not None:
            return found
        try:
            identity = concept_identity(key)
        except ConceptError as exc:
            raise ConceptLookupError(str(exc)) from exc
        try:
            return self._items[identity]
        except KeyError:
            raise ConceptLookupError(f"concept {key!r} is not in the set") from None

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str) and key in self._items:
            return True
        try:
            return concept_identity(key) in self._items
        except ConceptError:
            return False

    def behaviors(self) -> tuple[str, ...]:
        return tuple(self._items)

    def base_for(self, class_id: str) -> str | None:
        """以这个类为自己的行为概念的身份；这个类还没有行为概念时为 None。"""

        return self._base.get(class_id)

    def above(self, class_id: str) -> tuple[str, ...]:
        """一条挂在这个类上的记录对哪些行为概念是"不知道"：每一个管着它的在用上级（按身份排；裁定 105）。它自己的概念不在里面。"""

        return self._above.get(class_id, ())

    def related(self, first: str, second: str) -> bool:
        """两个行为概念一个是另一个的上级（裁定 105）。同一个概念不算。"""

        if first == second or first not in self or second not in self:
            return False
        return _nested(self[first], self[second])

    def lane_of(self, name: str) -> str | None:
        """概念属于哪条 lane；不在集里的给 None。"""

        return self[name].lane if name in self else None

    def label_of(self, name: str) -> str:
        """概念 → 给人和模型看的名字；不在集里的原样返回（读侧拿它渲染，概念删了的旧记录照样印得出）。"""

        return self[name].label if name in self else name

    def class_label(self, class_id: str) -> str:
        """类编号 → 给人和模型看的类名（它的行为概念的显示名）；还没同步到的类原样给编号。"""

        base = self._base.get(class_id)
        return class_id if base is None else self._items[base].label


def _nested(first: ConceptDefinition, second: ConceptDefinition) -> bool:
    """两个不同的行为概念一个管着另一个（它自己的编号在另一个管的编号里）。"""

    if not first.classes or not second.classes or first.identity == second.identity:
        return False
    return first.classes[0] in second.classes or second.classes[0] in first.classes


def _lane_prefix(class_id: str) -> str:
    """编号里 lane 那一段（``s-k0004`` 的 ``s``）：一个概念管的编号必须同一段。编号怎么写归词表包，这里只认第一个 ``-`` 之前。"""

    return class_id.partition("-")[0]


def _single_line(value: object, label: str, limit: int) -> str:
    if not isinstance(value, str):
        raise ConceptError(f"{label} must be text")
    if not value.strip() or value != value.strip():
        raise ConceptError(f"{label} must be non-empty text without surrounding whitespace")
    if "\n" in value or "\r" in value or any(not character.isprintable() for character in value):
        raise ConceptError(f"{label} must be a single printable line")
    if len(value) > limit:
        raise ConceptError(f"{label} exceeds {limit} characters")
    return value


def _identity_token(value: object, label: str, limit: int | None) -> str:
    """会被拼进路径身份的名字：单行、路径安全。"""

    text = _single_line(value, label, limit if limit is not None else MAX_DEFINITION_CHARS)
    try:
        require_safe_path_segment(text, label)
    except ValueError as exc:
        raise ConceptError(str(exc)) from exc
    return text


__all__ = [
    "MAX_DEFINITION_CHARS",
    "ConceptDefinition",
    "ConceptError",
    "ConceptLookupError",
    "ConceptOrigin",
    "ConceptRole",
    "ConceptSet",
    "ConceptSource",
    "concept_identity",
]
