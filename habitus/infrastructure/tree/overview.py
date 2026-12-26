"""卡片目录的概览（L1）与简介（L0）的模板：确定性拼出、确定性读回，不调模型。

概览每行一项，字段之间用制表符隔开（名字里不允许控制字符，说明在写入前压成一行）：

- 卡片行：``- <文件名>\\t<created_at>\\t<updated_at>\\tr<revision>\\t<说明>``
- 子目录行：``- <目录名>/\\t<项数> 项``

``created_at``、``updated_at`` 与 ``revision`` 给系统算冷热用（查询时不必读全树），检索给模型看的清单里不放它们。
一个目录超出上限时只列最新的那些卡片，末尾写明还有多少张没列出。目录的标签（标题行和 L0 里那个名字）由使用方给。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from habitus.foundation.text import clean_line
from habitus.foundation.timestamps import format_utc_z, parse_utc_z
from habitus.foundation.workspace import is_valid_card_scope

_HEADER_PREFIX = "# "
_OMITTED_PREFIX = "（还有 "
_OMITTED_SUFFIX = " 张卡片没有列出）"
_FORMAT_NOTE = "<!-- 每行：文件名、创建时间、更新时间、版本、说明；由模板生成，可删除重建 -->"


class OverviewFormatError(ValueError):
    """概览文件不是本模板拼出的格式（例如被手改过）。"""


@dataclass(frozen=True)
class OverviewCard:
    """目录里一张直接 L2 卡片的一行。"""

    filename: str
    description: str
    created_at: datetime
    updated_at: datetime
    revision: int
    scope: str | None = None

    def __post_init__(self) -> None:
        if not self.filename.endswith(".md") or any(not ch.isprintable() for ch in self.filename):
            raise ValueError("overview card filename must be a printable .md name")
        cleaned = clean_line(self.description)
        if cleaned != self.description:
            object.__setattr__(self, "description", cleaned)
        if self.revision <= 0:
            raise ValueError("overview card revision must be positive")
        if self.scope is not None and not is_valid_card_scope(self.scope):
            raise ValueError("overview card scope must be valid")

    @property
    def name(self) -> str:
        return self.filename[: -len(".md")]


@dataclass(frozen=True)
class OverviewChild:
    """一个直接子目录：名字与里面直接有多少项。"""

    name: str
    items: int

    def __post_init__(self) -> None:
        if not self.name or any(not ch.isprintable() for ch in self.name):
            raise ValueError("overview child name must be printable text")
        if self.items < 0:
            raise ValueError("overview child item count must be non-negative")


@dataclass(frozen=True)
class Overview:
    """一个目录的完整概览：卡片按 ``updated_at`` 从新到旧，子目录按名字。"""

    label: str
    cards: tuple[OverviewCard, ...]
    children: tuple[OverviewChild, ...]
    omitted_cards: int = 0

    def __post_init__(self) -> None:
        if self.omitted_cards < 0:
            raise ValueError("omitted card count must be non-negative")

    @property
    def total_items(self) -> int:
        return len(self.cards) + self.omitted_cards + len(self.children)

    def render(self) -> str:
        lines = [_HEADER_PREFIX + self.label, _FORMAT_NOTE, ""]
        lines.extend(
            f"- {card.filename}\t{format_utc_z(card.created_at)}\t{format_utc_z(card.updated_at)}"
            f"\tr{card.revision}\t{card.description}" + (f"\t{card.scope}" if card.scope is not None else "")
            for card in self.cards
        )
        lines.extend(f"- {child.name}/\t{child.items} 项" for child in self.children)
        if self.omitted_cards:
            lines.append(f"{_OMITTED_PREFIX}{self.omitted_cards}{_OMITTED_SUFFIX}")
        return "\n".join(lines).rstrip() + "\n"

    def abstract(self) -> str:
        """L0：一行，说这个目录是什么、直接有多少项。"""

        return f"{self.label}：{self.total_items} 项\n"

    @classmethod
    def parse(cls, label: str, text: str) -> Overview:
        lines = text.rstrip("\n").split("\n")
        if len(lines) < 2 or lines[0] != _HEADER_PREFIX + label or lines[1] != _FORMAT_NOTE:
            raise OverviewFormatError(
                f"overview of {label} is not template-generated; "
                "删除这个目录下的 .overview.md 与 .abstract.md，下一次维护会按模板重建"
            )
        cards: list[OverviewCard] = []
        children: list[OverviewChild] = []
        omitted = 0
        for line in lines[2:]:
            if not line:
                continue
            try:
                if line.startswith(_OMITTED_PREFIX) and line.endswith(_OMITTED_SUFFIX):
                    omitted = int(line[len(_OMITTED_PREFIX) : -len(_OMITTED_SUFFIX)])
                    continue
                if not line.startswith("- "):
                    raise ValueError("unknown line")
                parts = line[2:].split("\t")
                if len(parts) == 2 and parts[0].endswith("/") and parts[1].endswith(" 项"):
                    children.append(OverviewChild(parts[0][:-1], int(parts[1][: -len(" 项")])))
                    continue
                if len(parts) not in {5, 6} or not parts[3].startswith("r"):
                    raise ValueError("unknown card line")
                scope = parts[5] if len(parts) == 6 else None
                if scope is not None and not is_valid_card_scope(scope):
                    raise ValueError("invalid card scope column")
                cards.append(
                    OverviewCard(
                        filename=parts[0],
                        description=parts[4],
                        created_at=_time(parts[1]),
                        updated_at=_time(parts[2]),
                        revision=int(parts[3][1:]),
                        scope=scope,
                    )
                )
            except ValueError as exc:
                raise OverviewFormatError(f"overview of {label} has an unreadable line") from exc
        return cls(label, tuple(cards), tuple(children), omitted)


def _time(value: str) -> datetime:
    return parse_utc_z(value, invalid="overview time must be text", naive="overview time must include a timezone")


__all__ = [
    "Overview",
    "OverviewCard",
    "OverviewChild",
    "OverviewFormatError",
]
