"""关系卡片：``habitus/relations/<支>/<词的编号>.md``，一个词一张，只做记录，生产代码不读它。

每一代在算完权重表之后（``runtime.generation_steps.relation_cards_step``）拿这一代的表把这一支的卡片整份对一遍：表里自己做过
至少一次的词各写一张（内容挑法在 ``scene.weights.cards``，字段没变不写），不在这个集合里的卡片删掉。文件名用词的编号，名字
写在卡片里；"今天做过 X"的 X 也写成名字，词表里查不到的写编号。

目录里有子目录是旧写法（一对词一张、``<前因>/<后果>--<段>.md``）留下的：不读、不删、不迁移，这一步报错并点名那些目录。
要改写的旧卡片先全部读一遍再动手：有一张读不出（手改过、写坏了）这一步就报错，一张都不改。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from habitus.behavior.kinds.ids import ClassId, KindIdError
from habitus.behavior.kinds.model import Vocabulary
from habitus.infrastructure.tree.layout import RELATION_CARDS_DIRECTORY
from habitus.runtime.record_files import RecordFileError, RecordFiles
from habitus.scene.weights.cards import CardSignal, WordCard, carded_words, word_card
from habitus.scene.weights.model import WeightTable
from habitus.scene.weights.moments import TODAY_DID

RELATION_TYPE = "relation"
_KEYS = frozenset(
    {
        "id",
        "name",
        "natural_count",
        "usual_per_day",
        "last_day",
        "baseline_percent",
        "min_occurrences",
        "raising",
        "lowering",
        "step",
        "passes",
    }
)


class LeftoverCardDirectories(RecordFileError):
    """关系卡片目录里有旧写法留下的子目录。"""

    def __init__(self, directories: tuple[str, ...]) -> None:
        super().__init__(f"old relation card directories: {', '.join(directories)}")
        self.directories = directories


@dataclass(frozen=True)
class RelationSync:
    """对一遍的结果：改写（含新建）几张、删几张。"""

    written: int
    deleted: int


def render_relation(fields: Mapping[str, Any]) -> str:
    """卡片正文：全部由字段拼出。"""

    last = fields["last_day"] or "还没有"
    lines = [
        f"# {fields['name']}",
        "",
        f"- 编号：{fields['id']}",
        f"- 自己做过 {fields['natural_count']} 次；平时一天 {fields['usual_per_day']:g} 次；最近一次：{last}",
        f"- 什么信息都没有时的把握：{fields['baseline_percent']:g}%",
    ]
    for title, side in (("让它更可能发生的", "raising"), ("让它更不可能发生的", "lowering")):
        lines += ["", f"## {title}", ""]
        items = fields[side]
        if not items:
            lines.append(f"- 没有（只列出现过至少 {fields['min_occurrences']} 段的信息）")
        for item in items:
            share = round(100 * item["done"] / item["segments"])
            lines.append(
                f"- {item['signal']}：权重 {item['weight']:g}；出现过 {item['segments']} 段，其中做了 {item['done']} 段（{share}%）"
            )
    lines += ["", f"这一代用的步子 α {fields['step']:g}、遍数 K {fields['passes']}"]
    return "\n".join(lines) + "\n"


class RelationCards:
    """一支的关系卡片目录。``tree_root`` 是整棵 habitus 树的根；``signals``、``min_occurrences`` 是两边各列几样、出现过几段才列。"""

    def __init__(
        self,
        tree_root: str | Path,
        *,
        lane: str,
        max_children: int,
        max_bytes: int,
        signals: int,
        min_occurrences: int,
    ) -> None:
        self.files = RecordFiles(
            tree_root,
            kind=RELATION_TYPE,
            keys=_KEYS,
            render=render_relation,
            max_children=max_children,
            max_bytes=max_bytes,
        )
        self.lane, self.signals, self.min_occurrences = lane, signals, min_occurrences

    @property
    def directory(self) -> Path:
        return self.files.root / RELATION_CARDS_DIRECTORY / self.lane

    def sync(self, table: WeightTable, vocabulary: Vocabulary, *, now: datetime) -> RelationSync:
        if table.lane != self.lane or vocabulary.lane.value != self.lane:
            raise ValueError("the relation cards, the weight table and the vocabulary belong to different lanes")
        tree = self.files.files
        exists = tree.directory_exists(self.directory)
        if exists:
            leftovers = tuple(
                f"{RELATION_CARDS_DIRECTORY}/{self.lane}/{child.name}"
                for child in tree.content_children(self.directory)
                if child.is_dir()
            )
            if leftovers:
                raise LeftoverCardDirectories(leftovers)
        chosen = carded_words(table)
        stored = tree.markdown_names(self.directory) if exists else ()
        for name in stored:
            try:
                ClassId.parse(name)
            except KindIdError as exc:
                raise RecordFileError(f"relation card {name}.md is not named after a word of this lane") from exc
        # 先把要改写的旧卡片都读一遍、新内容都算好，再删、再写：哪一张读不出就一张都不动，不留下一半新一半旧
        names = {str(word.id): word.name for word in vocabulary.words}
        planned = []
        for word in chosen:
            card = word_card(table, word, signals=self.signals, min_occurrences=self.min_occurrences)
            path = self._path(word)
            planned.append((path, self._fields(card, names), self.files.read(path)))
        deleted = sum(tree.unlink(self._path(name)) for name in stored if name not in chosen)
        written = sum(self.files.write(path, fields, old=old, now=now) for path, fields, old in planned)
        return RelationSync(written, deleted)

    def _path(self, word: str) -> Path:
        return self.files.path(RELATION_CARDS_DIRECTORY, self.lane, f"{word}.md")

    def _fields(self, card: WordCard, names: Mapping[str, str]) -> dict[str, Any]:
        return {
            "id": card.word,
            "name": names.get(card.word, card.word),
            "natural_count": card.natural_count,
            "usual_per_day": card.usual_per_day,
            "last_day": None if card.last_day is None else card.last_day.isoformat(),
            "baseline_percent": round(100 * card.baseline, 1),
            "min_occurrences": self.min_occurrences,
            "raising": [_signal(item, names) for item in card.raising],
            "lowering": [_signal(item, names) for item in card.lowering],
            "step": card.step,
            "passes": card.passes,
        }


def _signal(item: CardSignal, names: Mapping[str, str]) -> dict[str, Any]:
    kind, *values = item.signal
    if kind == TODAY_DID:
        values = [names.get(value, value) for value in values]
    return {
        "signal": " ".join([kind, *values]),
        "weight": round(item.weight, 4),
        "segments": item.segments,
        "done": item.done,
    }


__all__ = ["RELATION_TYPE", "LeftoverCardDirectories", "RelationCards", "RelationSync", "render_relation"]
