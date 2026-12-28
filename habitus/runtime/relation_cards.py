"""关系卡片：``habitus/relations/<支>/<词的编号>.md``，一个词一张，只做记录，生产代码不读它。

每一代在算完权重表之后（``runtime.generation_steps.relation_cards_step``）拿这一代的表把这一支的卡片整份对一遍：表里自己做过
至少一次的词各写一张（内容挑法在 ``scene.weights.cards``，字段没变不写），不在这个集合里的卡片删掉。文件名用词的编号，名字
写在卡片里；"今天做过 X"的 X 也写成名字，词表里查不到的写编号。

目录里只认"文件名是这一支的词的编号"的 ``.md`` 文件；别的条目（子目录、别的文件）不读、不删、不报。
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
from habitus.infrastructure.tree.files import TreeFiles
from habitus.infrastructure.tree.layout import RELATION_CARDS_DIRECTORY
from habitus.runtime.record_files import RecordFileError, RecordFiles, StoredRecord
from habitus.scene.weights.cards import CARD_WEIGHT_DECIMALS, CardSignal, WordCard, carded_words, word_card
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
        "min_segments",
        "raising",
        "lowering",
        "l2",
        "decay_gamma",
        "survival_buckets",
        "survival_beta",
    }
)
_LEGACY_KEYS = frozenset(
    {
        "id",
        "name",
        "natural_count",
        "usual_per_day",
        "last_day",
        "baseline_percent",
        "min_segments",
        "raising",
        "lowering",
        "step",
        "passes",
    }
)


@dataclass(frozen=True)
class RelationSync:
    """对一遍的结果：改写（含新建）几张、删几张。"""

    written: int
    deleted: int


def _render_body(fields: Mapping[str, Any]) -> list[str]:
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
            lines.append(f"- 没有（只列出现过至少 {fields['min_segments']} 段的信息）")
        for item in items:
            share = round(100 * item["done"] / item["segments"])
            lines.append(
                f"- {item['signal']}：权重 {item['weight']:g}；出现过 {item['segments']} 段，其中做了 {item['done']} 段（{share}%）"
            )
    return lines


def render_relation(fields: Mapping[str, Any]) -> str:
    """卡片正文：全部由字段拼出。"""

    lines = _render_body(fields)
    lines += [
        "",
        f"这一代用的正则 L2 {fields['l2']:g}、衰减 γ {fields['decay_gamma']:g}、"
        f"时段生存 {fields['survival_buckets']} 桶（β {fields['survival_beta']:g}）",
    ]
    return "\n".join(lines) + "\n"


def _render_legacy_relation(fields: Mapping[str, Any]) -> str:
    """升级前 v1/v2 关系卡片正文（仅用于严格校验未手改的存量旧卡片以便平滑原地升级）。"""

    lines = _render_body(fields)
    lines += ["", f"这一代用的步子 α {fields['step']:g}、遍数 K {fields['passes']}"]
    return "\n".join(lines) + "\n"


class RelationCards:
    """一支的关系卡片目录。``tree_root`` 是整棵 habitus 树的根；``signals``、``min_segments`` 是两边各列几样、出现过几段才列。"""

    def __init__(
        self,
        tree_root: str | Path,
        *,
        lane: str,
        max_children: int,
        max_bytes: int,
        signals: int,
        min_segments: int,
    ) -> None:
        self.files = RecordFiles(
            tree_root,
            kind=RELATION_TYPE,
            keys=_KEYS,
            render=render_relation,
            max_children=max_children,
            max_bytes=max_bytes,
        )
        self._legacy_files = RecordFiles(
            tree_root,
            kind=RELATION_TYPE,
            keys=_LEGACY_KEYS,
            render=_render_legacy_relation,
            max_children=max_children,
            max_bytes=max_bytes,
        )
        self.lane, self.signals, self.min_segments = lane, signals, min_segments

    @property
    def directory(self) -> Path:
        return self.files.root / RELATION_CARDS_DIRECTORY / self.lane

    def _read_existing(self, path: Path) -> StoredRecord | None:
        """读盘上旧卡片：当前格式直接读；严格逐字节合法的未手改旧版（step/passes）也允许原地升级；手改或损坏的照旧报原错。"""

        try:
            return self.files.read(path)
        except RecordFileError as exc:
            try:
                return self._legacy_files.read(path)
            except RecordFileError:
                raise exc from None

    def sync(self, table: WeightTable, vocabulary: Vocabulary, *, now: datetime) -> RelationSync:
        if table.lane != self.lane or vocabulary.lane.value != self.lane:
            raise ValueError("the relation cards, the weight table and the vocabulary belong to different lanes")
        tree = self.files.files
        chosen = carded_words(table)
        stored = self._stored(tree) if tree.directory_exists(self.directory) else ()
        # 先把要改写的旧卡片都读一遍、新内容都算好，再删、再写：哪一张读不出就一张都不动，不留下一半新一半旧
        names = {str(word.id): word.name for word in vocabulary.words}
        planned = []
        for word in chosen:
            card = word_card(table, word, signals=self.signals, min_segments=self.min_segments)
            path = self._path(word)
            planned.append((path, self._fields(card, names), self._read_existing(path)))
        deleted = sum(tree.unlink(self._path(name)) for name in stored if name not in chosen)
        written = sum(self.files.write(path, fields, old=old, now=now) for path, fields, old in planned)
        return RelationSync(written, deleted)

    def _stored(self, tree: TreeFiles) -> tuple[str, ...]:
        """目录里的卡片名（去掉 ``.md``）：只认是文件、后缀是 ``.md``、文件名是这一支的词的编号的条目，别的条目不管。"""

        return tuple(
            sorted(
                Path(child.name).stem
                for child in tree.content_children(self.directory)
                if child.is_file() and Path(child.name).suffix == ".md" and self._is_card_name(Path(child.name).stem)
            )
        )

    def _is_card_name(self, stem: str) -> bool:
        try:
            word = ClassId.parse(stem)
        except KindIdError:
            return False
        return word.lane.value == self.lane and str(word) == stem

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
            "min_segments": self.min_segments,
            "raising": [_signal(item, names) for item in card.raising],
            "lowering": [_signal(item, names) for item in card.lowering],
            "l2": card.l2,
            "decay_gamma": card.decay_gamma,
            "survival_buckets": card.survival_buckets,
            "survival_beta": card.survival_beta,
        }


def _signal(item: CardSignal, names: Mapping[str, str]) -> dict[str, Any]:
    kind, *values = item.signal
    if kind == TODAY_DID:
        values = [names.get(value, value) for value in values]
    rounded = round(item.weight, CARD_WEIGHT_DECIMALS)
    return {
        "signal": " ".join([kind, *values]),
        "weight": 0.0 if rounded == 0.0 else rounded,
        "segments": item.segments,
        "done": item.done,
    }


__all__ = ["RELATION_TYPE", "RelationCards", "RelationSync", "render_relation"]
