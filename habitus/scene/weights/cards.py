"""关系卡片上的内容（只做记录，生产代码不读卡片）：一个词一张，从这一代的权重表里挑。

- 哪些词出卡片：表里自己做过至少一次（自然做的，``natural_count ≥ 1``）的词。
- 开头：自然做过几次、平时一天几次、最近一次是哪天；什么信息都没有时的把握（常数项换成的概率）。
- "让它更可能发生的"（权重为正）和"让它更不可能发生的"（权重为负）各列至多 ``signals`` 样，按权重绝对值从大到小；
  出现过的段数少于 ``min_segments`` 的不列。每样带权重、出现过几段、其中做了几段。
- 末尾：这一代用的正则 L2、活跃日衰减 γ、时段生存桶数与系数 β。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from habitus.scene.weights.model import Signal, WeightsError, WeightTable, sigmoid

#: 关系卡片展示权重的舍入小数位（过滤舍入后显示为 0 的极小求解器残差，避免在增减栏渲染"权重 0"）。
CARD_WEIGHT_DECIMALS = 4


@dataclass(frozen=True)
class CardSignal:
    signal: Signal
    weight: float
    segments: int
    done: int


@dataclass(frozen=True)
class WordCard:
    word: str
    natural_count: int
    usual_per_day: float
    last_day: date | None
    #: 什么信息都没有时的把握（0–1）。
    baseline: float
    raising: tuple[CardSignal, ...]
    lowering: tuple[CardSignal, ...]
    l2: float
    decay_gamma: float
    survival_buckets: int
    survival_beta: float


def carded_words(table: WeightTable) -> tuple[str, ...]:
    """这一代出卡片的词（按词排）。"""

    return tuple(sorted(word for word, entry in table.words.items() if entry.natural_count >= 1))


def word_card(table: WeightTable, word: str, *, signals: int, min_segments: int) -> WordCard:
    if signals < 1 or min_segments < 1:
        raise WeightsError("a card lists at least one signal and needs at least one occurrence")
    entry = table.words[word]
    listed = [
        CardSignal(signal, weight, *entry.presence[signal])
        for signal, weight in entry.weights.items()
        if signal in entry.presence and entry.presence[signal][0] >= min_segments
    ]
    raising = sorted(
        (item for item in listed if round(item.weight, CARD_WEIGHT_DECIMALS) > 0.0),
        key=lambda item: (-item.weight, item.signal),
    )
    lowering = sorted(
        (item for item in listed if round(item.weight, CARD_WEIGHT_DECIMALS) < 0.0),
        key=lambda item: (item.weight, item.signal),
    )
    return WordCard(
        word=word,
        natural_count=entry.natural_count,
        usual_per_day=entry.usual_per_day,
        last_day=entry.last_day,
        baseline=sigmoid(entry.bias),
        raising=tuple(raising[:signals]),
        lowering=tuple(lowering[:signals]),
        l2=table.l2,
        decay_gamma=table.decay_gamma,
        survival_buckets=table.survival_buckets,
        survival_beta=table.survival_beta,
    )


__all__ = ["CARD_WEIGHT_DECIMALS", "CardSignal", "WordCard", "carded_words", "word_card"]
