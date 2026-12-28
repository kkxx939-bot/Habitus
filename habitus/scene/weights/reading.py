"""白天读：给权重表、今天到此刻为止的事、今天的日历，出一个词这一刻的把握，和去掉这一刻新出现的信息以后的把握；或者表里每个
词到此刻为止还开着的那一段（``open_segments``，白天找第一次到线用）。

和换代用同一套切段（``moments.cut_word_day``），只是最后一段不结束并开启推理拨钟（``advance_progress=True``，与夜间
``cut_day`` 严格同构）；生存桶数与缩放系数 β 只从表里取，不看配置的开关、不现算。"这一刻"是今天到此刻为止的最后一个时刻；
刚开了一段（一天开始，或这个词 / 它的下级刚做完）时，这一段开头那几样都是新的，去掉以后只剩常数项（及该刻尾生存项）。
"""

from __future__ import annotations

from collections.abc import Sequence

from habitus.scene.weights.config import WeightsConfig
from habitus.scene.weights.model import DayCalendar, Event, Reading, Segment, WeightsError, WeightTable
from habitus.scene.weights.moments import WordPrior, cut_word_day, day_occurrences


def read_moment(
    table: WeightTable, events: Sequence[Event], calendar: DayCalendar, config: WeightsConfig, word: str
) -> Reading | None:
    """``events``：这条 lane 今天到此刻为止的事（可以带昨天的，跨午夜并成一次要用）。

    表里没有这个词、今天还没有事、或者这个词从没自然发生过而今天也还没自然发生，不出把握（``None``）；今天才第一次
    自然发生的词，自己做完之前也不出。
    """

    if calendar.day <= table.through:
        raise WeightsError("a table is used only for days after its cutoff")
    entry = table.words.get(word)
    if entry is None:
        return None
    ordered = day_occurrences(table.lane, events, calendar.day, config)
    prior = WordPrior.of(entry)
    segments = cut_word_day(
        word,
        ordered,
        prior,
        calendar,
        (),
        config,
        closed=False,
        survival_buckets=table.survival_buckets if table.survival_beta > 0.0 else 0,
        advance_progress=True,
    )
    if not segments:
        return None
    segment = segments[-1]
    moment = segment.moments[-1]
    return Reading(
        word=word,
        at=moment.at,
        confidence=entry.confidence(
            moment.present,
            at=moment.at,
            day=calendar.day,
            segment_number=segment.number,
            survival_beta=table.survival_beta,
        ),
        without_new=entry.confidence(
            moment.without_new,
            at=moment.at,
            day=calendar.day,
            segment_number=segment.number,
            survival_beta=table.survival_beta,
        ),
        new=moment.new,
        present=moment.present,
        segment_number=segment.number,
    )


def open_segments(
    table: WeightTable, events: Sequence[Event], calendar: DayCalendar, config: WeightsConfig
) -> dict[str, Segment]:
    """表里每个词到此刻为止还开着的那一段（带着它的每个时刻和开这一段时今天已经切了几次）；切不出段的词不在里面。

    和对每个词各调一次 ``read_moment`` 切出来的是同一段，只是今天的事只并一次、各词共用。
    """

    if calendar.day <= table.through:
        raise WeightsError("a table is used only for days after its cutoff")
    ordered = day_occurrences(table.lane, events, calendar.day, config)
    found: dict[str, Segment] = {}
    for word, entry in table.words.items():
        prior = WordPrior.of(entry)
        segments = cut_word_day(
            word,
            ordered,
            prior,
            calendar,
            (),
            config,
            closed=False,
            survival_buckets=table.survival_buckets if table.survival_beta > 0.0 else 0,
            advance_progress=True,
        )
        if segments:
            found[word] = segments[-1]
    return found


__all__ = ["open_segments", "read_moment"]
