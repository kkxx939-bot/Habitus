"""权重表：事件序列进，每个词的权重表和某一刻的把握出。算法部分不调模型、不碰盘。

算法只依赖自己、``series.model``、``temporal``、``conditions`` 与标准库；数值从 ``WeightsConfig`` 进。
对外三件事：``train_table``（一条 lane 的历史 → 权重表）、``cut_day``（某一天完整的事 → 每个词的段和时刻）、
``read_moment``（白天某个词这一刻的把握）。后两件和训练用同一套切段（``cut_word_day``）。
``cards`` 从表里挑关系卡片上的内容，``crossings`` 算某一天每一段第一次过线，``daytime`` 拿白天记下的过线对事后算的那一天对账
（都是纯函数）；落盘只在 ``document``、``crossing_document``（编码）与 ``store``、``crossing_store``（存），包根不导出它们。
"""

from habitus.scene.weights.adapter import day_calendar, events_of, lane_history, unseen_of
from habitus.scene.weights.config import LONGER, NEVER, WeightsConfig
from habitus.scene.weights.model import (
    Answer,
    DayCalendar,
    Event,
    LaneHistory,
    Moment,
    Reading,
    Segment,
    Signal,
    Unseen,
    WeightsError,
    WeightTable,
    WordEntry,
)
from habitus.scene.weights.moments import cut_day
from habitus.scene.weights.reading import open_segments, read_moment
from habitus.scene.weights.training import lane_segments, train_table

__all__ = [
    "LONGER",
    "NEVER",
    "Answer",
    "DayCalendar",
    "Event",
    "LaneHistory",
    "Moment",
    "Reading",
    "Segment",
    "Signal",
    "Unseen",
    "WeightTable",
    "WeightsConfig",
    "WeightsError",
    "WordEntry",
    "cut_day",
    "day_calendar",
    "events_of",
    "lane_history",
    "lane_segments",
    "open_segments",
    "read_moment",
    "train_table",
    "unseen_of",
]
