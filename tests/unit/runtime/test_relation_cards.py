"""关系卡片经组合根的造法、默认配置（裁定 123）：一样信息出现过 10 段才列上卡片，9 段的不列；卡片里写"只列出现过至少 10 段
的信息"。"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import yaml

from habitus.behavior.kinds.ids import ClassId, Lane
from habitus.behavior.kinds.model import Vocabulary, Word
from habitus.config import HabitusConfig
from habitus.runtime.scene import relation_cards
from habitus.scene.weights.model import WeightTable, WordEntry

EXAMPLE = Path(__file__).resolve().parents[3] / "habitus" / "config" / "example.yaml"
THROUGH = date(2026, 3, 19)
WORD = ClassId(Lane.SESSION, 1)
NINE, TEN = ("自己离上次", "昨天"), ("自己离上次", "2–8 天")


def _config(tmp_path: Path) -> HabitusConfig:
    payload = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    payload["storage"]["root"] = str(tmp_path / "data")
    return HabitusConfig.from_mapping(payload)


def test_with_the_default_config_a_signal_seen_in_ten_segments_is_listed_and_nine_is_not(tmp_path: Path) -> None:
    config = _config(tmp_path)
    entry = WordEntry(
        word=str(WORD),
        bias=-1.0,
        weights={NINE: 2.0, TEN: 1.0},
        presence={NINE: (9, 8), TEN: (10, 6)},
        natural_count=12,
        usual_per_day=1.0,
        last_day=THROUGH,
        recent_days=(THROUGH,),
        first_natural=date(2026, 3, 1),
    )
    table = WeightTable(
        lane="session", through=THROUGH, step=0.1, passes=10, words={str(WORD): entry}, day_progress_bounds=None
    )
    vocabulary = Vocabulary(
        Lane.SESSION, (Word(WORD, 1, "喝水", None, "喝水这件事", "测试"),), {WORD: THROUGH}, revision=1, exited={}
    )
    cards = relation_cards(config, "session")
    assert cards.sync(table, vocabulary, now=datetime(2026, 3, 20, tzinfo=UTC)).written == 1
    text = (cards.directory / f"{WORD}.md").read_text(encoding="utf-8")
    assert "- 自己离上次 2–8 天：权重 1；出现过 10 段，其中做了 6 段（60%）" in text
    assert "自己离上次 昨天" not in text
    assert "- 没有（只列出现过至少 10 段的信息）" in text


def test_the_day_progress_signals_are_listed_like_any_other_under_their_plain_names(tmp_path: Path) -> None:
    config = _config(tmp_path)
    half, three_quarters, nine_tenths = ("今天过了", "一半"), ("今天过了", "四分之三"), ("今天过了", "九成")
    entry = WordEntry(
        word=str(WORD),
        bias=-1.0,
        weights={half: 1.5, three_quarters: -0.8, nine_tenths: -2.0},
        presence={half: (10, 6), three_quarters: (12, 2), nine_tenths: (9, 0)},
        natural_count=12,
        usual_per_day=1.0,
        last_day=THROUGH,
        recent_days=(THROUGH,),
        first_natural=date(2026, 3, 1),
    )
    bounds = ((half, 14.5), (three_quarters, 17.0), (nine_tenths, 19.5))
    table = WeightTable(
        lane="session", through=THROUGH, step=0.1, passes=10, words={str(WORD): entry}, day_progress_bounds=bounds
    )
    vocabulary = Vocabulary(
        Lane.SESSION, (Word(WORD, 1, "喝水", None, "喝水这件事", "测试"),), {WORD: THROUGH}, revision=1, exited={}
    )
    cards = relation_cards(config, "session")
    assert cards.sync(table, vocabulary, now=datetime(2026, 3, 20, tzinfo=UTC)).written == 1
    text = (cards.directory / f"{WORD}.md").read_text(encoding="utf-8")
    raising = text.split("## 让它更可能发生的")[1].split("## 让它更不可能发生的")[0]
    lowering = text.split("## 让它更不可能发生的")[1]
    assert "- 今天过了一半：权重 1.5；出现过 10 段，其中做了 6 段（60%）" in raising
    assert "- 今天过了四分之三：权重 -0.8；出现过 12 段，其中做了 2 段（17%）" in lowering
    assert "九成" not in text  # 只出现过 9 段，不够 card_min_segments
