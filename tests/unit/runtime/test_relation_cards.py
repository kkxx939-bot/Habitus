from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import yaml

from habitus.behavior.kinds.ids import ClassId, Lane
from habitus.behavior.kinds.model import Vocabulary, Word
from habitus.config import HabitusConfig
from habitus.runtime.scene import relation_cards
from habitus.scene.weights.model import WeightTable, WordEntry
from habitus.scene.weights.moments import TODAY_DID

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
        lane="session",
        through=THROUGH,
        l2=4.0,
        bias_l2=0.25,
        decay_gamma=0.93,
        ccd_sweeps=30,
        survival_buckets=6,
        survival_beta=0.6,
        words={str(WORD): entry},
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
    assert "这一代用的正则 L2 4、衰减 γ 0.93、时段生存 6 桶（β 0.6）" in text


def test_legacy_v2_relation_card_upgrades_cleanly_while_spoiled_card_still_aborts(tmp_path: Path) -> None:
    import json

    import pytest

    from habitus.runtime.record_files import RecordFileError

    config = _config(tmp_path)
    created_at = datetime(2026, 3, 1, tzinfo=UTC)
    cards = relation_cards(config, "session")
    legacy_fields = {
        "id": str(WORD),
        "name": "喝水",
        "natural_count": 10,
        "usual_per_day": 1.0,
        "last_day": THROUGH.isoformat(),
        "baseline_percent": 26.9,
        "min_segments": 10,
        "raising": [],
        "lowering": [],
        "step": 0.1,
        "passes": 1,
    }
    card_path = cards.directory / f"{WORD}.md"
    cards._legacy_files.write(card_path, legacy_fields, old=None, now=created_at)
    assert "这一代用的步子 α 0.1、遍数 K 1" in card_path.read_text(encoding="utf-8")

    pos_tiny = (TODAY_DID, "s-k0002")
    real_neg = (TODAY_DID, "s-k0003")
    entry = WordEntry(
        word=str(WORD),
        bias=-1.0,
        weights={TEN: -4e-5, pos_tiny: 4e-5, real_neg: -0.0001},
        presence={TEN: (10, 5), pos_tiny: (10, 5), real_neg: (10, 2)},
        natural_count=12,
        usual_per_day=1.0,
        last_day=THROUGH,
        recent_days=(THROUGH,),
        first_natural=date(2026, 3, 1),
    )
    table = WeightTable("session", THROUGH, 4.0, 0.25, 0.93, 30, 6, 0.6, {str(WORD): entry})
    vocabulary = Vocabulary(
        Lane.SESSION, (Word(WORD, 1, "喝水", None, "喝水这件事", "测试"),), {WORD: THROUGH}, revision=1, exited={}
    )
    synced = cards.sync(table, vocabulary, now=datetime(2026, 3, 20, tzinfo=UTC))
    assert synced.written == 1 and synced.deleted == 0
    upgraded = card_path.read_text(encoding="utf-8")
    assert "这一代用的正则 L2 4、衰减 γ 0.93、时段生存 6 桶（β 0.6）" in upgraded
    assert "权重 0；" not in upgraded and "权重 -0；" not in upgraded
    assert "权重 -0.0001；" in upgraded
    meta = json.loads(upgraded.split("HABITUS_FIELDS", 1)[1].split("\n", 1)[1].rsplit("\n-->", 1)[0])
    assert meta["revision"] == 2
    assert meta["created_at"] == "2026-03-01T00:00:00.000000Z"
    assert meta["fields"]["raising"] == []
    assert [item["weight"] for item in meta["fields"]["lowering"]] == [-0.0001]

    spoiled_path = tmp_path / "spoiled_data"
    spoiled_payload = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    spoiled_payload["storage"]["root"] = str(spoiled_path)
    spoiled_cfg = HabitusConfig.from_mapping(spoiled_payload)
    spoiled_cards = relation_cards(spoiled_cfg, "session")
    bad_file = spoiled_cards.directory / f"{WORD}.md"
    spoiled_cards._legacy_files.write(bad_file, legacy_fields, old=None, now=created_at)
    bad_file.write_text(
        bad_file.read_text(encoding="utf-8").replace("自己做过", "做过了"), encoding="utf-8", newline="\n"
    )
    with pytest.raises(RecordFileError, match="rendered from its own fields"):
        spoiled_cards.sync(table, vocabulary, now=datetime(2026, 3, 20, tzinfo=UTC))

    card_path.write_text(
        card_path.read_text(encoding="utf-8").replace("自己做过", "做过了"), encoding="utf-8", newline="\n"
    )
    with pytest.raises(RecordFileError, match="rendered from its own fields"):
        cards.sync(table, vocabulary, now=datetime(2026, 3, 21, tzinfo=UTC))
