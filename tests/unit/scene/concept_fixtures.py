from __future__ import annotations

from datetime import UTC, datetime

from habitus.scene.concepts import (
    ConceptDefinition,
    ConceptOrigin,
    ConceptRole,
    ConceptSet,
    ConceptSource,
)
from habitus.series import EventSeries
from tests.unit.kind_ids import kind_id

CREATED = datetime(2026, 9, 26, 0, 0, tzinfo=UTC)
VOCABULARY = ConceptSource(ConceptOrigin.VOCABULARY)
LANE = "session"
CLASS_TITLES: set[str] = set()


def cid(name: str) -> str:
    return kind_id(name) if name in CLASS_TITLES else name


def base(title: str, definition: str | None = None, *, retired: bool = False) -> ConceptDefinition:
    CLASS_TITLES.add(title)
    class_id = kind_id(title)
    return ConceptDefinition(
        name=class_id,
        definition=definition or f"{title}这件事",
        role=ConceptRole.BEHAVIOR,
        source=VOCABULARY,
        created_at=CREATED,
        classes=(class_id,),
        lane=LANE,
        title=title,
        retired=retired,
    )


BEDTIME = base("就寝", "上床睡觉")
BREAKFAST = base("早餐", "早上的第一顿饭")
CODING = base("修改代码", "改动代码文件")
BALL = base("打球", "参与一场球类运动")
RUNNING = base("跑步", "跑步锻炼")

ALL_CONCEPTS = (BEDTIME, BREAKFAST, CODING, BALL, RUNNING)


def concept_set() -> ConceptSet:
    return ConceptSet(ALL_CONCEPTS)


def every_kind(series: EventSeries) -> ConceptSet:
    lanes = {record.kind_token: record.lane for record in series.records if record.classified}
    return ConceptSet(
        ConceptDefinition(
            name=token,
            definition=f"{token}这件事",
            role=ConceptRole.BEHAVIOR,
            source=VOCABULARY,
            created_at=CREATED,
            classes=(token,),
            lane=lane,
            title=token,
        )
        for token, lane in sorted(lanes.items())
    )


__all__ = [
    "ALL_CONCEPTS",
    "BALL",
    "BEDTIME",
    "BREAKFAST",
    "CLASS_TITLES",
    "CODING",
    "CREATED",
    "LANE",
    "RUNNING",
    "VOCABULARY",
    "base",
    "cid",
    "concept_set",
    "every_kind",
]
