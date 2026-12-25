"""把行为树读成截止到某一天的事件序列。行为树的读法只写在这里，语义树、``temporal`` 与权重表都不自己读、自己判。

只有组合根调用本模块（架构测试钉死）：它 import 行为树与词表的编号规则，读者只 import 纯值的 ``series.model``。

读法：

- 只读不写；只读截止日之前的日子（截止日 N 读 N 之前，已封口）；
- ``original_name`` 非空的 occurrence 是撞车消歧的已知重复，机械跳过——标记在写入时由归约层打好，这里只认标记、
  不做判重（判重只在融合层解决）；
- ``kind_token`` 先过组合根注入的换算口（``KindResolution``：删掉的节点换成最近的活着的上级，裁定 101），再在这里分流（裁定 18、19）：类编号进序列（``classified``）；「表外」「待定」进序列但不是类（只占先后顺序）；
  「非事件」不进序列，连顺序里也当它不存在；既不是编号也不是占位标记的硬拒；lane 取编号前缀；
- 观测空白三种都进（``GapKind``），按本地日切开、只留截止日之前那几天的段；空白的类型在这里翻译一次，上游改名时以未知取值硬失败；
- ``reminded`` 原样带着：被提醒过的发生要不要算进自然率，是消费方的事（``temporal`` 算它做了、但不是自然发生，见 ``temporal.episodes``）。

白天读（裁定 119）：``SeriesReader.read_days`` 按天直接读几天的事件（不走按天缓存、不碰脏日日志和读者水位、不读空白——今天的
树一直在变，缓存只靠脏日日志失效），另交回这几天全部事件文档的 ``chain_digest``；``unsealed_records`` 把还没落树的判断（桥交的
普通值）转成序列记录。三条路的跳过、换算、认词是同一份代码（``_counted``）。

两条 lane 各是一整套（裁定 35）：行为树、语义树各有会话、物理两支，各读各的，这里读到的一棵行为树里只有一条
lane 的记录与空白。序列上的 ``lane`` 字段（取自编号前缀）与下游按 lane 分组的逻辑因此总是只有一组——留着不影响结果，
要删是动行为树与语义树的事。
"""

# TODO(BHV-SESSION-LANE-001): 会话 lane 一轮一条后同类相邻记录常只隔几分钟；切分归词表与融合，读法不在这里改。

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import date, datetime, timedelta
from typing import Any

from habitus.behavior.document import BehaviorDocument
from habitus.behavior.kinds.counted import uncounted
from habitus.behavior.kinds.ids import KindIdError, Lane, is_word, lane_of_token
from habitus.behavior.schema.vocabulary import PROMPTERS
from habitus.behavior.tree import BehaviorAddress, BehaviorKind, BehaviorTree
from habitus.behavior.tree.dirty_days import DirtyDayLog
from habitus.behavior.uri import BehaviorURI
from habitus.foundation.intervals import standing_pieces
from habitus.series.model import (
    EventSeries,
    GapKind,
    KindResolution,
    SeriesError,
    SeriesGap,
    SeriesRecord,
    SkippedRecord,
    SkipReason,
    standing_parts,
)


class SeriesReader:
    """按天缓存行为树文档，每代在内存里重新拼整份序列。

    序列不能按天拆开增量算：空白按截止时刻截断、证伪看全部记录的起点、并行关系跨天——所以缓存的是解码好的文档，拼装
    每次全量重做。哪些天要重读看归约记下的脏日日志（``behavior.tree.dirty_days``）：读到第几号按读者名（``name``）落在日志
    旁边，日志只截到全部读者里最小的水位（一个读者截掉了别的读者还没读的日子，那个读者就漏读那一天）；
    第一次读（缓存是空的）先记下日志读到哪、再读全部日子，期间新记的日子下一次照常重读。新出现的日子（树上有、缓存里没有）
    当场读。"""

    def __init__(
        self,
        tree: BehaviorTree,
        logs: Sequence[DirtyDayLog] = (),
        *,
        name: str = "series",
        kinds: KindResolution | None = None,
    ) -> None:
        self.tree = tree
        self.logs = tuple(logs)
        #: ``kind_token`` 的换算口（缓存的是解码好的文档，换算每次拼装时按此刻的词表重做）。
        self.kinds = kinds
        #: 读者名：消费水位按它落盘（同一份日志的几个读者各记各的）。
        self.name = name
        self._days: dict[tuple[BehaviorKind, date], tuple[BehaviorDocument, ...]] = {}
        self._read_through: list[int] | None = None

    def read(self, *, cutoff: date) -> EventSeries:
        """截止到 ``cutoff`` 的序列：截止日之前每一天的 occurrence 与空白。"""

        if isinstance(cutoff, datetime):
            raise SeriesError("cutoff must be a date")
        if not self.logs:
            # 没有脏日日志就不知道哪天变过：不缓存，每次照读（缓存了只会把改过的日子一直读成旧的）
            self._days.clear()
        self._forget_dirty_days()
        return _assemble(
            self._documents(BehaviorKind.OCCURRENCE, cutoff),
            self._documents(BehaviorKind.GAP, cutoff),
            cutoff,
            None if self.kinds is None else self.kinds(),
            self.tree.uri_for,
        )

    def read_days(
        self, days: Collection[date], *, resolve: Callable[[str], str] | None = None
    ) -> tuple[EventSeries, frozenset[str]]:
        """这几天的事件读成序列记录（截止日是最晚那天的后一天），和这几天全部事件文档（被跳过的也算）的 ``chain_digest``。
        每次直接读树：不用、不改按天缓存，不碰脏日日志和水位，不读空白。``resolve`` 给了就用它换算（调用方一轮里别处也用
        同一版），不给按此刻的词表现取一次。"""

        wanted = sorted(set(days))
        if not wanted:
            raise SeriesError("read_days needs at least one day")
        documents = [document for day in wanted for document in self.tree.read_day(BehaviorKind.OCCURRENCE, day)]
        chains = frozenset(_text(document.fields.get("chain_digest"), "chain_digest") for document in documents)
        if resolve is None:
            resolve = None if self.kinds is None else self.kinds()
        return _assemble(documents, (), wanted[-1] + timedelta(days=1), resolve, self.tree.uri_for), chains

    def _forget_dirty_days(self) -> None:
        if self._read_through is None:
            # 缓存是空的、这一次全读：水位记到日志此刻的最后一号（落盘，别的读者截日志时不越过它）
            self._read_through = [log.last() for log in self.logs]
            for log, last in zip(self.logs, self._read_through, strict=True):
                log.advance(self.name, last)
            return
        for index, log in enumerate(self.logs):
            last, days = log.after(self._read_through[index])
            for day in days:
                for kind in (BehaviorKind.OCCURRENCE, BehaviorKind.GAP):
                    self._days.pop((kind, day), None)
            self._read_through[index] = last
            log.advance(self.name, last)

    def _documents(self, kind: BehaviorKind, cutoff: date) -> list[BehaviorDocument]:
        found: list[BehaviorDocument] = []
        for day in self.tree.days(kind):
            if day >= cutoff:
                continue
            key = (kind, day)
            if key not in self._days:
                self._days[key] = self.tree.read_day(kind, day)
            found.extend(self._days[key])
        return found


def _assemble(
    occurrences: Sequence[BehaviorDocument],
    gap_documents: Sequence[BehaviorDocument],
    cutoff: date,
    resolve: Callable[[str], str] | None,
    uri_of: Callable[[BehaviorAddress], BehaviorURI],
) -> EventSeries:
    """``uri_of`` 是这一支的视图给的地址（地址带支，裁定 112）。"""

    records: list[SeriesRecord] = []
    skipped: list[SkippedRecord] = []
    recovered: dict[date, set[tuple[datetime, datetime]]] = {}
    for document in occurrences:
        uri = str(uri_of(document.address))
        day = document.address.occurred_on
        counted = _counted(document.fields, day, uri, resolve)
        started_at = _local(document.fields.get("started_at"), "started_at")
        last_observed_at = _local(document.fields.get("last_observed_at"), "last_observed_at")
        recovered.setdefault(day, set()).add((started_at, last_observed_at))
        if isinstance(counted, SkipReason):
            skipped.append(SkippedRecord(uri, day, counted))
            continue
        records.append(counted)
    # 空白在这里消解一次：ERROR 按同起止恢复证据精准作废（含续话/非事件/零长轮，不跨会话误抹），其余走 standing_parts
    starts: dict[date, list[datetime]] = {}
    for record in records:
        starts.setdefault(record.day, []).append(record.started_at)
    for moments in starts.values():
        moments.sort()
    gaps = [
        part
        for document in gap_documents
        for part in _standing_gap(_gap(document, uri_of), starts, recovered)
        if part.started_at.date() < cutoff
    ]
    return EventSeries(
        cutoff=cutoff,
        records=tuple(sorted(records, key=lambda item: (item.started_at, item.uri))),
        gaps=tuple(sorted(gaps, key=lambda item: (item.started_at, item.uri))),
        skipped=tuple(sorted(skipped, key=lambda item: (item.day, item.uri))),
    )


def _standing_gap(
    gap: SeriesGap,
    starts: Mapping[date, Sequence[datetime]],
    recovered: Mapping[date, Collection[tuple[datetime, datetime]]],
) -> tuple[SeriesGap, ...]:
    if gap.kind is GapKind.ERROR:
        pieces = standing_pieces(
            gap.started_at,
            gap.ended_at,
            voidable=True,
            starts_on=lambda day: starts.get(day, ()),
            recovered_on=lambda day: recovered.get(day, ()),
        )
        return tuple(SeriesGap(uri=gap.uri, started_at=begin, ended_at=end, kind=gap.kind) for begin, end in pieces)
    return standing_parts(gap, lambda day: starts.get(day, ()))


def unsealed_records(
    rows: Sequence[Mapping[str, object]], *, resolve: Callable[[str], str] | None
) -> tuple[SeriesRecord, ...]:
    """还没落树的判断（桥交的普通值：``chain_digest``、``name``、``summary``、``started_at``、``last_observed_at``、
    ``kind_token``）读成序列记录：跳过、换算、认词和读树同一份代码；那一刻还不知道被没被提醒，一律当没有；日子是开始时刻
    （带本地偏移）的日子。地址写成 ``unsealed:<chain_digest>``，不会和树上的撞。"""

    found: list[SeriesRecord] = []
    for row in rows:
        started_at = _local(row.get("started_at"), "started_at")
        fields = {
            "name": row.get("name"),
            "summary": row.get("summary"),
            "started_at": started_at,
            "last_observed_at": row.get("last_observed_at"),
            "kind_token": row.get("kind_token"),
            "reminded": False,
        }
        uri = f"unsealed:{_text(row.get('chain_digest'), 'chain_digest')}"
        counted = _counted(fields, started_at.date(), uri, resolve)
        if isinstance(counted, SeriesRecord):
            found.append(counted)
    return tuple(found)


def _counted(
    fields: Mapping[str, Any], day: date, uri: str, resolve: Callable[[str], str] | None
) -> SeriesRecord | SkipReason:
    """一条 occurrence 的字段：不算数的原因，或者换算、认词以后的序列记录（换代、白天读树、白天读还没落树的判断都走这里）。"""

    reason = _skip(fields)
    if reason is not None:
        return reason
    raw_token = _text(fields.get("kind_token"), "kind_token")
    token = raw_token if resolve is None else resolve(raw_token)
    return _record(fields, day, uri, token, _lane(token), raw_token=raw_token)


def _skip(fields: Mapping[str, Any]) -> SkipReason | None:
    if fields.get("original_name") is None:
        _text(fields.get("kind_token"), "kind_token")
    try:
        reason = uncounted(fields)
    except KindIdError as exc:
        raise SeriesError(f"kind_token is neither a class id nor a marker: {fields.get('kind_token')!r}") from exc
    return None if reason is None else SkipReason(reason)


def _record(
    fields: Mapping[str, Any],
    day: date,
    uri: str,
    token: str,
    lane: Lane,
    *,
    raw_token: str | None = None,
) -> SeriesRecord:
    started_at = _local(fields.get("started_at"), "started_at")
    return SeriesRecord(
        uri=uri,
        name=_text(fields.get("name"), "name"),
        day=day,
        started_at=started_at,
        # 统一到开始时刻的偏移：同一条记录的两个时刻用同一种写法，读出来的摘要才不随写入方的偏移变
        last_observed_at=_local(fields.get("last_observed_at"), "last_observed_at").astimezone(started_at.tzinfo),
        kind_token=token,
        lane=lane.value,
        # 是一个词的编号才算归了类；「表外」「待定」是一件没有归类的事（裁定 101）
        classified=is_word(token),
        reminded=_flag(fields.get("reminded")),
        summary=_text(fields.get("summary"), "summary"),
        prompted_by=_prompter(fields.get("prompted_by")),
        raw_kind_token=raw_token,
    )


def _gap(document: BehaviorDocument, uri_of: Callable[[BehaviorAddress], BehaviorURI]) -> SeriesGap:
    raw = document.fields.get("gap_kind")
    try:
        kind = GapKind(raw)
    except ValueError as exc:
        raise SeriesError(f"unknown gap kind: {raw!r}") from exc
    return SeriesGap(
        uri=str(uri_of(document.address)),
        started_at=_local(document.fields.get("started_at"), "started_at"),
        ended_at=_local(document.fields.get("ended_at"), "ended_at"),
        kind=kind,
    )


def _lane(token: str) -> Lane:
    try:
        return lane_of_token(token)
    except KindIdError as exc:
        raise SeriesError(f"kind_token is neither a class id nor a marker: {token!r}") from exc


def _text(raw: object, field: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise SeriesError(f"{field} must be non-empty text")
    return raw


def _prompter(value: object) -> str | None:
    if value is None:
        return None
    if value not in PROMPTERS:
        raise SeriesError(f"prompted_by must be one of {sorted(PROMPTERS)}")
    return str(value)


def _flag(raw: object) -> bool:
    if not isinstance(raw, bool):
        raise SeriesError("reminded must be a boolean")
    return raw


def _local(raw: object, field: str) -> datetime:
    """行为树上的时间是本地时刻加显式偏移，原样保留。"""

    if isinstance(raw, datetime):
        parsed = raw
    else:
        try:
            parsed = datetime.fromisoformat(_text(raw, field))
        except ValueError as exc:
            raise SeriesError(f"{field} is not a timestamp") from exc
    if parsed.utcoffset() is None:
        raise SeriesError(f"{field} must carry its local offset")
    return parsed


__all__ = ["unsealed_records"]
