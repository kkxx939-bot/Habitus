"""行为判断存储：内容身份命名、只创建不覆盖，归约发布后释放。

判断按内容身份命名，所以同一条判断重复落盘天然幂等——不需要撞车比对，因为身份就是内容。

## 生命周期：发布即删

判断是原料不是数据，真正的数据只在行为树上。一条判断被归约链发布成 occurrence/gap、消费账本
写完之后，代码里再没有任何读者（融合上下文只回看封口窗口内的、归约只读未消费的），于是由归约
在同一轮里 ``discard``。本存储因此只保有尚未封口的最近一个窗口，全量枚举本来就该是这个规模；
"当日实况"的读者已封口部分读树、未封口部分读这里，不得假设这里有全天。

## 不能走 canonical_json

``foundation.integrity.canonicalize`` 会把 datetime 折成 UTC，而 ``started_at`` /
``last_observed_at`` 带的是本地偏移：东八区凌晨 00:30 折成 UTC 就掉到前一天，归约层按"人的
一天"做的任何聚合都会错。所以这里用固定键序 + 保留偏移的时间文本自行序列化，字节仍然确定
（``sort_keys`` + 固定分隔符），只是不折 UTC。

``judged_at`` 与 ``evidence_ready_at`` 相反，它们是"我们什么时候知道的"，没有本地日历含义，
一律归一到 UTC。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from habitus.behavior.fusion.config import BehaviorFusionConfig
from habitus.behavior.fusion.derivation import DurableJudgement, judgement_payload
from habitus.behavior.fusion.errors import BehaviorFusionError, BehaviorFusionLimitError
from habitus.behavior.kinds.ids import KindIdError, is_word, lane_of_token
from habitus.behavior.model import readable_text
from habitus.behavior.schema.vocabulary import RAISED_BY
from habitus.foundation.validation import is_nonblank_str
from habitus.infrastructure.store.filesystem import (
    DurablePathIntegrityError,
    ImmutableArtifactConflictError,
    atomic_create_bytes,
    atomic_temporary_destination,
    durable_unlink,
    list_real_directory,
    read_regular_bytes,
)

JUDGEMENT_SCHEMA_VERSION = "behavior_judgement_v4"

# 读路径按名字取这些键，所以写路径必须逐个要求它们存在——否则一条缺键的记录写得进、读不回，
# 而它会让 ``list()`` 抛裸 KeyError（连错误谱系都不在），且本层没有删除接口，枚举就此永久报废。
_JUDGEMENT_KEYS = frozenset(
    {
        "schema_version",
        "judgement_id",
        "judged_at",
        "evidence_ready_at",
        "started_at",
        "last_observed_at",
        "observation_ids",
        "source_refs",
        "subjects",
        "behavior",
        "goal",
        "summary",
        "basis",
        "status",
        "status_basis",
        "fusion_version",
        "prompt_version",
        "kind_token",
        "contents",
    }
)
_CONTENT_KEYS = frozenset({"quote", "text", "raised_by", "words", "deadline"})
_JUDGEMENT_FILE = re.compile(r"^(?P<judgement_id>[0-9a-f]{64})\.json$")

# 释放门槛不是保留期而是消费：归约发布后 ``discard``；"当日实况"已封口部分读树、未封口部分读这里。观测同理在链
# 发布后释放（``behavior/reduction/runner.py``），"已释放的观测均有覆盖记录"由融合覆盖索引
# （``behavior/fusion/coverage.py``，写在回执落盘同一步）保证。


class BehaviorJudgementStore:
    """在 behavior-root 下按 ``judgement_id`` 保存不可变判断。"""

    def __init__(self, behavior_root: str | Path, *, config: BehaviorFusionConfig | None = None) -> None:
        self.root = Path(behavior_root).expanduser().resolve(strict=False)
        resolved = config or BehaviorFusionConfig()
        self.config = resolved
        self.judgement_root = self.root / "fusion" / "judgements"

    def put(self, judgement: DurableJudgement) -> None:
        """落盘一条判断；内容身份保证重复写入幂等。"""

        self.put_payload(judgement_payload(judgement))

    def put_payload(self, payload: Mapping[str, Any]) -> None:
        """落盘一份已经派生好的判断记录。

        作业在检查点处暂存的就是这个形状，重放时直接从它落盘——不需要（也不能）重新派生，
        重新派生要再调一次模型。
        """

        if not isinstance(payload, Mapping) or "judgement_id" not in payload:
            raise BehaviorFusionError("a judgement payload must carry its judgement_id")
        identity = payload["judgement_id"]
        encoded = self._encode_record({"schema_version": JUDGEMENT_SCHEMA_VERSION, **dict(payload)})
        if not isinstance(identity, str):
            raise BehaviorFusionError("judgement_id must be lowercase SHA-256 text")
        self._require_decodable(encoded, identity)
        try:
            atomic_create_bytes(self._path(identity), encoded, artifact_root=self.root)
        except ImmutableArtifactConflictError as exc:
            existing = self._read_bytes(identity)
            if existing is None or existing != encoded:
                raise BehaviorFusionError("judgement identity collides with different stored content") from exc

    def read(self, judgement_id: str) -> dict[str, Any] | None:
        encoded = self._read_bytes(judgement_id)
        if encoded is None:
            return None
        try:
            record = self._decode(encoded)
        except BehaviorFusionError as exc:
            # 点出是哪个文件：旧版本的判断要人照报错手工处理（裁定 117）
            raise BehaviorFusionError(f"judgement file {self._path(judgement_id)}: {exc}") from exc
        if record["judgement_id"] != judgement_id:
            raise BehaviorFusionError("judgement filename does not match its judgement_id")
        return record

    def list(self) -> tuple[dict[str, Any], ...]:
        try:
            entries = list_real_directory(
                self.judgement_root,
                artifact_root=self.root,
                max_entries=self.config.max_judgement_files,
            )
        except DurablePathIntegrityError as exc:
            raise BehaviorFusionError("judgement directory is invalid or exceeds its bound") from exc
        identities: list[str] = []
        for entry in entries:
            temporary = atomic_temporary_destination(entry.name)
            if entry.is_file() and temporary is not None and _JUDGEMENT_FILE.fullmatch(temporary):
                continue
            match = _JUDGEMENT_FILE.fullmatch(entry.name)
            if not entry.is_file() or match is None:
                # 不匹配本存储命名规则的条目一定不是本存储写的（.DS_Store、同步副本）。为它们
                # 整库硬失败，等于让一次偶发污染永久瘫痪枚举。
                continue
            identities.append(match.group("judgement_id"))
        records = [self._required_read(identity) for identity in sorted(identities)]
        # 排序键的存在性由 ``_decode`` 的形状校验保证，这里不会再抛 KeyError。
        return tuple(sorted(records, key=lambda item: (item["evidence_ready_at"], item["judgement_id"])))

    def _required_read(self, judgement_id: str) -> dict[str, Any]:
        record = self.read(judgement_id)
        if record is None:
            raise BehaviorFusionError("judgement disappeared during enumeration")
        return record

    def _read_bytes(self, judgement_id: str) -> bytes | None:
        try:
            return read_regular_bytes(
                self._path(judgement_id),
                artifact_root=self.root,
                max_bytes=self.config.max_judgement_file_bytes,
            )
        except FileNotFoundError:
            return None
        except DurablePathIntegrityError as exc:
            raise BehaviorFusionError("judgement record cannot be read") from exc

    def _decode(self, encoded: bytes) -> dict[str, Any]:
        try:
            record = json.loads(encoded)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise BehaviorFusionError("judgement record is corrupt") from exc
        if not isinstance(record, dict):
            raise BehaviorFusionError("judgement record schema is invalid")
        if record.get("schema_version") != JUDGEMENT_SCHEMA_VERSION:
            # 旧版本的判断不迁移、直接拒（裁定 117）：报出盘上是哪一版，人照报错手工处理
            raise BehaviorFusionError(
                f"judgement record schema is invalid: {record.get('schema_version')!r} is not {JUDGEMENT_SCHEMA_VERSION}"
            )
        if set(record) != _JUDGEMENT_KEYS:
            missing = sorted(_JUDGEMENT_KEYS - set(record))
            unknown = sorted(set(record) - _JUDGEMENT_KEYS)
            raise BehaviorFusionError(f"judgement record shape is invalid: missing={missing} unknown={unknown}")
        if self._encode_record(record) != encoded:
            raise BehaviorFusionError("judgement record is not canonically encoded")
        token = record["kind_token"]
        if token is not None:
            try:
                lane_of_token(token)
            except KindIdError as exc:
                raise BehaviorFusionError(
                    f"judgement file {record['judgement_id']}.json: kind_token is neither a word id nor a marker: {token!r}"
                ) from exc
        _require_contents(record)
        return record

    def _require_decodable(self, encoded: bytes, judgement_id: str) -> None:
        record = self._decode(encoded)
        if record["judgement_id"] != judgement_id:
            raise BehaviorFusionError("judgement record does not carry its own identity")

    def discard(self, judgement_id: str) -> bool:
        """释放一条已被归约消费的判断；不存在时幂等返回 ``False``。"""

        return durable_unlink(self._path(judgement_id), artifact_root=self.root)

    def _path(self, judgement_id: str) -> Path:
        if _JUDGEMENT_FILE.fullmatch(f"{judgement_id}.json") is None:
            raise BehaviorFusionError("judgement_id must be lowercase SHA-256 text")
        return self.judgement_root / f"{judgement_id}.json"

    def _encode_record(self, record: dict[str, Any]) -> bytes:
        encoded = (
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode("utf-8")
        if len(encoded) > self.config.max_judgement_file_bytes:
            raise BehaviorFusionLimitError("judgement exceeds its configured file bound")
        return encoded


def _require_contents(record: Mapping[str, Any]) -> None:
    """记下的内容（裁定 117）：null（没记）或一组五格齐全的条目；文字规矩与行为树同一条，写得进就落得了树。"""

    contents = record["contents"]
    if contents is None:
        return
    where = f"judgement file {record['judgement_id']}.json: contents"
    if not isinstance(contents, list):
        raise BehaviorFusionError(f"{where} must be null or an array")
    for index, entry in enumerate(contents, start=1):
        if not isinstance(entry, dict) or set(entry) != _CONTENT_KEYS:
            raise BehaviorFusionError(f"{where}[{index}] must have exactly the keys {sorted(_CONTENT_KEYS)}")
        texts = [entry["quote"], entry["text"], *([] if entry["deadline"] is None else [entry["deadline"]])]
        if any(not is_nonblank_str(text) or not readable_text(text) for text in texts):
            raise BehaviorFusionError(f"{where}[{index}] quote, text and deadline must be plain non-empty text")
        if entry["raised_by"] not in RAISED_BY:
            raise BehaviorFusionError(f"{where}[{index}] raised_by must be one of {list(RAISED_BY)}")
        words = entry["words"]
        if (
            not isinstance(words, list)
            or len(set(map(str, words))) != len(words)
            or any(not isinstance(word, str) or not is_word(word) for word in words)
        ):
            raise BehaviorFusionError(f"{where}[{index}] words must be distinct word ids")


__all__ = ["JUDGEMENT_SCHEMA_VERSION", "BehaviorJudgementStore"]
