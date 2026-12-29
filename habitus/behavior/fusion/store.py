"""行为判断存储：内容身份命名、只创建不覆盖，归约发布后释放。"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from habitus.behavior.fusion.config import BehaviorFusionConfig
from habitus.behavior.fusion.derivation import DurableJudgement, judgement_payload
from habitus.behavior.fusion.errors import BehaviorFusionError, BehaviorFusionLimitError
from habitus.behavior.kinds.ids import KindIdError, lane_of_token
from habitus.infrastructure.store.filesystem import (
    DurablePathIntegrityError,
    ImmutableArtifactConflictError,
    atomic_create_bytes,
    atomic_temporary_destination,
    durable_unlink,
    list_real_directory,
    read_regular_bytes,
)

JUDGEMENT_SCHEMA_VERSION = "behavior_judgement_v5"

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
    }
)
_JUDGEMENT_FILE = re.compile(r"^(?P<judgement_id>[0-9a-f]{64})\.json$")

# 释放门槛不是保留期而是消费：归约发布后 ``discard``；读还没落树的判断的读这里、已落树的读树。观测同理在链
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
        """落盘一份已经派生好的判断记录。"""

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
            # 点出是哪个文件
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
            # 只认这一版：报出盘上是哪一版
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


__all__ = ["JUDGEMENT_SCHEMA_VERSION", "BehaviorJudgementStore"]
