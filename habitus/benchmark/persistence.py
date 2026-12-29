"""基准运行与 Judge 阶段共用的清单校验与耐久文件读写。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path


def prepare_resume_manifest(
    *,
    manifest_path: Path,
    existing_outputs: Sequence[Path],
    identity: Mapping[str, object],
    resume: bool,
    label: str,
    error_type: type[Exception],
) -> str:
    """校验续跑身份与既有产物一致性；禁止在缺少清单时复用旧输出。"""

    if manifest_path.exists():
        if not resume:
            raise error_type(f"{label} manifest exists; use --resume or a new output path")
        previous = read_json_object(manifest_path, label=f"{label} manifest", error_type=error_type)
        if previous.get("identity") != identity:
            raise error_type(f"{label} resume settings differ from the existing run")
        raw_started_at = previous.get("started_at")
        if isinstance(raw_started_at, str) and raw_started_at:
            return raw_started_at
        return datetime.now(UTC).isoformat()
    if any(path.exists() for path in existing_outputs):
        if not resume:
            raise error_type(f"{label} output exists; use --resume or a new output path")
        raise error_type(f"{label} resume requires a matching manifest when existing outputs are present")
    return datetime.now(UTC).isoformat()


def write_manifest(
    path: Path,
    schema_version: str,
    status: str,
    started_at: str,
    identity: Mapping[str, object],
    **extra: object,
) -> None:
    write_json(
        path,
        {
            "schema_version": schema_version,
            "status": status,
            "started_at": started_at,
            "updated_at": datetime.now(UTC).isoformat(),
            "identity": identity,
            **extra,
        },
    )


def ingest_identity_of(identity: Mapping[str, object]) -> dict[str, object]:
    return {
        "config_fingerprint": identity["config_fingerprint"],
        "chat": identity["chat"],
        "code_revision": identity["code_revision"],
        "source_tree_sha256": identity["source_tree_sha256"],
    }


def reuse_ingested_sample(
    *,
    manifest_path: Path,
    ingest_path: Path,
    sample_id: str,
    sample_digest: str,
    resume: bool,
    ingested_ids: set[str],
    ingest_identity: Mapping[str, object],
    error_type: type[Exception],
) -> bool:
    if not manifest_path.exists():
        return False
    manifest = read_json_object(manifest_path, label="benchmark manifest", error_type=error_type)
    if manifest.get("sample_digest") != sample_digest:
        raise error_type(f"sample work tree differs from dataset: {sample_id}")
    if manifest.get("ingest_identity") != ingest_identity:
        raise error_type(f"sample work tree ingest settings differ: {sample_id}")
    if not resume:
        raise error_type(f"sample work tree already contains an import: {sample_id}")
    if sample_id not in ingested_ids:
        append_jsonl(ingest_path, manifest)
        ingested_ids.add(sample_id)
    return True


def read_json_object(path: Path, *, label: str, error_type: type[Exception]) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise error_type(f"invalid {label}: {path}") from exc
    if not isinstance(value, Mapping):
        raise error_type(f"{label} must be an object: {path}")
    return value


def read_jsonl(path: Path, *, error_type: type[Exception]) -> tuple[Mapping[str, object], ...]:
    result: list[Mapping[str, object]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise error_type(f"JSONL contains an empty line at {line_number}")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise error_type(f"JSONL is invalid at line {line_number}") from exc
        if not isinstance(value, Mapping):
            raise error_type(f"JSONL line {line_number} must be an object")
        result.append(value)
    return tuple(result)


def read_jsonl_unique_keys(path: Path, *, field: str, label: str, error_type: type[Exception]) -> set[str]:
    if not path.exists():
        return set()
    keys: set[str] = set()
    for value in read_jsonl(path, error_type=error_type):
        key = value.get(field)
        if not isinstance(key, str) or not key.strip():
            raise error_type(f"{label} record is missing {field}")
        if key in keys:
            raise error_type(f"{label} contains duplicate {field} entries")
        keys.add(key)
    return keys


def build_ingest_record(
    *,
    dataset: str,
    sample_id: str,
    source_id: str,
    sample_digest: str,
    ingest_identity: Mapping[str, object],
    session_count: int,
    kind_names: Sequence[str],
    message_count: int,
    job_count: int,
    committed_jobs: int,
    latency_ms: float,
) -> dict[str, object]:
    kinds: dict[str, int] = {}
    for kind in kind_names:
        kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "schema_version": "habitus_benchmark_ingest_v1",
        "dataset": dataset,
        "sample_id": sample_id,
        "source_id": source_id,
        "sample_digest": sample_digest,
        "ingest_identity": dict(ingest_identity),
        "session_count": session_count,
        "message_count": message_count,
        "job_count": job_count,
        "committed_job_count": committed_jobs,
        "memory_document_count": len(kind_names),
        "memory_documents_by_kind": dict(sorted(kinds.items())),
        "ingest_latency_ms": latency_ms,
        "completed_at": datetime.now(UTC).isoformat(),
    }


def write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def append_jsonl(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.expanduser().resolve(strict=True).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "append_jsonl",
    "build_ingest_record",
    "file_sha256",
    "ingest_identity_of",
    "prepare_resume_manifest",
    "read_json_object",
    "read_jsonl",
    "read_jsonl_unique_keys",
    "reuse_ingested_sample",
    "write_json",
    "write_manifest",
]
