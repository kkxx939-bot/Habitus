"""从宿主转写里取每一句人话当时所在的工作目录（原样，不归一；归一与落盘在组合根）。

只读适配器已经收下的同一份载荷，按适配器同一口径认出\"收成人话的那几条记录\"，按先后配到批里各条人话的规范序号上；
数不对时不硬配，只在整批目录一致时照配，否则整批记\"明确切到了一个认不出的目录\"（宁漏勿误）。

- ``codex_rollout``：``session_meta`` / ``turn_context`` 的 ``payload.cwd``，一句人话之前出现过才算这一句明确给了；
- ``claude_code``：每条记录自带的 ``cwd``（这条没有就用同批别的记录的）；
- ``opencode`` / ``zcode``：消息 ``info.path.root``（优先）、``info.path.cwd``、``info.cwd``，人的消息没有就取紧挨着的助手消息的；
- ``pi``：会话头 ``type == "session"`` 的 ``cwd``，只有首批带，挂在本批第一句人话上；
- ``dsh``：载荷或记录带会话头 ``cwd`` 才有，现有插件不带；
- 其余协议没有。

取不出任何东西时给空的 ``BatchWorkspaces``（由组合根按会话往前继承）。这里不抛：载荷已经由适配器校验过。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from habitus.pre.conversation.adapters import (
    CodexRolloutConversationAdapter,
    _claude_code_user_text,
    _kept_text_part,
    _responses_text,
    _without_hook_context,
)
from habitus.pre.conversation.messages import ConversationBatch, ConversationMessageRole

#: 每句人话：（规范序号, 原样目录或 None, 这一句是否明确给了目录）。
PromptCwd = tuple[int, str | None, bool]


@dataclass(frozen=True)
class BatchWorkspaces:
    """一批里的工作目录：会话头给的目录（及它是不是明确给的会话头），与每句人话的目录。"""

    session_cwd: str | None
    prompt_cwds: tuple[PromptCwd, ...]
    session_explicit: bool = False

    @property
    def empty(self) -> bool:
        return (
            not self.session_explicit
            and self.session_cwd is None
            and not any(explicit for _seq, _cwd, explicit in self.prompt_cwds)
        )


_EMPTY = BatchWorkspaces(None, ())
#: 每条收成人话的记录：（目录, 是否明确给了）。
_Spoken = tuple[str | None, bool]


def extract_batch_workspaces(protocol: str, payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    """这一批的工作目录；协议不认识或取不出时给空的。"""

    reader = _READERS.get(protocol.strip().lower())
    if reader is None:
        return _EMPTY
    try:
        return reader(_records(payload), payload, batch)
    except (TypeError, ValueError, KeyError, AttributeError):
        return _EMPTY


def _records(payload: object) -> tuple[Mapping[str, object], ...]:
    raw = payload.get("records") if isinstance(payload, Mapping) else payload
    if isinstance(raw, str) or not isinstance(raw, Sequence):
        return ()
    return tuple(item for item in raw if isinstance(item, Mapping))


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _role(item: Mapping[str, object]) -> str:
    role = item.get("role")
    return role.strip().lower() if isinstance(role, str) else ""


def _prompts(batch: ConversationBatch) -> tuple[int, ...]:
    return tuple(item.sequence for item in batch.messages if item.role is ConversationMessageRole.PROMPT)


def _align(batch: ConversationBatch, spoken: Sequence[_Spoken], session: str | None, explicit: bool) -> BatchWorkspaces:
    """把收成人话的记录按先后配到批里各句人话上；数对不上时整批目录一致才照配，否则整批明确记成认不出的目录。"""

    sequences = _prompts(batch)
    if len(spoken) == len(sequences):
        pairs = tuple((seq, cwd, given) for seq, (cwd, given) in zip(sequences, spoken, strict=True))
    else:
        seen = {cwd for cwd, given in spoken if given}
        only = next(iter(seen)) if len(seen) == 1 else None
        pairs = tuple((seq, only, bool(seen)) for seq in sequences)
    return BatchWorkspaces(session, pairs, explicit)


def _codex(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    prefixes = CodexRolloutConversationAdapter.host_context_prefixes
    current: str | None = None
    given = False
    session: str | None = None
    header = False
    spoken: list[_Spoken] = []
    for record in records:
        item = record.get("payload")
        if not isinstance(item, Mapping):
            continue
        if record.get("type") in {"session_meta", "turn_context"}:
            if "cwd" in item:
                current, given = _text(item.get("cwd")), True
                if record.get("type") == "session_meta":
                    session, header = current, True
                elif session is None and not header:
                    session = current
            continue
        if record.get("type") != "response_item" or item.get("type") != "message":
            continue
        if _role(item) != "user":
            continue
        content = _responses_text(item.get("content"))
        if content and not content.lstrip().startswith(prefixes):
            spoken.append((current, given))
    return _align(batch, spoken, session, header)


def _claude(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    kept = [r for r in records if r.get("type") in {"user", "assistant"} and r.get("isSidechain") is not True]
    kept = [r for r in kept if r.get("isMeta") is not True]
    session = next((cwd for r in kept if (cwd := _text(r.get("cwd"))) is not None), None)
    spoken: list[_Spoken] = []
    latest = session
    for record in kept:
        own = _text(record.get("cwd"))
        latest = own if own is not None else latest
        message = record.get("message")
        if not isinstance(message, Mapping) or _role(message) != "user":
            continue
        content = message.get("content")
        if _claude_user_spoken(record, content):
            spoken.append((latest, latest is not None))
    return _align(batch, spoken, session, False)


def _claude_user_spoken(record: Mapping[str, object], content: object) -> bool:
    if not _claude_code_user_text(record, content):
        return False
    if isinstance(content, str):
        return bool(content.strip())
    blocks = content if isinstance(content, Sequence) else ()
    return any(isinstance(block, Mapping) and block.get("type") == "text" for block in blocks)


def _opencode_path(info: Mapping[str, object]) -> str | None:
    path = info.get("path")
    if isinstance(path, Mapping):
        found = _text(path.get("root")) or _text(path.get("cwd"))
        if found is not None:
            return found
    return _text(info.get("cwd"))


def _opencode(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    rows: list[tuple[str, str | None, bool]] = []
    for record in records:
        info = record.get("info")
        if not isinstance(info, Mapping) or info.get("summary") is True or info.get("mode") == "compaction":
            continue
        role = _role(info)
        parts = record.get("parts")
        spoken = isinstance(parts, Sequence) and any(isinstance(p, Mapping) and _kept_text_part(p) for p in parts)
        rows.append((role, _opencode_path(info), role == "user" and spoken))
    session = next((path for _kind, path, _spoken in rows if path is not None), None)
    found: list[_Spoken] = []
    for index, (_kind, path, spoken) in enumerate(rows):
        if not spoken:
            continue
        near = path or _nearby_assistant_path(rows, index)
        found.append((near, near is not None))
    return _align(batch, found, session, False)


def _zcode(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    unhooked = (_without_hook_context(record) for record in records)
    return _opencode(tuple(item for item in unhooked if isinstance(item, Mapping)), payload, batch)


def _nearby_assistant_path(rows: Sequence[tuple[str, str | None, bool]], index: int) -> str | None:
    """人的消息没带目录时：同一轮后面紧接着的助手消息的，没有再取前面最近的助手消息的。"""

    for role, path, _spoken in rows[index + 1 :]:
        if role == "user":
            break
        if path is not None:
            return path
    for role, path, _spoken in reversed(rows[:index]):
        if role == "assistant" and path is not None:
            return path
    return None


def _pi(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    header = next((r for r in records if r.get("type") == "session" and isinstance(r.get("cwd"), str)), None)
    if header is None:
        return _EMPTY
    cwd = _text(header.get("cwd"))
    sequences = _prompts(batch)
    return BatchWorkspaces(cwd, ((sequences[0], cwd, True),) if sequences else (), True)


def _dsh(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    cwd = _text(payload.get("cwd")) if isinstance(payload, Mapping) else None
    for record in records:
        if cwd is not None:
            break
        data = record.get("data")
        if record.get("type") == "session":
            cwd = _text(record.get("cwd")) or (_text(data.get("cwd")) if isinstance(data, Mapping) else None)
    if cwd is None:
        return _EMPTY
    sequences = _prompts(batch)
    return BatchWorkspaces(cwd, ((sequences[0], cwd, True),) if sequences else (), True)


_Reader = Callable[[tuple[Mapping[str, object], ...], object, ConversationBatch], BatchWorkspaces]
_READERS: dict[str, _Reader] = {
    "codex_rollout": _codex,
    "claude_code": _claude,
    "opencode": _opencode,
    "zcode": _zcode,
    "pi": _pi,
    "dsh": _dsh,
}


__all__ = ["BatchWorkspaces", "PromptCwd", "extract_batch_workspaces"]
