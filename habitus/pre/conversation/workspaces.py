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
    _tool_result_content,
    _without_hook_context,
)
from habitus.pre.conversation.messages import ConversationBatch, ConversationMessageRole
from habitus.pre.conversation.recall_strip import is_recall_tool_output, is_recall_workspace_tool

#: 每句人话：（规范序号, 原样目录或 None, 这一句是否明确给了目录）。
PromptCwd = tuple[int, str | None, bool]


@dataclass(frozen=True)
class BatchWorkspaces:
    """一批里的工作目录：会话头给的目录（及它是不是明确给的会话头），与每句人话的目录。"""

    session_cwd: str | None
    prompt_cwds: tuple[PromptCwd, ...]
    session_explicit: bool = False
    latest_cwd: str | None = None
    latest_explicit: bool = False
    message_cwds: tuple[PromptCwd, ...] = ()

    @property
    def empty(self) -> bool:
        return (
            not self.session_explicit
            and self.session_cwd is None
            and not self.latest_explicit
            and not any(explicit for _seq, _cwd, explicit in self.prompt_cwds)
            and not any(explicit for _seq, _cwd, explicit in self.message_cwds)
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


def _field_cwd(mapping: Mapping[str, object], key: str) -> tuple[str | None, bool]:
    if key not in mapping:
        return None, False
    return _text(mapping.get(key)), True


def _role(item: Mapping[str, object]) -> str:
    role = item.get("role")
    return role.strip().lower() if isinstance(role, str) else ""


def _prompts(batch: ConversationBatch) -> tuple[int, ...]:
    return tuple(item.sequence for item in batch.messages if item.role is ConversationMessageRole.PROMPT)


def _align(
    batch: ConversationBatch,
    spoken: Sequence[_Spoken],
    session: str | None,
    explicit: bool,
    *,
    batch_cwds: set[str | None] | None = None,
) -> BatchWorkspaces:
    """把收成人话的记录按先后配到批里各句人话上；数对不上时整批目录一致才照配，否则整批明确记成认不出的目录。"""

    sequences = _prompts(batch)
    if len(spoken) == len(sequences):
        pairs = tuple((seq, cwd, given) for seq, (cwd, given) in zip(sequences, spoken, strict=True))
    else:
        seen = {cwd for cwd, given in spoken if given}
        if batch_cwds:
            seen |= batch_cwds
        only = next(iter(seen)) if len(seen) == 1 else None
        pairs = tuple((seq, only, bool(seen)) for seq in sequences)
    return BatchWorkspaces(session, pairs, explicit)


def _codex(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    current: str | None = None
    given, session, header = False, None, False
    spoken: list[_Spoken] = []
    emitted: list[tuple[ConversationMessageRole, str | None, bool]] = []
    seen_calls: set[str] = set()
    stripped_calls: set[str] = set()
    for record in records:
        item = record.get("payload")
        if not isinstance(item, Mapping):
            continue
        rec_type = record.get("type")
        if rec_type in {"session_meta", "turn_context"}:
            if "cwd" in item:
                current, given = _text(item.get("cwd")), True
                if rec_type == "session_meta":
                    session, header = current, True
                elif session is None and not header:
                    session = current
            continue
        role = _codex_emitted_role(rec_type, item, emitted, seen_calls, stripped_calls)
        if role is not None:
            if role is ConversationMessageRole.PROMPT:
                spoken.append((current, given))
            emitted.append((role, current, given))
    aligned = _align(batch, spoken, session, header)
    msg_cwds = _codex_message_cwds(batch, emitted, session, header)
    return BatchWorkspaces(
        aligned.session_cwd,
        aligned.prompt_cwds,
        aligned.session_explicit,
        latest_cwd=current,
        latest_explicit=given,
        message_cwds=msg_cwds,
    )


def _codex_emitted_role(
    rec_type: object,
    item: Mapping[str, object],
    emitted: Sequence[tuple[ConversationMessageRole, str | None, bool]],
    seen_calls: set[str],
    stripped_calls: set[str],
) -> ConversationMessageRole | None:
    item_type = item.get("type")
    if rec_type == "event_msg":
        return ConversationMessageRole.COMPLETION if item_type == "sub_agent_activity" else None
    if rec_type != "response_item":
        return None
    if item_type == "message":
        role = _role(item)
        if role not in {"user", "assistant"}:
            return None
        content = _responses_text(item.get("content"))
        if role == "user":
            return (
                ConversationMessageRole.PROMPT
                if content and not CodexRolloutConversationAdapter.is_host_context(content)
                else None
            )
        closed = (
            item.get("phase") == "final_answer"
            and bool(emitted)
            and emitted[-1][0] is not ConversationMessageRole.COMPLETION
        )
        return ConversationMessageRole.COMPLETION if content or closed else None
    if item_type == "agent_message":
        return ConversationMessageRole.COMPLETION if _responses_text(item.get("content")) else None
    if item_type == "sub_agent_activity":
        return ConversationMessageRole.COMPLETION
    if item_type in {"function_call", "custom_tool_call", "tool_search_call"}:
        cid = _text(item.get("call_id")) or _text(item.get("id"))
        name = "tool_search" if item_type == "tool_search_call" else _text(item.get("name"))
        if is_recall_workspace_tool(name):
            if cid:
                stripped_calls.add(cid)
            return None
        if cid:
            seen_calls.add(cid)
        return ConversationMessageRole.TOOL_CALL
    if item_type in {"function_call_output", "custom_tool_call_output", "tool_search_output"}:
        cid = _text(item.get("call_id")) or _text(item.get("id"))
        out = (
            {"tools": item.get("tools", [])}
            if item_type == "tool_search_output"
            else item.get("output", item.get("result"))
        )
        if (cid and cid in stripped_calls) or (
            (not cid or cid not in seen_calls) and is_recall_tool_output(_tool_result_content(out))
        ):
            return None
        return ConversationMessageRole.TOOL_RESULT
    return None


def _codex_message_cwds(
    batch: ConversationBatch,
    emitted: Sequence[tuple[ConversationMessageRole, str | None, bool]],
    session: str | None,
    header: bool,
) -> tuple[PromptCwd, ...]:
    if len(emitted) != len(batch.messages) or any(
        role is not msg.role for (role, _cwd, _given), msg in zip(emitted, batch.messages, strict=True)
    ):
        return ()
    anchors: list[PromptCwd] = []
    last_cwd, last_given = (session, True) if header else (None, False)
    for msg, (role, cwd, msg_given) in zip(batch.messages, emitted, strict=True):
        if not msg_given:
            continue
        if role is ConversationMessageRole.PROMPT or not last_given or cwd != last_cwd:
            anchors.append((msg.sequence, cwd, True))
            last_cwd, last_given = cwd, True
    return tuple(anchors)


def _claude(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    kept = [r for r in records if r.get("type") in {"user", "assistant"} and r.get("isSidechain") is not True]
    kept = [r for r in kept if r.get("isMeta") is not True]
    rows: list[tuple[str, str | None, bool, bool]] = []
    for record in kept:
        message = record.get("message")
        role = _role(message) if isinstance(message, Mapping) else ""
        spoken = role == "user" and isinstance(message, Mapping) and _claude_user_spoken(record, message.get("content"))
        cwd, given = _field_cwd(record, "cwd")
        rows.append((role, cwd, given, spoken))
    session = next((path for _role_name, path, given, _spoken in rows if given), None)
    spoken_list: list[_Spoken] = []
    for index, (_role_name, path, given, spoken) in enumerate(rows):
        if not spoken:
            continue
        spoken_list.append((path, True) if given else _nearby_assistant_path(rows, index))
    return _align(
        batch,
        spoken_list,
        session,
        False,
        batch_cwds={path for _role_name, path, given, _spoken in rows if given},
    )


def _claude_user_spoken(record: Mapping[str, object], content: object) -> bool:
    if not _claude_code_user_text(record, content):
        return False
    if isinstance(content, str):
        return bool(content.strip())
    blocks = content if isinstance(content, Sequence) else ()
    return any(
        isinstance(block, Mapping)
        and isinstance(block.get("type"), str)
        and block["type"].strip() == "text"
        and isinstance(block.get("text"), str)
        and bool(block["text"].strip())
        for block in blocks
    )


def _opencode_path(info: Mapping[str, object]) -> tuple[str | None, bool]:
    path = info.get("path")
    seen_null = False
    if isinstance(path, Mapping):
        for key in ("root", "cwd"):
            if key not in path:
                continue
            val = path.get(key)
            if val is None:
                seen_null = True
                continue
            return _text(val), True
    if "cwd" in info:
        val = info.get("cwd")
        if val is not None:
            return _text(val), True
        seen_null = True
    return (None, True) if seen_null else (None, False)


def _opencode(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    rows: list[tuple[str, str | None, bool, bool]] = []
    for record in records:
        info = record.get("info")
        if not isinstance(info, Mapping) or info.get("summary") is True or info.get("mode") == "compaction":
            continue
        role = _role(info)
        parts = record.get("parts")
        spoken = isinstance(parts, Sequence) and any(isinstance(p, Mapping) and _kept_text_part(p) for p in parts)
        cwd, given = _opencode_path(info)
        rows.append((role, cwd, given, role == "user" and spoken))
    session = next((path for _kind, path, given, _spoken in rows if given), None)
    found: list[_Spoken] = []
    for index, (_kind, path, given, spoken) in enumerate(rows):
        if not spoken:
            continue
        found.append((path, True) if given else _nearby_assistant_path(rows, index))
    return _align(batch, found, session, False)


def _zcode(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    unhooked = (_without_hook_context(record) for record in records)
    return _opencode(tuple(item for item in unhooked if isinstance(item, Mapping)), payload, batch)


def _nearby_assistant_path(rows: Sequence[tuple[str, str | None, bool, bool]], index: int) -> tuple[str | None, bool]:
    """人的消息没带目录时，只取同一轮后面紧随的助手消息目录（含明确给出的空/非法目录），绝不跨轮倒借上一轮助手旧目录。"""

    for role, path, given, _spoken in rows[index + 1 :]:
        if role == "user":
            break
        if given:
            return path, True
    return None, False


def _pi(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    header = next((r for r in records if r.get("type") == "session" and "cwd" in r), None)
    if header is None:
        return _EMPTY
    cwd = _text(header.get("cwd"))
    sequences = _prompts(batch)
    return BatchWorkspaces(cwd, ((sequences[0], cwd, True),) if sequences else (), True)


def _dsh(records: tuple[Mapping[str, object], ...], payload: object, batch: ConversationBatch) -> BatchWorkspaces:
    cwd, given = _field_cwd(payload, "cwd") if isinstance(payload, Mapping) else (None, False)
    for record in records:
        if given:
            break
        if record.get("type") == "session":
            cwd, given = _field_cwd(record, "cwd")
            data = record.get("data")
            if not given and isinstance(data, Mapping):
                cwd, given = _field_cwd(data, "cwd")
    if not given:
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
