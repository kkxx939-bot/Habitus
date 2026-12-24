"""密钥抹除与工具入参/报错 JSON AST 规范脱敏（确定性规则，不调模型）。

行为树只增不改，密钥一旦被写进概要就是永久的，所以抹两道（裁定 37）：材料给模型之前一道，
模型写出的原话、概要、步骤落盘之前再一道。规则只认形状明确的密钥与 JSON AST 敏感键；认不出的不在这里兜底。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from typing import Any

from habitus.behavior.fusion.lanes.session.model import SessionMessageRole, SessionTurn

REDACTED = "［已抹去的密钥］"

# 密钥前面不能紧挨着拉丁字母或数字，同时识别 JSON 字面转义空白（\b/\f/\n/\r/\t）与 \uXXXX 后的密钥；
# 不用 ``\b``：中文字符也算"词字符"，「密钥是sk-…」里 ``\b`` 不成立，会整条漏掉。
_SAFE_START = r"(?:(?<![A-Za-z0-9])|(?<=\\[bfnrt])|(?<=\\u[0-9a-fA-F]{4}))"

_PATTERNS = (
    # 带固定前缀的厂商密钥：sk-…、sk-ant-…、ark-…、ghp_…、github_pat_…、xox?-…、AKIA…、AIza…、hf_…、glpat-…
    re.compile(_SAFE_START + r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(_SAFE_START + r"ark-[A-Za-z0-9\-]{16,}"),
    re.compile(_SAFE_START + r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(_SAFE_START + r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(_SAFE_START + r"xox[abprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(_SAFE_START + r"AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"),
    re.compile(_SAFE_START + r"AIza[0-9A-Za-z_\-]{30,}"),
    re.compile(_SAFE_START + r"hf_[A-Za-z0-9]{20,}"),
    re.compile(_SAFE_START + r"glpat-[A-Za-z0-9_\-]{16,}"),
    # JWT：三段 base64url
    re.compile(_SAFE_START + r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
    # 请求头里的令牌
    re.compile(r"(?i)" + _SAFE_START + r"Bearer\s+[A-Za-z0-9._~+/\-]{16,}=*"),
)

# PEM 私钥块：完整块限制不跨 JSON 键吞字段；另拦未闭合头段与截断孤儿 base64+END 尾段。
_PEM_FULL = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"(?:(?!(?<!\\)\"\s*[,}:]).)*?"
    r"-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_PEM_UNCLOSED_HEAD = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?:\\r|\\n|[A-Za-z0-9+/=\s]){0,16384}")
_PEM_ORPHAN_TAIL = re.compile(r"(?:(?:[A-Za-z0-9+/=]{8,}(?:\\r?\\n|\r?\n))+)?-----END [A-Z0-9 ]*PRIVATE KEY-----")

# "名字 = 值"形状的：api_key / secret / access_token / token / password 等后面跟着一串。只抹值，名字留着。
# 值是一条路径的不抹（``token: /Users/…``、``~/.config/…``、``./…``）——那是放密钥的地方，不是密钥。
_ASSIGNMENT = re.compile(
    r"(?i)" + _SAFE_START + r"((?:api[_\- ]?key|secret|client[_\- ]?secret|access[_\- ]?key|access[_\- ]?token|"
    r"private[_\- ]?key|token|password|passwd|credential)"
    r"\\{0,2}[\"']?\s*[:=：]\s*\\{0,2}[\"']?)"
    r"(?![/~.])([A-Za-z0-9._~+/\-]{12,}=*)"
)

_AST_MAX_DEPTH = 8
_METADATA_SUFFIX_RE = re.compile(r"(?i)(?:[_-](?:path|file|dir|url|uri|name|id|count|limit))$")
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(?:^|[_-])("
    r"api[_-]?key|secret(?:[_-]?key)?|token|password|passwd|pwd|"
    r"access[_-]?key|client[_-]?secret|private[_-]?key|"
    r"auth(?:orization)?|cookie|credential"
    r")(?:[_-](?:val|value|header|list|items))?s?$"
)
# Tier-1 定位键（21 个）：工具入参 JSON 重排时置顶，确保截断前保住路径/命令/目标。
_TIER1_KEYS = frozenset(
    {
        "file_path",
        "path",
        "filepath",
        "notebook_path",
        "target_file",
        "source_path",
        "destination",
        "command",
        "cmd",
        "pattern",
        "query",
        "url",
        "uri",
        "target",
        "name",
        "file",
        "dir",
        "directory",
        "cwd",
        "workdir",
        "glob",
    }
)
_TIER3_KEYS = frozenset(
    {
        "content",
        "old_string",
        "new_string",
        "old_str",
        "new_str",
        "diff",
        "patch",
        "body",
        "text",
        "code",
        "data",
        "html",
        "markdown",
    }
)
_ACRONYM_BOUNDARY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_WINDOWS_PATH_START_RE = re.compile(r"^[A-Za-z]:[\\/]")
_ESCAPED_WS_RE = re.compile(r"\\[nrt]")
_TRAILING_CLOSERS_RE = re.compile(r'(?:[\s"\']*[\}\]])+[\s"\'\}\]]*$')


def redact(text: str) -> str:
    """把文字里形状明确的密钥换成占位。"""

    cleaned = text
    if "PRIVATE KEY-----" in cleaned:
        cleaned = _PEM_FULL.sub(REDACTED, cleaned)
        cleaned = _PEM_UNCLOSED_HEAD.sub(REDACTED, cleaned)
        cleaned = _PEM_ORPHAN_TAIL.sub(REDACTED, cleaned)
    for pattern in _PATTERNS:
        cleaned = pattern.sub(REDACTED, cleaned)
    return _ASSIGNMENT.sub(lambda match: match.group(1) + REDACTED, cleaned)


def redact_tool_arguments(content: str) -> str:
    """工具调用入参的全量规范脱敏（合法 JSON 走 AST 敏感键脱敏 + Tier-1 定位键前置重排，非 JSON 先脱敏后压行再脱敏）。"""

    return _redact_structured(content, reorder_keys=True)


def redact_tool_error(content: str) -> str:
    """工具报错结果的全量规范脱敏（合法 JSON 走 AST 敏感键脱敏但保持键序，非 JSON 先脱敏后压行再脱敏）。"""

    return _redact_structured(content, reorder_keys=False)


def _redact_structured(content: str, *, reorder_keys: bool) -> str:
    raw = content or ""
    stripped = raw.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict | list):
            cleaned = _redact_and_order_ast(parsed, depth=0, in_sensitive=False, reorder_keys=reorder_keys)
            return redact(json.dumps(cleaned, ensure_ascii=False, separators=(",", ":")))
    # 非 JSON / 损坏 JSON 回退：先对原始 raw 脱敏（保住换行锚点给孤儿 PEM 尾段），压单行后再脱敏一次。
    first = redact(raw)
    normalized = " ".join(_ESCAPED_WS_RE.sub(" ", first).split())
    return redact(normalized)


def _is_path_like(value: str) -> bool:
    stripped = value.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        return False
    return stripped.startswith(("/", "~/", "./", "../")) or bool(_WINDOWS_PATH_START_RE.match(stripped))


def _normalize_key(key: str) -> str:
    step1 = _ACRONYM_BOUNDARY_RE.sub(r"\1_\2", key)
    return _CAMEL_BOUNDARY_RE.sub(r"\1_\2", step1).lower()


def _is_metadata_key(key: str) -> bool:
    return bool(_METADATA_SUFFIX_RE.search(_normalize_key(key)))


def _is_sensitive_key(key: str) -> bool:
    normalized = _normalize_key(key)
    return not _METADATA_SUFFIX_RE.search(normalized) and bool(_SENSITIVE_KEY_RE.search(normalized))


def _tier_sort_key(item: tuple[str, Any]) -> tuple[int, int, str]:
    key, value = item
    lowered = key.lower()
    snaked = _normalize_key(key)
    if lowered in _TIER1_KEYS or snaked in _TIER1_KEYS:
        return (0, 0 if isinstance(value, str) and len(value) <= 80 else 1, key)
    if lowered in _TIER3_KEYS or snaked in _TIER3_KEYS:
        return (2, 1, key)
    if value is None or isinstance(value, bool | int | float):
        return (1, 0, key)
    if isinstance(value, str) and len(value) <= 80:
        return (1, 1, key)
    return (2, 0, key)


def _redact_and_order_ast(node: Any, *, depth: int, in_sensitive: bool, reorder_keys: bool) -> Any:
    if isinstance(node, str):
        if in_sensitive and len(node) >= 6 and not _is_path_like(node):
            return REDACTED
        return redact(node)
    if node is None or isinstance(node, bool | int | float):
        return node
    if depth >= _AST_MAX_DEPTH:
        if in_sensitive:
            return REDACTED
        try:
            dumped = json.dumps(node, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            dumped = str(node)
        return redact(dumped)
    if isinstance(node, list):
        return [
            _redact_and_order_ast(elem, depth=depth + 1, in_sensitive=in_sensitive, reorder_keys=reorder_keys)
            for elem in node
        ]
    if isinstance(node, dict):
        items: list[tuple[str, Any]] = []
        for raw_key, raw_val in node.items():
            key = str(raw_key)
            child_sensitive = False if _is_metadata_key(key) else (_is_sensitive_key(key) or in_sensitive)
            items.append(
                (
                    key,
                    _redact_and_order_ast(
                        raw_val, depth=depth + 1, in_sensitive=child_sensitive, reorder_keys=reorder_keys
                    ),
                )
            )
        if reorder_keys:
            items.sort(key=_tier_sort_key)
        return dict(items)
    return redact(str(node))


@dataclass(frozen=True)
class ToolEntry:
    """截断前按完整脱敏签名去重后的一条工具调用记录。"""

    tool_name: str
    full_args: str
    failed: bool
    full_err: str
    count: int


def collect_tool_entries(turn: SessionTurn) -> list[ToolEntry]:
    """按完整规范脱敏签名折叠连续完全相同的工具调用，避免截断后假合并。"""

    results = {
        item.tool_call_id: item
        for item in turn.messages
        if item.role is SessionMessageRole.TOOL_RESULT and item.tool_call_id
    }
    entries: list[ToolEntry] = []
    signatures: list[tuple[str, str, bool, str]] = []
    for item in turn.messages:
        if item.role is not SessionMessageRole.TOOL_CALL:
            continue
        name = item.tool_name or ""
        full_args = redact_tool_arguments(item.content)
        result = results.get(item.tool_call_id or "")
        failed = result is not None and result.failed
        full_err = redact_tool_error(result.content) if failed and result is not None else ""
        sig = (name, full_args, failed, full_err)
        if signatures and signatures[-1] == sig:
            entries[-1] = replace(entries[-1], count=entries[-1].count + 1)
            continue
        signatures.append(sig)
        entries.append(ToolEntry(name, full_args, failed, full_err, 1))
    return entries


def format_tool_entry(entry: ToolEntry, arg_limit: int, err_limit: int) -> str:
    line = f"{entry.tool_name} {entry.full_args[:arg_limit]}".strip()
    if entry.failed:
        line += f" → 失败：{format_tool_error(entry.full_err, err_limit)}"
    return f"{line}（连续 {entry.count} 次）" if entry.count > 1 else line


def format_tool_error(full_redacted_error: str, limit: int) -> str:
    """剥尾括号串后保留 25% 头 + …… + 75% 尾报错根因，总长严格不超过 ``limit``。"""

    base = full_redacted_error.strip()
    cleaned = _TRAILING_CLOSERS_RE.sub("", base).rstrip() or base
    if limit <= 0 or not cleaned:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 8:
        return cleaned[-limit:]
    head = max(1, limit // 4)
    max_tail = limit - head - 2
    tail = max(1, min(max_tail, max_tail - 2 if limit >= 24 else max_tail))
    return f"{cleaned[:head]}……{cleaned[-tail:]}"[:limit]


def head_tail_strict(text: str, limit: int) -> str:
    """严格有界的头尾省略，保证输出总长绝不超过 ``max(0, limit)``。"""

    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    overhead = 13 + len(str(len(text)))
    if limit >= overhead + 2:
        half = (limit - overhead) // 2
        out = f"{text[:half]}……（中间省略 {len(text) - 2 * half} 字）……{text[-half:]}"
        if len(out) <= limit:
            return out
    if limit <= 3:
        return text[:limit]
    half = (limit - 1) // 2
    return f"{text[:half]}…{text[-(limit - 1 - half) :]}"


def shrink_call_line(line: str, budget: int, *, arg_limit: int, err_limit: int) -> str:
    """在 ``budget`` 内收缩单条工具调用行，保留 `` → 失败：`` 结构与参数/报错子上限。"""

    if len(line) <= budget or " → 失败：" not in line:
        return head_tail_strict(line, budget)
    head_part, err_part = line.split(" → 失败：", 1)
    sep = " → 失败："
    if budget <= len(sep) + 4:
        return head_tail_strict(head_part, budget)
    rem = budget - len(sep)
    head_b = min(len(head_part), max(2, rem // 2))
    err_b = min(len(err_part), err_limit, max(2, rem - head_b))
    head_b = min(len(head_part), rem - err_b)
    if " " in head_part:
        name, arg_part = head_part.split(" ", 1)
        if head_b > len(name) + 1:
            new_head = f"{name} {head_tail_strict(arg_part, min(arg_limit, head_b - len(name) - 1))}"
        else:
            new_head = head_tail_strict(head_part, head_b)
    else:
        new_head = head_tail_strict(head_part, head_b)
    out = f"{new_head}{sep}{format_tool_error(err_part, err_b)}"
    return out if len(out) <= budget else head_tail_strict(out, budget)


__all__ = [
    "REDACTED",
    "ToolEntry",
    "collect_tool_entries",
    "format_tool_entry",
    "format_tool_error",
    "head_tail_strict",
    "redact",
    "redact_tool_arguments",
    "redact_tool_error",
    "shrink_call_line",
]
