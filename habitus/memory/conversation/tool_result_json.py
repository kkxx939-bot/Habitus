"""结构化 JSON 工具结果的形状说明、关键状态/错误字段优先摘录与诊断定位。

纯确定性辅助模块（不调用模型、不依赖工具名表、不外存原始载荷）：
- 为 JSON / YAML 提供顶层形状与标量样例；
- 对 JSON 优先摘录顶层及浅层对象中的关键状态 / 错误 / 退出码 / stderr / traceback 字段；
- 对普通字符串字段与字符串数组中的内嵌报错 / 异常 / 栈行提取有界诊断摘要；
- 对 JSON 原文（单行紧凑与多行缩进）扫描诊断片段位置，跳过 ``"error": null`` 等空值键。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, Protocol

_MAX_LISTED_KEYS = 32
_MAX_JSON_NODES = 1_500
_MAX_JSON_DEPTH = 6
_MAX_TOTAL_SCAN_CHARS = 1_536 * 1024
_MAX_SINGLE_STRING_SCAN = 512 * 1024
_MAX_EMBEDDED_ENTRIES = 6
_FIELD_VALUE_CHARS = 240
_JSON_PIECE_CHARS = 200
_JSON_LONG_LINE_CHARS = 4_096
_JSON_LONG_LINE_MARGIN = 256
_JSON_WINDOW_CHARS = 256 * 1024

_OUTCOME_KEYS = frozenset("status statuscode ok success exitcode returncode exitstatus code iserror".split())
_ERROR_KEYS = frozenset(
    "error errors err errorcode errormessage errortype stderr exception exceptions traceback stacktrace failed failure failures".split()
)
_CONTEXT_KEYS = frozenset("message msg warning warnings detail details reason".split())
_ALL_PRIORITY_KEYS = _OUTCOME_KEYS | _ERROR_KEYS | _CONTEXT_KEYS
_EMPTY_SKIP_KEYS = _ERROR_KEYS | frozenset({"iserror", "warning", "warnings"})
_SEVERE_KINDS = frozenset({"致命", "异常", "非零退出码", "错误", "失败"})

_KEY_NORMALIZE = re.compile(r"[\s_-]+")
_SPACES = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")
_ABNORMAL_STATUS = re.compile(
    r"(?i:\b(?:err(?:or)?|fail(?:ed|ure|ures)?|fatal|panic(?:ked)?|abort(?:ed)?|timeout|timed[_ -]?out"
    r"|denied|rejected|invalid|crash(?:ed)?|exception|warn(?:ing)?|unhealthy|degraded)\b)"
    r"|失败|错误|报错|异常|超时|拒绝|崩溃"
)
_JSON_KEY_FALSY = re.compile(r'[\w.-]*"\s*:\s*(?:null|false|0(?![.\d])|""|\[\s*\]|\{\s*\})(?=[\s,}\]]|$)')
_JSON_LINE_START = r'(?:^|"|\\r\\n|\\n)[ \t]*'


def _jrule(kind: str, pattern: str) -> tuple[str, re.Pattern[str]]:
    return kind, re.compile(pattern, re.MULTILINE)


_JSON_DIAGNOSTIC_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    _jrule("错误", r"(?i:\berrors?\b|\berr!)|错误|报错"),
    _jrule("警告", r"(?i:\bwarnings?\b)|\bWARN\b|警告"),
    _jrule(
        "异常",
        r"(?i:\bexceptions?\b)|异常"
        rf"|{_JSON_LINE_START}(?:E[ \t]+)?(?i:caused by:[ \t]*)?"
        r"(?:[A-Za-z_$][\w$]*\.)*[A-Z][\w$]*(?:Error|Exception)(?=:|[ \t\r\"]|\\n|$)",
    ),
    _jrule(
        "栈",
        rf"{_JSON_LINE_START}(?i:traceback)\b"
        rf'|{_JSON_LINE_START}(?i:file) (?:\\"|")[^"\n]+(?:\\"|"), (?i:line) \d+'
        rf"|{_JSON_LINE_START}(?i:at) \S[^\n\"\\]*:\d+(?::\d+)?\)?"
        rf"|{_JSON_LINE_START}goroutine \d+ \[",
    ),
    _jrule("失败", r"(?i:\bfail(?:s|ed|ure|ures|ing)?\b)|失败"),
    _jrule("致命", r"(?i:\b(?:fatal|panic(?:ked)?|abort(?:ed)?|segmentation fault)\b)|致命|崩溃"),
    _jrule(
        "非零退出码",
        r"(?:(?i:\bexit(?:ed)?(?: with)?[ _-]?(?:code|status)|\breturn[ _-]?code|\breturncode)|退出码|返回码)"
        r"[^\d\n]{0,4}(?:-\d+|[1-9]\d*)",
    ),
)
_LOWERED_CANDIDATE = re.compile(
    r"err|warn|exception|fail|fatal|panic|abort|segmentation|exit|return[ _-]?code|returncode|traceback"
    r"|错误|报错|警告|异常|失败|致命|崩溃|退出码|返回码"
    r'|(?:^|"|\\r\\n|\\n)[ \t]*(?:file (?:\\"|")|at |goroutine |#\d)',
    re.MULTILINE,
)
_FALLBACK_CANDIDATE = re.compile(
    r"(?i:err|warn|exception|fail|fatal|panic|abort|segmentation|exit|return[ _-]?code|returncode|traceback)"
    r"|错误|报错|警告|异常|失败|致命|崩溃|退出码|返回码"
    r'|(?:^|"|\\r\\n|\\n)[ \t]*(?:(?i:file) (?:\\"|")|(?i:at) |goroutine |#\d|(?:E[ \t]+)?(?i:caused by:[ \t]*)?[\w$.]*(?:Error|Exception))',
    re.MULTILINE,
)


class DiagnosticRuleLike(Protocol):
    """与 ``tool_result_extraction.DiagnosticRule`` 结构兼容的最小协议。"""

    @property
    def kind(self) -> str: ...

    @property
    def pattern(self) -> re.Pattern[str]: ...


@dataclass(frozen=True)
class JsonDiagnosticHit:
    """JSON 原文上命中诊断规则的一处位置（供上层直接装配 ``_DiagnosticScan``）。"""

    line: int
    line_start: int
    line_end: int
    match_start: int
    match_end: int
    kinds: tuple[str, ...]
    signature: str
    numbers: tuple[str, ...]


# ---------------------------------------------------------------- 形状与标量样例


def shape_facts(label: str, value: Any) -> tuple[str, ...]:
    """生成 JSON / YAML 顶层形状、字段列表与前几个标量样例。"""

    facts: list[str] = []
    if isinstance(value, Mapping):
        listed = "；".join(
            f"{_clip(str(key), 60)}（{f'对象，{len(child):,} 个字段' if isinstance(child, Mapping) else f'数组，{len(child):,} 项' if isinstance(child, list | tuple) else _type_name(child)}）"
            for key, child in islice(value.items(), _MAX_LISTED_KEYS)
        )
        facts.append(f"{label}：顶层是对象，{len(value):,} 个字段。")
        facts.append(f"字段：{listed}{' 等' if len(value) > _MAX_LISTED_KEYS else ''}。")
    elif isinstance(value, list | tuple):
        facts.append(f"{label}：顶层是数组，{len(value):,} 项。")
        if value:
            types = Counter(_type_name(item) for item in islice(value, 100))
            facts.append(
                f"前 {min(len(value), 100):,} 项的类型：{'、'.join(f'{name} {count:,}' for name, count in types.items())}。"
            )
            if isinstance(value[0], Mapping):
                keys = "、".join(_clip(str(key), 60) for key in islice(value[0], _MAX_LISTED_KEYS))
                facts.append(f"第 1 项的字段：{keys}。")
    else:
        facts.append(f"{label}：顶层是{_type_name(value)}。")
    samples = _scalar_samples(value)
    if samples:
        facts.append(f"标量样例：{'；'.join(samples)}。")
    return tuple(facts)


def _scalar_samples(value: Any) -> list[str]:
    """按先序取前几个标量（数组只看第 1 项）；访问的节点数有上限，共享引用的深层结构也不会展开。"""

    samples: list[str] = []
    stack: list[tuple[str, Any]] = [("", value)]
    visited = 0
    while stack and len(samples) < 5 and visited < 200:
        path, node = stack.pop()
        visited += 1
        if isinstance(node, Mapping):
            children = [
                (f"{path}.{key}" if path else str(key), child) for key, child in islice(node.items(), _MAX_LISTED_KEYS)
            ]
            stack.extend(reversed(children))
        elif isinstance(node, list | tuple):
            if node:
                stack.append((f"{path}[0]", node[0]))
        else:
            samples.append(
                f"{_clip(path or '值', 60)} = {_clip(json.dumps(node, ensure_ascii=False, default=str), 80)}"
            )
    return samples


def _type_name(value: Any) -> str:
    if isinstance(value, Mapping):
        return "对象"
    if isinstance(value, list | tuple):
        return "数组"
    if isinstance(value, bool):
        return "布尔"
    if value is None:
        return "null"
    return "数" if isinstance(value, int | float) else "字符串"


def _clip(value: str, limit: int = 160) -> str:
    value = _SPACES.sub(" ", value).strip()
    return value if len(value) <= limit else value[: limit - 1] + "…"


# ---------------------------------------------------------------- JSON 关键字段与内嵌诊断


@dataclass
class _WalkState:
    rules: Sequence[DiagnosticRuleLike]
    queue: deque[tuple[str, int, Any, bool]]
    key_entries: list[tuple[int, int, int, str]]
    embedded_entries: list[str]
    seen_paths: set[str]
    seen_containers: set[int]
    visited: int = 0
    scanned_chars: int = 0
    order: int = 0


def json_facts(value: Any, diagnostic_rules: Sequence[DiagnosticRuleLike]) -> tuple[str, ...]:
    """生成 JSON 形状说明，并紧接顶层形状之后插入优先摘录的关键状态/错误字段与内嵌诊断摘要。"""

    base = shape_facts("JSON", value)
    state = _WalkState(diagnostic_rules, deque([("", 0, value, False)]), [], [], set(), set())
    while state.queue and state.visited < _MAX_JSON_NODES:
        path, depth, node, under_error = state.queue.popleft()
        state.visited += 1
        if isinstance(node, Mapping | list | tuple):
            marker = id(node)
            if marker in state.seen_containers:
                continue
            state.seen_containers.add(marker)
            if isinstance(node, Mapping):
                _visit_mapping(path, depth, node, under_error, state)
            else:
                _visit_sequence(path, depth, node, under_error, state)
        elif isinstance(node, str) and len(state.embedded_entries) < _MAX_EMBEDDED_ENTRIES:
            _scan_embedded_field(path or "值", node, state)
    priority: list[str] = []
    if state.key_entries:
        ranked = [text for _, _, _, text in sorted(state.key_entries)[:12]]
        priority.append(f"关键字段：{_join_bounded(ranked, 560)}。")
    if state.embedded_entries:
        priority.append(f"字段诊断：{_join_bounded(state.embedded_entries, 520)}。")
    return (base[0], *priority, *base[1:]) if priority else base


def _visit_mapping(path: str, depth: int, node: Mapping[Any, Any], under_error: bool, state: _WalkState) -> None:
    for raw_key, child in islice(node.items(), 2_048 if depth == 0 else 256):
        key = str(raw_key)
        child_path = f"{path}.{key}" if path else key
        norm = _KEY_NORMALIZE.sub("", key.casefold())
        if norm in _ALL_PRIORITY_KEYS:
            if _record_priority_field(child_path, norm, depth, child, under_error, state) and depth < _MAX_JSON_DEPTH:
                state.queue.append((child_path, depth + 1, child, under_error or norm in _ERROR_KEYS))
        elif isinstance(child, str):
            if len(state.embedded_entries) < _MAX_EMBEDDED_ENTRIES and child_path not in state.seen_paths:
                _scan_embedded_field(child_path, child, state)
        elif isinstance(child, Mapping | list | tuple) and depth < _MAX_JSON_DEPTH:
            state.queue.append((child_path, depth + 1, child, under_error))


def _visit_sequence(path: str, depth: int, node: Sequence[Any], under_error: bool, state: _WalkState) -> None:
    if not node:
        return
    if all(isinstance(item, str) for item in islice(node, 16)):
        if len(state.embedded_entries) >= _MAX_EMBEDDED_ENTRIES or state.scanned_chars >= _MAX_TOTAL_SCAN_CHARS:
            return
        selected: Sequence[Any] = node if len(node) <= 2_000 else (*node[:1_000], *node[-1_000:])
        budget = min(_MAX_SINGLE_STRING_SCAN, _MAX_TOTAL_SCAN_CHARS - state.scanned_chars)
        chunks, used = [], 0
        for item in selected:
            if isinstance(item, str):
                if used + len(item) + 1 > budget:
                    break
                chunks.append(item)
                used += len(item) + 1
        if chunks:
            _scan_embedded_field(path or "值", "\n".join(chunks), state)
        return
    if depth >= _MAX_JSON_DEPTH:
        return
    head_end = min(len(node), 16)
    for index in (*range(head_end), *range(max(head_end, len(node) - 8), len(node))):
        item = node[index]
        if isinstance(item, Mapping | list | tuple | str):
            state.queue.append((f"{path}[{index}]", depth + 1, item, under_error))


def _record_priority_field(path: str, norm: str, depth: int, value: Any, under_error: bool, state: _WalkState) -> bool:
    """按优先级记录命中状态/错误键名的值；返回是否需要继续向下展开容器。"""

    if _is_empty_skip(norm, value):
        return False
    if isinstance(value, Mapping):
        if any(_KEY_NORMALIZE.sub("", str(k).casefold()) in _ALL_PRIORITY_KEYS for k in islice(value, 256)):
            return True
        formatted = _summarize_container(value, state.rules, _FIELD_VALUE_CHARS)
    elif isinstance(value, list | tuple):
        if any(isinstance(item, Mapping) for item in islice(value, 4)):
            return True
        formatted = _summarize_container(value, state.rules, _FIELD_VALUE_CHARS)
    else:
        if (
            not under_error
            and depth >= 2
            and norm not in _ERROR_KEYS
            and not _is_abnormal_value(norm, value, state.rules)
        ):
            return False
        if isinstance(value, str):
            single = "\n" not in value and "\r" not in value and len(value) <= _FIELD_VALUE_CHARS
            formatted = (
                json.dumps(value, ensure_ascii=False)
                if single
                else _summarize_error_string(value, state.rules, _FIELD_VALUE_CHARS)
            )
        else:
            formatted = json.dumps(value, ensure_ascii=False, default=str)
    if formatted is None or path in state.seen_paths:
        return False
    state.seen_paths.add(path)
    tier = 0 if norm in _OUTCOME_KEYS else 1 if norm in _ERROR_KEYS else 2
    state.key_entries.append((tier, depth, state.order, f"{_clip(path, 60)} = {formatted}"))
    state.order += 1
    return False


def _is_empty_skip(norm: str, value: Any) -> bool:
    if norm not in _EMPTY_SKIP_KEYS:
        return False
    return (
        value is None
        or value is False
        or (isinstance(value, int | float) and value == 0)
        or (isinstance(value, str) and not value.strip())
        or (isinstance(value, Mapping | list | tuple) and len(value) == 0)
    )


def _is_abnormal_value(norm: str, value: Any, rules: Sequence[DiagnosticRuleLike]) -> bool:
    if isinstance(value, bool):
        return (norm in {"ok", "success"} and not value) or (norm == "iserror" and value)
    if isinstance(value, int | float):
        return (norm in {"exitcode", "returncode", "exitstatus"} and value != 0) or (
            norm in {"statuscode", "code"} and (value >= 400 or value < 0)
        )
    if isinstance(value, str):
        sample = value[:1_024]
        return bool(_ABNORMAL_STATUS.search(sample) or _first_rule_match(sample, rules) is not None)
    return False


def _summarize_container(
    value: Mapping[Any, Any] | Sequence[Any], rules: Sequence[DiagnosticRuleLike], limit: int
) -> str | None:
    if not value:
        return None
    if isinstance(value, Mapping):
        return _clip(json.dumps(value, ensure_ascii=False, default=str), limit)
    item_limit = max(80, limit // 2)
    sample = (*islice(value, 2), *(value[-1:] if len(value) > 2 else ()))
    parts = [
        _summarize_error_string(item, rules, item_limit)
        if isinstance(item, str)
        else _clip(json.dumps(item, ensure_ascii=False, default=str), item_limit)
        for item in sample
    ]
    joined = " | ".join(dict.fromkeys(parts))
    return _clip(f"[{len(value)}项] {joined}" if len(value) > len(parts) else joined, limit)


def _summarize_error_string(text: str, rules: Sequence[DiagnosticRuleLike], limit: int) -> str:
    """长错误/stderr/traceback 字符串优先保留诊断行与尾行（如 Traceback 末几行与异常类）。"""

    half = _MAX_SINGLE_STRING_SCAN // 2
    bounded = text if len(text) <= _MAX_SINGLE_STRING_SCAN else f"{text[:half]}\n{text[-half:]}"
    if "\n" not in bounded and "\r" not in bounded:
        return _summarize_single_line_error(bounded, rules, limit)
    raw_lines = [line.strip() for line in bounded.splitlines() if line.strip()]
    if not raw_lines:
        return '""'
    diag = [idx for idx, line in enumerate(raw_lines) if _first_rule_match(line, rules) is not None]
    last = len(raw_lines) - 1
    priority = [*diag[-1:], last, *diag[-2:-1], *([last - 1] if last else ()), *diag[:1]]
    return " | ".join(_pack_lines_by_priority(raw_lines, priority, limit, rules=rules))


def _summarize_single_line_error(text: str, rules: Sequence[DiagnosticRuleLike], limit: int) -> str:
    compact = _SPACES.sub(" ", text).strip()
    if len(compact) <= limit:
        return compact
    tail_budget = max(80, int(limit * 0.65))
    tail = "…" + compact[-(tail_budget - 1) :]
    match = _first_rule_match(compact[: max(0, len(compact) - tail_budget)], rules)
    head_budget = limit - len(tail) - 3
    if match is None or head_budget < 24:
        return "…" + compact[-(limit - 1) :]
    start = max(0, match.start() - 24)
    return f"{'…' if start > 0 else ''}{compact[start : start + head_budget].strip()} | {tail}"


def _pack_lines_by_priority(
    lines: Sequence[str], priority_indices: Sequence[int], limit: int, *, rules: Sequence[DiagnosticRuleLike] = ()
) -> list[str]:
    selected: dict[int, str] = {}
    seen_text: set[str] = set()
    used = 0
    for idx in priority_indices:
        if idx in selected:
            continue
        raw = lines[idx]
        clipped = (
            _summarize_single_line_error(raw, rules, limit)
            if not selected and len(raw) > limit and rules
            else _clip(raw, limit if not selected else min(140, limit))
        )
        if clipped in seen_text:
            continue
        extra = len(clipped) + (3 if selected else 0)
        if selected and used + extra > limit:
            continue
        selected[idx] = clipped
        seen_text.add(clipped)
        used += extra
    return [selected[idx] for idx in sorted(selected)]


def _scan_embedded_field(path: str, text: str, state: _WalkState) -> None:
    if not text or state.scanned_chars >= _MAX_TOTAL_SCAN_CHARS:
        return
    budget = min(_MAX_SINGLE_STRING_SCAN, _MAX_TOTAL_SCAN_CHARS - state.scanned_chars)
    sample = text if len(text) <= budget else f"{text[: budget // 2]}\n{text[-(budget // 2) :]}"
    state.scanned_chars += len(sample)
    hits = _find_embedded_hits(sample, state.rules)
    if not hits:
        return
    severe = [idx for idx, (_, kinds, _) in enumerate(hits) if _SEVERE_KINDS.intersection(kinds)]
    stack = [idx for idx, (_, kinds, _) in enumerate(hits) if "栈" in kinds and idx not in severe]
    warnings = [idx for idx in range(len(hits)) if idx not in severe and idx not in stack]
    order = [*(severe[-1:] + severe[:-1]), *(stack[:1] + stack[-1:] + stack[1:-1]), *warnings]
    chosen = _pack_lines_by_priority([snippet for _, _, snippet in hits], order, _FIELD_VALUE_CHARS)
    if chosen:
        state.seen_paths.add(path)
        state.embedded_entries.append(f"{_clip(path, 60)}：{' | '.join(chosen)}")


def _line_window(text: str, candidate: tuple[int, int], min_low: int = 0) -> tuple[int, int, int, int, bool]:
    line_start = text.rfind("\n", 0, candidate[0]) + 1
    line_end = text.find("\n", candidate[0])
    line_end = len(text) if line_end < 0 else line_end
    overlong = line_end - line_start > _JSON_LONG_LINE_CHARS
    low = max(line_start, min_low, candidate[0] - _JSON_LONG_LINE_MARGIN) if overlong else line_start
    high = min(line_end, candidate[1] + _JSON_LONG_LINE_MARGIN) if overlong else line_end
    return line_start, line_end, low, high, overlong


def _find_embedded_hits(text: str, rules: Sequence[DiagnosticRuleLike]) -> list[tuple[int, tuple[str, ...], str]]:
    hits: list[tuple[int, tuple[str, ...], str]] = []
    seen_sigs: set[str] = set()
    finder = _WindowCandidateFinder(text)
    position, min_low = 0, 0
    while len(hits) < 32 and (candidate := finder.find(position)) is not None:
        line_start, line_end, low, high, overlong = _line_window(text, candidate, min_low)
        matched = [(rule.kind, m) for rule in rules if (m := rule.pattern.search(text, low, high)) is not None]
        if not matched:
            position = candidate[1] if overlong else line_end + 1
            continue
        first = min((m for _, m in matched), key=lambda m: m.start())
        snippet = _clip(
            text[max(line_start, first.start() - 32) : min(line_end, first.end() + 100)]
            if overlong
            else text[line_start:line_end],
            140,
        )
        position = max(candidate[1], first.end(), candidate[0] + _JSON_PIECE_CHARS) if overlong else line_end + 1
        min_low = position if overlong else 0
        sig = _DIGITS.sub("#", snippet.casefold())
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            hits.append((first.start(), tuple(kind for kind, _ in matched), snippet))
    return hits


def _first_rule_match(text: str, rules: Sequence[DiagnosticRuleLike]) -> re.Match[str] | None:
    lowered = text.lower()
    if (len(lowered) == len(text) and _LOWERED_CANDIDATE.search(lowered) is None) or (
        len(lowered) != len(text) and _FALLBACK_CANDIDATE.search(text) is None
    ):
        return None
    return next((match for rule in rules if (match := rule.pattern.search(text)) is not None), None)


def _join_bounded(items: Sequence[str], limit: int) -> str:
    kept: list[str] = []
    used = 0
    for item in items:
        if kept and used + len(item) + 1 > limit:
            break
        kept.append(item if len(item) <= limit else _clip(item, limit))
        used += len(kept[-1]) + 1
    return "；".join(kept) + (" 等" if len(items) > len(kept) else "")


# ---------------------------------------------------------------- JSON 原文诊断扫描


class _WindowCandidateFinder:
    """按窗口找诊断候选：超长单行 JSON 也不会一次正则扫完全文。"""

    def __init__(self, text: str) -> None:
        self.text = text
        self.window_start = self.window_end = self.stop = 0
        self.lowered: str | None = None

    def find(self, position: int) -> tuple[int, int] | None:
        text = self.text
        while position < len(text):
            if not self.window_start <= position < self.window_end:
                self.window_start = position
                self.window_end = min(len(text), position + _JSON_WINDOW_CHARS)
                self.stop = min(len(text), self.window_end + 512)
                chunk = text[position : self.stop]
                lowered = chunk.lower()
                self.lowered = lowered if len(lowered) == len(chunk) else None
            if self.lowered is not None:
                match = _LOWERED_CANDIDATE.search(self.lowered, position - self.window_start)
                found = None if match is None else (self.window_start + match.start(), self.window_start + match.end())
            else:
                fallback = _FALLBACK_CANDIDATE.search(text, position, self.stop)
                found = None if fallback is None else fallback.span()
            if found is not None and found[0] < self.window_end:
                return found
            position = self.window_end
        return None


def json_diagnostic_hits(text: str) -> tuple[JsonDiagnosticHit, ...]:
    """在 JSON 原文（单行或多行）上定位真实诊断命中，忽略 ``"error": null`` 等空值键。"""

    hits: list[JsonDiagnosticHit] = []
    finder = _WindowCandidateFinder(text)
    line, counted_to, position, min_low = 1, 0, 0, 0
    while len(hits) < 4_000 and (candidate := finder.find(position)) is not None:
        line_start, line_end, low, high, overlong = _line_window(text, candidate, min_low)
        matched = _match_json_rules(text, low, high)
        if not matched:
            position = candidate[1] if overlong else line_end + 1
            continue
        line += text.count("\n", counted_to, line_start)
        counted_to = line_start
        first = min((m for _, m in matched), key=lambda m: m.start())
        snippet = (
            text[max(line_start, first.start() - 32) : min(line_end, first.end() + 96)]
            if overlong
            else text[line_start:line_end]
        )
        normalized = _SPACES.sub(" ", _DIGITS.sub("#", snippet.casefold())).strip()
        sig = hashlib.sha256(normalized.encode("utf-8", "surrogatepass")).hexdigest()
        kinds = tuple(kind for kind, _ in matched)
        hits.append(
            JsonDiagnosticHit(
                line, line_start, line_end, first.start(), first.end(), kinds, sig, tuple(_DIGITS.findall(snippet))
            )
        )
        anchor = max(candidate[0], first.start())
        piece_end = line_start + ((anchor - line_start) // _JSON_PIECE_CHARS + 1) * _JSON_PIECE_CHARS
        position = min(line_end + 1, max(candidate[1], first.end(), piece_end)) if overlong else line_end + 1
        min_low = position if overlong else 0
    return tuple(hits)


def _match_json_rules(text: str, low: int, high: int) -> list[tuple[str, re.Match[str]]]:
    matched: list[tuple[str, re.Match[str]]] = []
    for kind, pattern in _JSON_DIAGNOSTIC_RULES:
        search_from = low
        while search_from < high:
            hit = pattern.search(text, search_from, high)
            if hit is None:
                break
            if _JSON_KEY_FALSY.match(text, hit.end(), min(len(text), hit.end() + 48)) is not None:
                search_from = hit.end()
                continue
            matched.append((kind, hit))
            break
    return matched


__all__ = ["DiagnosticRuleLike", "JsonDiagnosticHit", "json_diagnostic_hits", "json_facts", "shape_facts"]
