"""选词原话的确定性去噪与头尾摘录（零外部依赖，不调模型、不依赖融合/会话模块）。

两步分工：
- 写盘与门控去噪（``smart_clean_excerpt`` / ``extract_clean_excerpt``）：
  - 干净短轮原样保真、干净长轮直接头尾裁剪不剃代码块（消除预算边界悬崖）；
  - 含宿主脏壳（XML/IDE 壳、引用文件 dump、进度条、图片标记、shell 提示符）时先剥脏壳再去噪，并在纯人话过短
    或代码/报错证据被剃除时按剩余预算回填头尾路径与异常根因；
- 展示（``head_tail_excerpt``）：读回已去噪的 ``v2`` 摘录拼进【最近的记录】/冷上文时只做纯头尾裁剪，不二次跑正则；
- 热上文（``format_hot_earlier_turn``）与 D2-v2 判同首轮（``format_d2_current``）：统一门控口径，确保冷热一致。
"""

from __future__ import annotations

import re

_REF_DUMP_RE = re.compile(r"^---\s*Content from referenced files\s*---", re.IGNORECASE)

_NOISE_LINE_RES = (
    re.compile(r"^\s*\[Image:\s*source:.*\]\s*$", re.IGNORECASE),
    re.compile(
        r"^\s*(?:(?:(?:Epoch|Step|Batch|Iter|Iteration|Round|Stage)\s+\d+|Downloading|Uploading|Loading|Fetching|Training|Evaluating|Validating|Testing|Progress|Installing|Building|Compiling|Extracting):\s*)?\d+%\|[^|]{2,}\|\s*\d+/\d+(?:\s*\[[^\]]+\])?\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*Traceback\s*\(most recent call last\):\s*$"),
    re.compile(r'^\s*File\s+"[^"]+",\s+line\s+\d+'),
    re.compile(r"^\s*at\s+\S+\s+\([^)]+:\d+:\d+\)\s*$"),
    re.compile(r"^\s*(?:/[A-Za-z0-9_.\-@]+(?:/[A-Za-z0-9_.\-@]+)+|[A-Za-z]:\\[^\s]+|https?://\S+)\s*$"),
    re.compile(r"^\s*[-=]{3,}\s*$"),
)

_IMAGE_TAG_INLINE_RE = re.compile(r"\[Image:\s*source:[^\]]+\]", re.IGNORECASE)
_PROGRESS_INLINE_RE = re.compile(r"\d+%\|[^|]+\|\s*\d+/\d+(?:\s*\[[^\]]+\])?", re.IGNORECASE)
_PROGRESS_DETECT_RE = re.compile(r"\d+%\|[^|]{2,}\|\s*\d+/\d+(?:\s*\[[^\]]+\])?", re.IGNORECASE)
_PATH_PREFIX_INLINE_RE = re.compile(r"^(?:(?:\([^)]+\)\s*)?[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+:[^\s$#]*[$#]\s*)+")
_PURE_DIVIDER_RE = re.compile(r"^\s*[-=]{3,}\s*$")

_XML_SHELL_TAGS = (
    "system-reminder",
    "ide_opened_file",
    "ide_selection",
    "context",
    "environment_context",
    "user_instructions",
    "attached_files",
    "system_instruction",
)
_XML_PAIRED_RE = re.compile(r"(?is)<(" + "|".join(_XML_SHELL_TAGS) + r")\b[^>]*>.*?</\1>")
_XML_OPEN_TAG_LINE_RE = re.compile(r"(?im)^[ \t]*<(?:" + "|".join(_XML_SHELL_TAGS) + r")\b[^>]*>[^\n]*$")
_XML_ANY_TAG_DETECT_RE = re.compile(r"(?i)<(?:" + "|".join(_XML_SHELL_TAGS) + r")\b")
_EVIDENCE_PATH_OR_ERR_RE = re.compile(
    r"(?:Traceback\s*\(most recent call last\):|"
    r'File\s+"[^"]+",\s+line\s+\d+|'
    r"^\s*at\s+\S+\s+\([^)]+:\d+:\d+\)|"
    r"(?:/[A-Za-z0-9_.\-@]+(?:/[A-Za-z0-9_.\-@]+)+|[A-Za-z]:\\[^\s]+)|"
    r"\b(?:[A-Z][A-Za-z0-9]*(?:Error|Exception|Warning)|FAILED|AssertionError|panic:|TS\d{4}:|error\[E\d{4}\]))"
)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def head_tail_excerpt(text: str, budget: int) -> str:
    """纯头尾裁剪（不跑任何正则）：超长时留约 62% 开头、余下留结尾，中间拼一个 ``…``。"""

    if budget <= 0 or not text:
        return ""
    if len(text) <= budget:
        return text
    if budget <= 12:
        return text[:budget]
    head = int((budget - 1) * 0.62)
    tail = budget - 1 - head
    return f"{text[:head]}…{text[-tail:]}"


def detect_noise_types(text: str) -> list[str]:
    """识别原话中含有的宿主注入脏壳与典型噪声类型。"""

    if not text:
        return []
    found: list[str] = []
    if _XML_ANY_TAG_DETECT_RE.search(text):
        found.append("xml_ide_shell")
    if any(_REF_DUMP_RE.match(line.strip()) for line in text.splitlines()):
        found.append("ref_file_dump")
    if _PROGRESS_DETECT_RE.search(text):
        found.append("progress_bar")
    if any(_PATH_PREFIX_INLINE_RE.match(line.strip()) for line in text.splitlines()):
        found.append("shell_prompt")
    if _IMAGE_TAG_INLINE_RE.search(text):
        found.append("image_tag")
    return found


def has_noise_shell(text: str) -> bool:
    return bool(detect_noise_types(text))


def extract_clean_excerpt(raw_text: str, budget: int) -> str:
    """从脱敏后的人话原句提取单行去噪头尾摘录，总长不超过 ``budget``。"""

    text = (raw_text or "").strip()
    if budget <= 0 or not text:
        return ""

    kept_lines: list[str] = []
    pre_dump_lines: list[str] = []
    in_fence = False

    for raw_line in text.splitlines():
        s = raw_line.strip()
        if _REF_DUMP_RE.match(s):
            break
        pre_dump_lines.append(raw_line)
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not s:
            continue
        if any(pattern.match(s) for pattern in _NOISE_LINE_RES):
            continue
        cleaned = _IMAGE_TAG_INLINE_RE.sub(" ", s).strip()
        cleaned = _PROGRESS_INLINE_RE.sub(" ", cleaned).strip()
        cleaned = _PATH_PREFIX_INLINE_RE.sub("", cleaned)
        cleaned = _one_line(cleaned)
        if cleaned:
            kept_lines.append(cleaned)

    # 全是噪声时只用引用文件 dump 之前的原样文字兜底；整段以 dump 开头就是空的，绝不回退到 dump 正文
    joined = _one_line(" ".join(kept_lines if kept_lines else pre_dump_lines))
    return head_tail_excerpt(joined, budget)


def smart_clean_excerpt(raw_text: str, budget: int) -> str:
    """带门控与代码/报错证据回填的单行摘录（供冷热写盘、旧 v1 展示与线索写盘共用）。"""

    raw = (raw_text or "").strip()
    if budget <= 0 or not raw:
        return ""
    if not has_noise_shell(raw):
        return head_tail_excerpt(_one_line(raw), budget)

    shell_stripped, started_with_dump = _strip_noise_shells(raw)
    if started_with_dump or not shell_stripped:
        return ""
    cleaned = extract_clean_excerpt(shell_stripped, budget)
    threshold = min(120, int(0.4 * min(len(shell_stripped), budget)))
    if len(cleaned) < threshold or (not has_noise_shell(shell_stripped) and len(cleaned) < budget):
        evidence = _extract_code_and_error_evidence(shell_stripped)
        if evidence:
            return _compose_evidence_backfill(_extract_pure_prose_only(shell_stripped), evidence, budget)
    return cleaned


def format_d2_current(current: str, chars: int = 1600) -> str:
    """D2-v2 跨会话判同当前首轮摘录：干净短轮原样保真，干净长轮直接头尾裁剪不剃代码块，脏壳轮去噪+证据回填。"""

    raw = (current or "").strip()
    if chars <= 0 or not raw:
        return ""
    if not has_noise_shell(raw):
        return raw if len(raw) <= chars else head_tail_excerpt(raw, chars)
    return smart_clean_excerpt(raw, chars)


def format_hot_earlier_turn(material: str, chars: int = 600) -> str:
    """同会话热上文摘录：干净短轮原样无损保留，脏壳或超预算轮按「原话+末条改口+工具摘要+末句答复」有界装配。"""

    mat = material or ""
    if chars <= 0 or not mat:
        return ""
    instr, interjections, calls, last = _parse_rendered_material(mat)
    noisy = has_noise_shell(instr) or any(has_noise_shell(item) for item in interjections)
    if len(mat) <= chars and not noisy:
        return mat

    said_budget = min(360, max(0, chars - len("他说：")))
    parts = [f"他说：{smart_clean_excerpt(instr, said_budget)}"]
    if interjections:
        clean_interj = smart_clean_excerpt(interjections[-1], 100)
        if clean_interj:
            cand = f"末条改口：{clean_interj}"
            if len("\n".join(parts)) + 1 + len(cand) <= chars:
                parts.append(cand)
    used = len("\n".join(parts))
    rem = chars - used
    if calls and rem >= 12:
        tool_line = _summarize_tool_calls(calls, rem, has_last=bool(last and last != "（没有答复）"))
        if used + 1 + len(tool_line) <= chars:
            parts.append(tool_line)
            rem = chars - len("\n".join(parts))
    if last and last != "（没有答复）" and rem >= 14:
        avail_last = rem - 1 - len("助手最后说：")
        if avail_last >= 6:
            parts.append(f"助手最后说：{head_tail_excerpt(_one_line(last), avail_last)}")
    out = "\n".join(parts)
    return out if len(out) <= chars else head_tail_excerpt(out, chars)


def _strip_noise_shells(raw_text: str) -> tuple[str, bool]:
    pre_dump: list[str] = []
    for line in (raw_text or "").splitlines():
        if _REF_DUMP_RE.match(line.strip()):
            if not pre_dump or all(not item.strip() for item in pre_dump):
                return "", True
            break
        pre_dump.append(line)
    body = _XML_PAIRED_RE.sub("\n", "\n".join(pre_dump))
    return _XML_OPEN_TAG_LINE_RE.sub("", body).strip(), False


def _extract_code_and_error_evidence(shell_stripped: str) -> list[str]:
    evidence: list[str] = []
    seen: set[str] = set()
    in_fence = False
    for raw_line in shell_stripped.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if _PURE_DIVIDER_RE.match(s) or _IMAGE_TAG_INLINE_RE.fullmatch(s) or _PROGRESS_DETECT_RE.fullmatch(s):
            continue
        cleaned = _one_line(
            _PATH_PREFIX_INLINE_RE.sub("", _PROGRESS_INLINE_RE.sub(" ", _IMAGE_TAG_INLINE_RE.sub(" ", s)))
        )
        if cleaned and (in_fence or _EVIDENCE_PATH_OR_ERR_RE.search(cleaned)) and cleaned not in seen:
            seen.add(cleaned)
            evidence.append(cleaned)
    return evidence


def _extract_pure_prose_only(shell_stripped: str) -> str:
    prose_lines: list[str] = []
    in_fence = False
    for raw_line in shell_stripped.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or _PURE_DIVIDER_RE.match(s) or _EVIDENCE_PATH_OR_ERR_RE.search(s):
            continue
        cleaned = _one_line(
            _PATH_PREFIX_INLINE_RE.sub("", _PROGRESS_INLINE_RE.sub(" ", _IMAGE_TAG_INLINE_RE.sub(" ", s)))
        )
        if cleaned:
            prose_lines.append(cleaned)
    return _one_line(" ".join(prose_lines))


def _head_tail_error_biased(text: str, budget: int) -> str:
    if budget <= 0 or not text:
        return ""
    if len(text) <= budget:
        return text
    if budget <= 12:
        return text[-budget:]
    head = max(1, int((budget - 1) * 0.35))
    return f"{text[:head]}…{text[-(budget - 1 - head) :]}"


def _compose_evidence_backfill(prose: str, evidence_lines: list[str], budget: int) -> str:
    selected = evidence_lines if len(evidence_lines) <= 5 else [*evidence_lines[:2], *evidence_lines[-3:]]
    deduped = [line for line in selected if not prose or line not in prose]
    if not deduped:
        return head_tail_excerpt(prose, budget)
    ev_joined = " | ".join(deduped)
    if not prose:
        return _head_tail_error_biased(ev_joined, budget)
    full = f"{prose} | {ev_joined}"
    if len(full) <= budget:
        return full
    prose_part = head_tail_excerpt(prose, min(len(prose), max(24, budget // 3)))
    rem = budget - len(prose_part) - 3
    if rem <= 12:
        return head_tail_excerpt(full, budget)
    return f"{prose_part} | {_head_tail_error_biased(ev_joined, rem)}"[:budget]


def _parse_rendered_material(material: str) -> tuple[str, list[str], list[str], str]:
    lines = material.splitlines()
    if not lines:
        return "", [], [], ""
    section = "instruction"
    instr_lines: list[str] = []
    interjections: list[str] = []
    calls: list[str] = []
    last_lines: list[str] = []
    for idx, line in enumerate(lines):
        if idx == 0 and line.startswith("他说："):
            instr_lines.append(line[3:])
        elif line == "助手干活时他又说（按先后）：":
            section = "interjections"
        elif line == "助手中途说：":
            section = "middle"
        elif line == "助手调用：":
            section = "calls"
        elif line.startswith("助手最后说："):
            section = "last"
            last_lines.append(line[6:])
        elif section == "instruction":
            instr_lines.append(line)
        elif section == "interjections":
            if line.startswith("  - ") or not interjections:
                interjections.append(line[4:] if line.startswith("  - ") else line)
            else:
                interjections[-1] = f"{interjections[-1]}\n{line}"
        elif section == "calls":
            calls.append(line[4:] if line.startswith("  - ") else line)
        elif section == "last":
            last_lines.append(line)
    return "\n".join(instr_lines), interjections, calls, "\n".join(last_lines)


def _summarize_tool_calls(calls: list[str], rem: int, *, has_last: bool) -> str:
    names: list[str] = []
    for line in calls:
        if line.startswith("……（中间省略 ") and line.endswith("）"):
            continue
        head = line.split(" ", 1)[0].strip()
        if head and head not in names:
            names.append(head)
    preview = ",".join(names[:4])
    summary = f"工具({len(calls)})：{preview}" if preview else f"工具：{len(calls)} 次"
    cap = min(len(summary), max(10, rem // 3 if has_last else rem - 1))
    return head_tail_excerpt(summary, cap)


__all__ = [
    "detect_noise_types",
    "extract_clean_excerpt",
    "format_d2_current",
    "format_hot_earlier_turn",
    "has_noise_shell",
    "head_tail_excerpt",
    "smart_clean_excerpt",
]
