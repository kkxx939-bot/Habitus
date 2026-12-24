"""选词原话的确定性去噪与头尾摘录（零外部依赖，不调模型）。

两步分工：
- 写盘（``extract_clean_excerpt``）：写 ``PickTurnLog/v2`` 时做一次——截断引用文件 dump、剥掉围栏代码块、纯噪声行
  与行内图片标记 / 进度条 / shell 提示符，再做头尾裁剪，只留下人真正要办的那句话；
- 展示（``head_tail_excerpt``）：读回已去噪的 ``v2`` 摘录拼进【最近的记录】时只做纯头尾裁剪，不二次跑正则
  （避免头尾拼接后的 ``…`` 意外撞上进度条等正则而吞字）。旧 ``v1`` 行展示时仍走 ``extract_clean_excerpt``。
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
_PATH_PREFIX_INLINE_RE = re.compile(r"^(?:(?:\([^)]+\)\s*)?[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+:[^\s$#]*[$#]\s*)+")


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


__all__ = ["extract_clean_excerpt", "head_tail_excerpt"]
