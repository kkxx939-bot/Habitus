"""跨公开边界复用的敏感文本清理。"""

from __future__ import annotations

import re

# 路径允许含空格与逗号，到行尾、双引号或"冒号加空白"为止；其后是报错原因，不属于路径。
_PATH_CHAR = r'(?!:(?:\s|$))[^"]'
_PATH_TAIL = f"(?:{_PATH_CHAR})*"

# 密钥前面不能紧挨着拉丁字母或数字，同时识别 JSON 字面转义空白（\b/\f/\n/\r/\t）与 \uXXXX 后的密钥；
# 不用 ``\b``：中文字符也算"词字符"，「密钥是sk-…」里 ``\b`` 不成立，会整条漏掉。
_SAFE_START = r"(?:(?<![A-Za-z0-9])|(?<=\\[bfnrt])|(?<=\\u[0-9a-fA-F]{4}))"

_PEM_FULL = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"(?:(?!(?<!\\)\"\s*[,}:]).)*?"
    r"-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_PEM_UNCLOSED_HEAD = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?:\\r|\\n|[A-Za-z0-9+/=\s]){0,16384}")
_PEM_ORPHAN_TAIL = re.compile(r"(?:(?:[A-Za-z0-9+/=]{8,}(?:\\r?\\n|\r?\n))+)?-----END [A-Z0-9 ]*PRIVATE KEY-----")

_BEARER_SECRET = re.compile(r"(?i)" + _SAFE_START + r"Bearer\s+[^\s,;\"']+")
_NAMED_SECRET = re.compile(
    r"(?i)" + _SAFE_START + r"(api[_-]?key|authorization|password|secret|token)(?![A-Za-z0-9])\s*[:=：]\s*[^\s,;\"']+"
)
_PREFIXED_SECRETS = (
    re.compile(r"(?i)" + _SAFE_START + r"(?:ghp|github_pat|sk|xox[baprs])[-_][A-Za-z0-9._-]+"),
    re.compile(_SAFE_START + r"ark-[A-Za-z0-9\-]{16,}"),
    re.compile(_SAFE_START + r"gh[ousr]_[A-Za-z0-9]{20,}"),
    re.compile(_SAFE_START + r"AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"),
    re.compile(_SAFE_START + r"AIza[0-9A-Za-z_\-]{30,}"),
    re.compile(_SAFE_START + r"hf_[A-Za-z0-9]{20,}"),
    re.compile(_SAFE_START + r"glpat-[A-Za-z0-9_\-]{16,}"),
    re.compile(_SAFE_START + r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
)
# 云服务回包把被拒的凭据原样夹在方括号里（例如 401：``The security token[AK…] included in the request is invalid``）；
# 作用于所有模型与外部服务的错误文本，不针对某一家
_BRACKETED_SECRET = re.compile(
    r"(?i)"
    + _SAFE_START
    + r"(access[\s_-]?key(?:[\s_-]?id)?|secret(?:[\s_-]?key)?|token|password|credential)\s*\[[^\]\s]+\]"
)
_FILE_URL = re.compile(rf"(?i)\bfile://(?:[^/\s]+)?/{_PATH_TAIL}")
_NETWORK_PATH_URL = re.compile(rf"(?i)\b(?:smb|nfs|afp)://[^/\s]+/{_PATH_TAIL}")
_FORWARD_UNC_PATH = re.compile(rf"(?<![A-Za-z0-9:])//[^/\s]+/{_PATH_TAIL}")
_UNC_PATH = re.compile(rf"(?<![A-Za-z0-9])\\\\(?:\?\\)?{_PATH_TAIL}")
_WINDOWS_ROOTED_PATH = re.compile(rf"(?<![A-Za-z0-9\\])\\(?![\\?])(?:(?!\\){_PATH_CHAR})+(?:\\{_PATH_TAIL})?")
_WINDOWS_PATH = re.compile(rf"(?i)(?<![A-Za-z0-9])[A-Z]:[\\/]{_PATH_TAIL}")
_WINDOWS_DRIVE_RELATIVE_PATH = re.compile(rf"(?i)(?<![A-Za-z0-9])[A-Z]:(?![\\/])[^\\/:]+[\\/]{_PATH_TAIL}")
_POSIX_PATH = re.compile(rf"(?<![A-Za-z0-9/])/(?!/)(?:(?!/){_PATH_CHAR})+(?:/{_PATH_TAIL})?")
_PATHS = (
    _FILE_URL,
    _NETWORK_PATH_URL,
    _FORWARD_UNC_PATH,
    _UNC_PATH,
    _WINDOWS_PATH,
    _WINDOWS_DRIVE_RELATIVE_PATH,
    _WINDOWS_ROOTED_PATH,
    _POSIX_PATH,
)


def redact_sensitive_text(value: str) -> str:
    """清理凭据与各平台绝对路径后折叠空白。

    凭据在整段文本上识别（可跨行）；路径逐行识别，止于行尾、双引号或"冒号加空白"，
    所以路径后的报错原因和多行栈的末行异常保留下来。
    """

    text = redact_secrets(value)
    return " ".join(" ".join(_redact_paths(line) for line in text.splitlines()).split())


def redact_secrets(value: str) -> str:
    """只清理凭据（PEM 私钥、Bearer、``key=…``、带前缀的厂商密钥/JWT、回包里夹在方括号里的凭据），路径与空白原样保留：
    给本机终端看的一行原因用（路径要留着他才知道是哪儿）。"""

    text = value
    if "PRIVATE KEY-----" in text:
        text = _PEM_FULL.sub("[REDACTED]", text)
        text = _PEM_UNCLOSED_HEAD.sub("[REDACTED]", text)
        text = _PEM_ORPHAN_TAIL.sub("[REDACTED]", text)
    text = _BEARER_SECRET.sub("Bearer [REDACTED]", text)
    text = _NAMED_SECRET.sub(lambda match: f"{match.group(1)}=[REDACTED]", text)
    text = _BRACKETED_SECRET.sub(lambda match: f"{match.group(1)}[REDACTED]", text)
    for pattern in _PREFIXED_SECRETS:
        text = pattern.sub("[REDACTED]", text)
    return text


def _redact_paths(line: str) -> str:
    for pattern in _PATHS:
        line = pattern.sub("[PATH]", line)
    return line


__all__ = ["redact_secrets", "redact_sensitive_text"]
