"""模型输出的文本预清洗，各模型触点的装配层共用。"""

from __future__ import annotations


def clean_line(value: object) -> str:
    """去不可打印字符、折叠空白、去首尾；非文本得空串。"""

    if not isinstance(value, str):
        return ""
    printable = "".join(character if character.isprintable() else " " for character in value)
    return " ".join(printable.split())


__all__ = ["clean_line"]
