"""确定性失败的标记基类：同样的输入再试多少次也是同样的失败（提示词超长、条数超限、校验不过）。"""

from __future__ import annotations


class DeterministicFailure(Exception):  # noqa: N818 - 标记基类，名字表达"这类失败"，各层的具体异常才叫 *Error
    """标记：重试也不会好。"""


__all__ = ["DeterministicFailure"]
