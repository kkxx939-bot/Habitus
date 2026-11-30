"""预测层里"还没封口的判断"的读口：生产实现住组合根（``runtime.unsealed``），本包只认这个契约。"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol


class UnsealedReader(Protocol):
    """给还没封口、还没选上词的判断选词（物理一支；会话一支的判断都带着选词结果）。"""

    async def prepare(self, *, until: datetime) -> None: ...


class NoUnsealed:
    """没有判断存储可读时的显式空实现（脚本、离线重放）：明说"最近一段没选"，不是漏了。"""

    async def prepare(self, *, until: datetime) -> None:
        return None


__all__ = ["NoUnsealed", "UnsealedReader"]
