"""主体所在地：时区与当地日历。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from typing import Any
from zoneinfo import ZoneInfo, available_timezones

from habitus.config.loader import construct_config

# 地区码只做形状校验（ISO 3166-1 两位国家码，或带 3166-2 的下一级：US-CA），不内置国家表：
# 当地日历数据自己知道认哪些地区，配置层替它立一张表只会过期。日历跟着这个人在哪，不跟着服务部署在哪。
_REGION = re.compile(r"[A-Z]{2}(-[A-Z0-9]{1,3})?")


@cache
def _known_timezones() -> frozenset[str]:
    return frozenset(available_timezones())


@dataclass(frozen=True)
class LocaleConfig:
    """主体的时区、地区码与当地日历数据目录。"""

    timezone: str = "Asia/Singapore"
    region: str = "SG"
    calendar_path: str | None = None

    def __post_init__(self) -> None:
        if not self.timezone.strip():
            raise ValueError("locale.timezone must be a non-empty IANA time zone name")
        # 按 tzdata 的名字表逐字比对（区分大小写），不用 ZoneInfo 能不能打开来判：macOS 默认文件系统不分大小写，
        # "asia/singapore" 在那里打得开，配置搬到 Linux 就读不出来
        if self.timezone not in _known_timezones():
            raise ValueError(
                f"locale.timezone is not a known IANA time zone (names are case-sensitive): {self.timezone!r}"
            )
        if _REGION.fullmatch(self.region) is None:
            raise ValueError("locale.region must be an ISO 3166 code such as CN, SG or US-CA")
        if self.calendar_path is not None and not self.calendar_path.strip():
            raise ValueError("locale.calendar_path must be a non-empty directory path or null")

    def zone(self) -> ZoneInfo:
        """组合根用它造时钟与本地日界；校验已经在构造时做过。"""

        return ZoneInfo(self.timezone)

    @classmethod
    def from_mapping(cls, value: Any) -> LocaleConfig:
        return construct_config(cls, value, "config.locale")


__all__ = ["LocaleConfig"]
