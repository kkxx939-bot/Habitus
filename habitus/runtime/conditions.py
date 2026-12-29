"""外部条件在组合根的装配：两支语义树、换代与白天判用同一个当地日历，按 ``config.locale`` 读放假安排。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from habitus.conditions import DayType, LocalCalendar
from habitus.conditions.calendar_data import bundled_holiday_directory, read_holiday_table
from habitus.config import HabitusConfig


class SharedCalendar:
    """一个可重读的当地日历：答法全部转给当前那一份 ``LocalCalendar``，``refresh`` 换成重读出来的一份。"""

    def __init__(
        self,
        region: str,
        directory: str | Path | None,
        *,
        region_on: Callable[[date], str] | None = None,
    ) -> None:
        self.region = region
        self.directory = directory
        self._current = LocalCalendar()
        #: 没有放假数据的地区用的日历：日型答不出。
        self._elsewhere = LocalCalendar()
        self.region_on = region_on
        self.problems: tuple[str, ...] = ()
        self.refresh()

    def refresh(self) -> bool:
        """重读放假数据；数据版本变了返回 True。"""

        table, problems = read_holiday_table(self.region, self.directory)
        before = self._current.version
        self._current = LocalCalendar(table)
        self.problems = problems
        return self._current.version != before

    @property
    def version(self) -> str:
        return self._current.version

    @property
    def years(self) -> tuple[int, ...]:
        """当前已载入放假数据的年份（升序）。"""

        return tuple(sorted(self._current.table.years))

    def day_type(self, day: date) -> DayType | None:
        return self._on(day).day_type(day)

    def _on(self, day: date) -> LocalCalendar:
        if self.region_on is None or self.region_on(day) == self.region:
            return self._current
        return self._elsewhere


def local_calendar(config: HabitusConfig) -> SharedCalendar:
    """放假安排是外接组件：``locale.calendar_path`` 给了目录就只读它；没给就读随包附带的这个地区的那一份，地区没带就日型未知。"""

    region = config.locale.region
    directory = config.locale.calendar_path
    return SharedCalendar(
        region,
        directory if directory is not None else bundled_holiday_directory(region),
    )


__all__ = ["SharedCalendar", "local_calendar"]
