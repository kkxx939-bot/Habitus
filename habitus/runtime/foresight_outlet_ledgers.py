"""提醒出口里的两支（裁定 102、42）：出口只有宿主里的会话一个，人只有一个；两支共用这一个出口，共用的是出口，不是数据。

出口的传输状态按支存：``<foresight_root>/<lane>/outlet``（``OutletStores``）。宿主来取时看两支的可取请求合在一起、按最晚时限给；
每条请求、取走记录都带是哪一支，写进那一支的目录。两支之间不仲裁。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from habitus.foresight.errors import ForesightError
from habitus.runtime.foresight_outlet_store import OutletStore

#: 一支出口的传输状态在 ``<foresight_root>/<lane>/outlet``。
OUTLET_DIRECTORY = "outlet"


class OutletStores:
    """两支的出口传输状态合成出口看到的那一份（``OutletStore`` 的读写面）：读合在一起，写按记录带的支进那一支的目录。"""

    def __init__(self, stores: Mapping[str, OutletStore]) -> None:
        if not stores:
            raise ValueError("the reminder outlet keeps at least one branch's transport state")
        self.stores = dict(stores)

    def of(self, lane: str) -> OutletStore:
        store = self.stores.get(lane)
        if store is None:
            raise ForesightError(f"the reminder outlet has no {lane} branch")
        return store

    def read_open(self) -> tuple[dict[str, Any], ...]:
        return tuple(row for store in self.stores.values() for row in store.read_open())

    def claims(self) -> dict[str, dict[str, Any]]:
        return {key: raw for store in self.stores.values() for key, raw in store.claims().items()}

    def write_claim(self, request_id: str, payload: Mapping[str, Any]) -> None:
        request = payload.get("request")
        self.of(str(request.get("lane") if isinstance(request, Mapping) else None)).write_claim(request_id, payload)

    def remove_claim(self, request_id: str) -> bool:
        return any([store.remove_claim(request_id) for store in self.stores.values()])

    def broken_claims(self) -> tuple[str, ...]:
        return tuple(key for store in self.stores.values() for key in store.broken_claims())

    def take_unreadable(self) -> tuple[str, ...]:
        return tuple(path for store in self.stores.values() for path in store.take_unreadable())


__all__ = ["OUTLET_DIRECTORY", "OutletStores"]
