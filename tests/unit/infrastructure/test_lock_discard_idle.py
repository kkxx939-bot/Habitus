from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from habitus.infrastructure.store.contracts import LockLostError, LockStore
from habitus.infrastructure.store.sqlite import SQLiteLockStore
from habitus.infrastructure.store.sqlite.lock_store import SQLiteLockStoreConfig
from tests.lock_store import ProcessLocalLockStore


@pytest.fixture(params=["process", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> LockStore:
    if request.param == "process":
        return ProcessLocalLockStore()
    return SQLiteLockStore(tmp_path / "locks.sqlite3", owner="lifecycle-test")


def test_held_lock_is_not_discarded(store: LockStore) -> None:
    token = store.acquire("source:a", ttl_seconds=30)
    assert not store.discard_idle("source:a")
    store.assert_owned(token)


def test_released_lock_is_discarded_and_old_token_stays_invalid(store: LockStore) -> None:
    old = store.acquire("source:a", ttl_seconds=30)
    store.release(old)
    assert store.discard_idle("source:a")
    new = store.acquire("source:a", ttl_seconds=30)
    assert new.token != old.token
    with pytest.raises((LockLostError, TimeoutError)):
        store.assert_owned(old)
    store.assert_owned(new)


def test_expired_lock_is_discarded(store: LockStore) -> None:
    store.acquire("source:a", ttl_seconds=1)
    time.sleep(1.1)
    assert store.discard_idle("source:a")


def test_missing_lock_reports_nothing_removed(store: LockStore) -> None:
    assert not store.discard_idle("never-acquired")


def test_sqlite_discard_idle_skips_on_contention_and_preserves_release_and_error_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "locks.sqlite3"
    store = SQLiteLockStore(db_path, owner="worker-a", config=SQLiteLockStoreConfig(timeout_seconds=0.05))
    old = store.acquire("source:a", ttl_seconds=30)
    store.release(old)

    # 1) 另一连接持 BEGIN IMMEDIATE 写事务造成真实锁库忙：已初始化与延迟初始化的 discard_idle 均返回 False，不抛错
    blocker = sqlite3.connect(db_path, isolation_level=None)
    lazy = SQLiteLockStore(db_path, owner="lazy", config=SQLiteLockStoreConfig(timeout_seconds=0.05), initialize=False)
    try:
        blocker.execute("BEGIN IMMEDIATE")
        assert store.discard_idle("source:a") is False
        assert lazy.discard_idle("source:a") is False
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    # 2) 清理因忙跳过后重新获取租约，新令牌有效，旧令牌仍不能通过 assert_owned 或释放新锁
    new = store.acquire("source:a", ttl_seconds=30)
    assert new.fence == old.fence + 1
    with pytest.raises(LockLostError):
        store.assert_owned(old)
    store.release(old)
    store.assert_owned(new)

    # 3) release() 遇到锁库忙竞争仍必须抛 TimeoutError，绝不静默成功
    blocker = sqlite3.connect(db_path, isolation_level=None)
    try:
        blocker.execute("BEGIN IMMEDIATE")
        with pytest.raises(TimeoutError, match="busy while releasing"):
            store.release(new)
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
    store.assert_owned(new)
    store.release(new)

    # 4) DELETE 后 commit() 遇竞争：回滚并返回 False，原行保留；竞争解除后再次清理返回 True
    real_connect = store._connect

    class _BusyCommitConnection:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        @property
        def in_transaction(self) -> bool:
            return self._inner.in_transaction

        def execute(self, sql: str, params: tuple[object, ...] = ()) -> sqlite3.Cursor:
            return self._inner.execute(sql, params)

        def commit(self) -> None:
            raise sqlite3.OperationalError("database is locked")

        def rollback(self) -> None:
            self._inner.rollback()

        def close(self) -> None:
            self._inner.close()

    monkeypatch.setattr(store, "_connect", lambda: _BusyCommitConnection(real_connect()))
    assert store.discard_idle("source:a") is False
    monkeypatch.setattr(store, "_connect", real_connect)
    assert store.discard_idle("source:a") is True

    # 5) 非竞争性 OperationalError（非 database is locked）仍原样上抛
    class _CorruptConnection:
        in_transaction = False

        def execute(self, _sql: str, _params: tuple[object, ...] = ()) -> sqlite3.Cursor:
            raise sqlite3.OperationalError("disk I/O error")

        def rollback(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(store, "_connect", lambda: _CorruptConnection())
    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        store.discard_idle("source:a")
