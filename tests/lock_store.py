from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from habitus.infrastructure.store.contracts.lock import LockLostError, LockStoreSnapshot, LockToken

_PROCESS_COORDINATION_DOMAIN = f"process:{uuid.uuid4().hex}"


class ProcessLocalLockStore:
    def __init__(self) -> None:
        self.locks: dict[str, tuple[str, int, datetime, datetime]] = {}
        self.fences: dict[str, int] = {}
        self._guard = threading.RLock()

    @property
    def coordination_domain(self) -> str:
        return _PROCESS_COORDINATION_DOMAIN

    def acquire(self, lock_key: str, ttl_seconds: int = 30) -> LockToken:
        with self._guard:
            now = datetime.now(UTC)
            existing = self.locks.get(lock_key)
            if existing is not None and existing[2] > now:
                raise TimeoutError(f"Lock already held: {lock_key}")
            fence = self.fences.get(lock_key, 0) + 1
            self.fences[lock_key] = fence
            token = uuid.uuid4().hex
            self.locks[lock_key] = (
                token,
                fence,
                now + timedelta(seconds=max(1, ttl_seconds)),
                now,
            )
            return LockToken(lock_key=lock_key, token=token, fence=fence)

    def renew(self, token: LockToken, ttl_seconds: int = 30) -> LockToken:
        with self._guard:
            self._assert_owned_unlocked(token)
            self.locks[token.lock_key] = (
                token.token,
                token.fence,
                datetime.now(UTC) + timedelta(seconds=max(1, ttl_seconds)),
                self.locks[token.lock_key][3],
            )
        return token

    def assert_owned(self, token: LockToken) -> None:
        with self._guard:
            self._assert_owned_unlocked(token)

    @contextmanager
    def fenced(self, tokens: Sequence[LockToken], ttl_seconds: int = 30) -> Iterator[None]:
        with self._guard:
            for token in tokens:
                self._assert_owned_unlocked(token)
            expires_at = datetime.now(UTC) + timedelta(seconds=max(1, ttl_seconds))
            for token in tokens:
                self.locks[token.lock_key] = (token.token, token.fence, expires_at, self.locks[token.lock_key][3])
            yield
            expires_at = datetime.now(UTC) + timedelta(seconds=max(1, ttl_seconds))
            for token in tokens:
                self._assert_identity_unlocked(token)
                self.locks[token.lock_key] = (token.token, token.fence, expires_at, self.locks[token.lock_key][3])

    def release(self, token: LockToken) -> None:
        with self._guard:
            current = self.locks.get(token.lock_key)
            if current is not None and current[:2] == (token.token, token.fence):
                self.locks.pop(token.lock_key, None)

    def discard_idle(self, lock_key: str) -> bool:
        with self._guard:
            existing = self.locks.get(lock_key)
            if existing is not None and existing[2] > datetime.now(UTC):
                return False
            removed = self.locks.pop(lock_key, None) is not None
            removed = self.fences.pop(lock_key, None) is not None or removed
            return removed

    def observability_snapshot(self, *, warning_seconds: float) -> LockStoreSnapshot:
        now = datetime.now(UTC)
        with self._guard:
            active = [item for item in self.locks.values() if item[2] > now]
            ages = [max(0.0, (now - item[3]).total_seconds()) for item in active]
        return LockStoreSnapshot(
            active_count=len(active),
            hanging_count=sum(age >= warning_seconds for age in ages),
            max_active_age_seconds=max(ages, default=0.0),
        )

    def _assert_owned_unlocked(self, token: LockToken) -> None:
        self._assert_identity_unlocked(token)
        current = self.locks[token.lock_key]
        if current[2] <= datetime.now(UTC):
            raise LockLostError(f"Lock lease lost: {token.lock_key}")

    def _assert_identity_unlocked(self, token: LockToken) -> None:
        current = self.locks.get(token.lock_key)
        if current is None or current[:2] != (token.token, token.fence):
            raise LockLostError(f"Lock lease lost: {token.lock_key}")


__all__ = ["ProcessLocalLockStore"]
