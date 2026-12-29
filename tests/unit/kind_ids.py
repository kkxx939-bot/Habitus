from __future__ import annotations

from hashlib import sha256

from habitus.behavior.kinds.ids import ClassId, KindIdError, Lane, lane_of_token

_SPACE = 900_000
_SEEN: dict[str, str] = {}


def kind_id(name: str, lane: Lane = Lane.SESSION) -> str:
    try:
        lane_of_token(name)
    except KindIdError:
        pass
    else:
        return name
    number = 1_000 + int(sha256(f"{lane.value}:{name}".encode()).hexdigest(), 16) % _SPACE
    token = str(ClassId(lane, number))
    owner = _SEEN.setdefault(token, name)
    if owner != name:
        raise AssertionError(f"test kind ids collide: {owner!r} and {name!r} both map to {token}")
    return token


def kind_names() -> dict[str, str]:
    return dict(_SEEN)


__all__ = ["kind_id", "kind_names"]
