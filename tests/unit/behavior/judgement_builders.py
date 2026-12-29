from __future__ import annotations

from typing import Any

from habitus.behavior.fusion.judgement import (
    BehaviorClaim,
    BehaviorFact,
    BehaviorJudgement,
    BehaviorJudgementBatch,
    JudgementStatus,
    JudgementStatusBasis,
)

SUBJECT = "家庭成员A"


def judgement(
    judgement_no: int,
    *,
    behavior: str | None = None,
    goal: str | None = None,
    summary: str | None = None,
    subjects: list[str] | None = None,
    basis: list[str] | None = None,
    status: str | None = "completed",
    status_basis: str | None = "observed",
) -> dict[str, Any]:
    facts = basis or []
    unreadable = behavior is None
    return {
        "judgement_no": judgement_no,
        "subjects": [] if unreadable else list(subjects or [SUBJECT]),
        "behavior": behavior,
        "goal": goal,
        "summary": None if unreadable else (summary or f"{behavior}的摘要"),
        "basis": [{"basis_no": index, "semantics": item} for index, item in enumerate(facts, start=1)],
        "status": None if unreadable else status,
        "status_basis": None if unreadable else status_basis,
    }


def unreadable(judgement_no: int) -> dict[str, Any]:
    return judgement(judgement_no, behavior=None, status=None, status_basis=None)


def frames(assignment: list[list[tuple[int, int | None]]]) -> list[dict[str, Any]]:
    return [
        {
            "no": index,
            "assignments": [{"judgement_no": judgement_no, "basis_no": basis_no} for judgement_no, basis_no in items],
        }
        for index, items in enumerate(assignment, start=1)
    ]


def wire(
    judgements: list[dict[str, Any]],
    assignment: list[list[tuple[int, int | None]]],
) -> dict[str, Any]:
    return {"judgements": judgements, "frames": frames(assignment)}


def batch_from(raw: dict[str, Any]) -> BehaviorJudgementBatch:
    covers: dict[int, list[int]] = {}
    steps: dict[tuple[int, int], list[int]] = {}
    for frame in raw["frames"]:
        for item in frame["assignments"]:
            covers.setdefault(item["judgement_no"], []).append(frame["no"])
            if item["basis_no"] is not None:
                steps.setdefault((item["judgement_no"], item["basis_no"]), []).append(frame["no"])
    judgements = []
    for item in raw["judgements"]:
        number = item["judgement_no"]
        basis = tuple(
            BehaviorFact(semantics=fact["semantics"], fragment_nos=tuple(steps[(number, fact["basis_no"])]))
            for fact in item["basis"]
            if (number, fact["basis_no"]) in steps
        )
        judgements.append(
            BehaviorJudgement(
                judgement_no=number,
                covers=tuple(covers[number]),
                subjects=tuple(item["subjects"]),
                claim=BehaviorClaim(behavior=item["behavior"], goal=item["goal"], summary=item["summary"], basis=basis),
                status=None if item["status"] is None else JudgementStatus(item["status"]),
                status_basis=None if item["status_basis"] is None else JudgementStatusBasis(item["status_basis"]),
            )
        )
    judgements.sort(key=lambda entry: entry.covers[0])
    return BehaviorJudgementBatch(tuple(judgements))


__all__ = ["SUBJECT", "batch_from", "frames", "judgement", "unreadable", "wire"]
