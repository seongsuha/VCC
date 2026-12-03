"""Which candidates are not beaten, over whatever axes the experiment declared.

**Objectives are data, never code.** What a run optimises is one of the things being studied, so
nothing here knows the word "accuracy". Two axes and five are the same path.

`axis_movement` earns its place separately: an axis on which nothing ever moves is a column, not an
objective. A cost axis sitting at the same value for twenty iterations means every candidate attached
to a pre-built index rather than building one — and three iterations of that number say so, if
anyone is looking at it.
"""

from __future__ import annotations

from typing import Any

__all__ = ["pareto", "dominates", "axis_movement", "scored"]


def scored(ledger: list[dict]) -> list[dict]:
    """Only rows with numbers. A rejected candidate has no metrics and cannot be on a frontier."""
    return [row for row in ledger
            if row.get("status") == "evaluated" and (row.get("metrics") or {})]


def pareto(ledger: list[dict], objectives: list[dict]) -> list[str]:
    """The candidates no other candidate beats on every axis at once.

    A candidate worse on one axis and better on another survives — which is the point of having more
    than one axis, and what makes an expensive-but-better representation legible instead of just losing.
    """
    rows = scored(ledger)
    if not objectives:
        return [r["candidate"] for r in rows]

    front = []
    for row in rows:
        if not any(dominates(other, row, objectives) for other in rows if other is not row):
            front.append(row["candidate"])
    return front


def dominates(a: dict, b: dict, objectives: list[dict]) -> bool:
    """`a` beats `b` if it is at least as good everywhere and better somewhere.

    Public because a frontier over a subset is the same test over fewer rows, and a caller that had
    to reach for a private name would be taking a liberty rather than using an interface.
    """
    at_least_as_good, better_somewhere = True, False
    for objective in objectives:
        name, direction = objective["name"], objective.get("direction", "max")
        left, right = (a.get("metrics") or {}).get(name), (b.get("metrics") or {}).get(name)
        # An axis one of the two never measured cannot say which is better, so it drops out and the
        # rest decide.
        if left is None or right is None:
            continue
        if direction == "max":
            at_least_as_good &= left >= right
            better_somewhere |= left > right
        else:
            at_least_as_good &= left <= right
            better_somewhere |= left < right
    return at_least_as_good and better_somewhere


def axis_movement(ledger: list[dict], objectives: list[dict]) -> dict[str, dict[str, Any]]:
    """Per axis: how many distinct values it ever took, and its range.

    **An axis nothing moves on is a column, not an objective.** Reported so that is visible after three
    iterations rather than after twenty-three.
    """
    rows = scored(ledger)
    out: dict[str, dict[str, Any]] = {}
    for objective in objectives:
        name = objective["name"]
        values = [(r.get("metrics") or {}).get(name) for r in rows]
        values = [v for v in values if isinstance(v, (int, float))]
        out[name] = {
            "n": len(values),
            "distinct": len(set(values)),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "moved": len(set(values)) > 1,
        }
    return out
