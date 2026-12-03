"""Who may be built on: the candidates on the Pareto frontier, and the one the proposer names."""

from __future__ import annotations

import pytest

from evosearch.loop import parents

TWO = [{"name": "quality", "direction": "max"}, {"name": "cost", "direction": "min"}]


def candidate(name: str, **metrics) -> dict:
    return {"candidate": name, "status": "evaluated", "metrics": metrics}


def test_a_candidate_leaves_the_pool_when_something_beats_it():
    a, b = candidate("A", quality=0.60, cost=200), candidate("B", quality=0.55, cost=150)
    c = candidate("C", quality=0.70, cost=180)

    assert parents.eligible_parents([a, b], TWO) == ["A", "B"]
    assert parents.eligible_parents([a, b, c], TWO) == ["B", "C"]


def test_the_proposer_names_a_parent_from_the_pool():
    pool = ["iter_001", "iter_002"]
    assert parents.parent_from_proposal({"parent": "iter_002"}, pool) == "iter_002"
    with pytest.raises(parents.PolicyError):
        parents.parent_from_proposal({"parent": "iter_009"}, pool)
