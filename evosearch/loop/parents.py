"""Who may be built on, and which of them is.

Two questions, deliberately apart:

    survival        which candidates are still eligible to be a parent
    parent choice   which of those eligible candidates this iteration explores

The frontier answers the first; a policy answers the second and allocates exploration by it. Fused,
the allocation question cannot be asked: it is answered by whatever the survival rule's ordering
happens to produce.

**Eligibility is live.** It is the global Pareto frontier of the ledger as it stands, so a candidate
leaves the pool when something beats it.

Each iteration has one parent and one proposal, so the loop grows a single lineage at a time.
"""

from __future__ import annotations

import random
from typing import Callable

from evosearch.loop import frontier

__all__ = ["eligible_parents", "choose_parent", "parent_from_proposal", "defers",
           "POLICIES", "DEFAULT_POLICY", "PolicyError"]

#: The policy an experiment gets without asking. `newest` keeps a lineage deepening one idea, which
#: is what the evidence favours when nothing has said otherwise.
DEFAULT_POLICY = "newest"


class PolicyError(ValueError):
    """An unusable parent-choice policy, or a parent the pool does not hold."""


# ── survival: who is eligible ─────────────────────────────────────────────────

def eligible_parents(ledger: list[dict], objectives: list[dict]) -> list[str]:
    """Every candidate that may be built on now: the global Pareto frontier, in ledger order."""
    return frontier.pareto(ledger, objectives)


# ── parent choice: which eligible candidate this iteration explores ───────────

def _newest(eligible: list[str], ledger: list[dict], seed: int | None) -> str | None:
    """The newest of the pool as it stands now.

    **Now, not when it was first eligible.** A live pool can shrink, so the newest eligible candidate
    can move backwards in time — a candidate that was newest last iteration may have been beaten
    since, and the honest answer is then an older one rather than a candidate nothing would build on.
    """
    return eligible[-1] if eligible else None


def _random(eligible: list[str], ledger: list[dict], seed: int | None) -> str | None:
    """A seeded draw from the pool: exploration allocated without judgement, as a baseline.

    Seeded from the run's own seed and the ledger's length, so a resumed run at the same iteration
    draws what it drew and two runs of one experiment are comparable branch for branch.
    """
    if not eligible:
        return None
    return random.Random(f"{seed}:{len(ledger)}").choice(eligible)


def _proposer(eligible: list[str], ledger: list[dict], seed: int | None) -> str | None:
    """Deferred: the proposer names it in `proposal.json`. See `parent_from_proposal`."""
    return None


#: Each policy, and whether it resolves before the proposer runs. A deferred one has no answer until
#: there is a proposal, which is why the loop asks twice rather than calling one function.
POLICIES: dict[str, tuple[Callable[..., str | None], bool]] = {
    "newest": (_newest, False),
    "random": (_random, False),
    "proposer": (_proposer, True),
}


def defers(policy: str) -> bool:
    """Whether this policy's answer only exists after the proposer has written something."""
    return _policy(policy)[1]


def choose_parent(policy: str, eligible: list[str], ledger: list[dict],
                  seed: int | None = None) -> str | None:
    """The parent, for a policy that can answer before the proposer runs. None for a deferred one."""
    return _policy(policy)[0](eligible, ledger, seed)


def parent_from_proposal(proposal: dict | None, eligible: list[str],
                         frozen: str | None = None) -> str:
    """The parent a proposal names, checked against the pool it was offered.

    Raises `PolicyError` with the sentence the proposer repairs against. **Not substituted**: a parent
    quietly replaced by another would make the theme a claim about one candidate and the lineage a
    record of a different one, which is the thing this whole path exists to prevent.

    `frozen` is the parent an earlier attempt of this iteration already fixed. A later attempt repairs
    the candidate that failed rather than starting a second idea, so it may not move.
    """
    named = str((proposal or {}).get("parent") or "").strip()
    if not named:
        raise PolicyError(
            "this proposal names no `parent`. Choose one of the candidates offered as a parent in "
            "feedback.md and name it, because what your candidate changes is measured against it: "
            + _offered(eligible))

    if frozen and named != frozen:
        raise PolicyError(
            f"this attempt names parent {named!r} and an earlier attempt of this iteration already "
            f"chose {frozen!r}. An attempt after a failure repairs the candidate that failed — it is "
            f"not a second idea — so the parent cannot move. Keep {frozen!r}.")

    if named not in eligible:
        raise PolicyError(
            f"{named!r} is not a candidate this iteration may build on. " + _offered(eligible))
    return named


def _offered(eligible: list[str]) -> str:
    return (f"Available: {', '.join(eligible)}." if eligible
            else "No candidate is eligible, which is a fault in the run rather than in this proposal.")


def _policy(policy: str) -> tuple[Callable[..., str | None], bool]:
    try:
        return POLICIES[policy]
    except KeyError:
        raise PolicyError(f"unknown parent-choice policy {policy!r}. "
                          f"Known: {', '.join(sorted(POLICIES))}") from None
