"""What happened, and why.

A small module with its own file, because the gates, the loop, the ledger and the feedback writer all
read this vocabulary, and defining it inside any one of them would put four copies of "what counts as a
failure" in the codebase.

**A gate failure is the proposer's to fix. There is no second kind**, and deliberately so. A `class`
field separating candidate faults from infrastructure ones cannot be filled in, because every signal
is ambiguous:

    the import timed out              →  a slow filesystem, or `while True:` at module level
    Elasticsearch refused             →  the service is down, or the candidate has a wrong URL
    the entity files are missing      →  our build, or a candidate's build that wrote them wrong

A guess wearing the costume of a fact is bad enough; one that decides whether an iteration is charged
is worse.

**Nothing has to be classified.** The proposer gets the whole reason and repairs, and the repair loop
absorbs a transient problem on its own — a slow import simply passes on the next attempt. When the
repairs are exhausted, that one iteration is recorded as rejected, with every attempt's reason, and
the run goes on to its next. A row of rejections is how a problem on our side reaches us: an outcome
rather than an inference.

**`reason` is the field that matters.** A record saying only that an iteration failed, with a score
of 0, is permanently undiagnosable, and no amount of classification fixes that.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Callable

__all__ = ["Status", "GateResult", "Gates", "InfrastructureFailure",
           "passed", "failed", "timed"]


class InfrastructureFailure(RuntimeError):
    """Ours, not the candidate's. It stops the run rather than becoming a row.

    A candidate can be wrong; our equipment can only be broken. A shard that wrote no rows produces a
    result over questions nobody answered — not a low score but the absence of one — and a row saying
    `evaluated` about it tells the proposer its change destroyed the result and invites it to revert
    something that was never tested.

    So this is not a third `Status`. There is no outcome to record: the run halts, the fault is
    fixed, and `evo run --resume` picks up where it stopped. That is what the two `Status` outcomes
    are for — both are about the candidate, and this is not.
    """


class Status(str, Enum):
    """How an iteration ended. A `str` Enum so it serialises as itself into the ledger."""

    EVALUATED = "evaluated"      # it ran; there is a number
    REJECTED = "rejected"        # the gates said no, after every repair attempt


class GateResult(dict):
    """One gate's verdict. A dict so it serialises without ceremony.

    Built through `passed` or `failed` rather than directly, so there is no way to report a failure
    without a reason.
    """

    @property
    def ok(self) -> bool:
        return bool(self["ok"])


class Gates(dict):
    """Every gate that ran, and where it stopped."""

    @property
    def passed(self) -> bool:
        return bool(self["passed"])

    @property
    def stopped(self) -> GateResult | None:
        """The gate that failed, or None if they all passed."""
        for result in self["results"]:
            if not result["ok"]:
                return GateResult(result)
        return None

    @property
    def _built(self) -> GateResult | None:
        """The build rung that completed this candidate's build, when it rebuilt and that passed.

        A build that needs two modes runs as two rungs, `derive` then `index`, and only the second
        names a finished build.
        """
        for result in reversed(self["results"]):
            if result["gate"] == "build" and result["ok"] and result.get("stage") != "derive":
                return GateResult(result)
        return None

    @property
    def built(self) -> str | None:
        """What the build gate built, or None when this candidate built nothing.

        **The evaluation has to attach to this rather than to the experiment's build.** A candidate
        that rebuilds writes to its own id, and one that does not never reaches this gate — so the
        answer here is exactly "which index or tree did this candidate produce, if any".
        """
        return (self._built or {}).get("build_id")

    @property
    def built_at(self) -> str | None:
        """Where that build went, or None when this candidate built nothing.

        The directory rather than the id, because the manifest a proposer would read to see what its
        own build produced is a file in it, and the manifest is outside the workspace.
        """
        return (self._built or {}).get("out")

    @property
    def built_wall_s(self) -> float | None:
        """How long the build rung took, or None when this candidate built nothing.

        **A check on the cost, never the cost itself.** What a build cost is recorded by the script
        that runs it, so that a build nobody's gate ran is measured the same way; this is the ladder
        timing the same interval from the outside, and the two disagreeing means one of them is
        measuring something else. The sum over its rungs, for a build run in two.
        """
        if self._built is None:
            return None
        return round(sum(result.get("wall_s") or 0.0 for result in self["results"]
                         if result["gate"] == "build" and result["ok"]), 2)


def passed(gate: str, wall_s: float = 0.0, **extra: Any) -> GateResult:
    return GateResult({"gate": gate, "ok": True, "reason": "",
                       "wall_s": round(wall_s, 2), **extra})


def failed(gate: str, reason: str, wall_s: float = 0.0, **extra: Any) -> GateResult:
    """`reason` is positional, so it cannot be omitted. It goes verbatim to the proposer."""
    return GateResult({"gate": gate, "ok": False, "reason": reason,
                       "wall_s": round(wall_s, 2), **extra})


def timed(function: Callable[[], GateResult]) -> GateResult:
    """Run a gate and stamp how long it took, so the ladder's real costs stay on record.

    The ordering of the ladder is an argument about relative cost, and these are the numbers that
    make it checkable rather than assumed.
    """
    started = time.time()
    result = function()
    result["wall_s"] = round(time.time() - started, 2)
    return result
