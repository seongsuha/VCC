"""What a build has already paid the model for.

A build whose `derive()` calls a model runs for hours, and without this a failure at hour ten would
throw all ten away. What is expensive is the answers, not the reading — the corpus takes a minute —
so the answers are what survive a restart.

**Keyed by the whole request, not by the thing being summarised.** The model, the kind of prompt,
the prompt and every option it was asked with, the system prompt among them: change any of them and
the cache misses, so a build resumed after its wording or settings changed re-asks.

Safe because the calls are deterministic — temperature 0 — so a reused answer is the answer that
would have come back.

**An answer is stored with what it cost**, so that resuming does not also forfeit the measurement.
Reusing an answer charges the meter what the call charged it the first time, so the build's tokens,
cost and model seconds stay the price of the calls that produced its records.

Two things a restart cannot recover, both facts about a run rather than about the representation:
how long the phase stood still, which depends on how the calls were batched, and what a failed
attempt cost, since only answers are kept.

A line stored with no cost — the call ran where nothing metered it — has none to charge, and
`reused_uncosted` counts those. A build that reused any of them is reporting less than it spent and
says so.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import NamedTuple

__all__ = ["Answers", "Paid", "FILENAME"]

FILENAME = "answers.jsonl"


class Paid(NamedTuple):
    """An answer, and what the call that produced it charged the meter."""

    answer: str
    cost: dict | None


class Answers:
    """The answers on disk, and the ones this run has added.

    Append-only, one JSON object per line, so a build killed mid-write loses at most the line it was
    writing. Nothing rewrites the file, so there is no state to corrupt.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._by_request: dict[str, Paid] = {}
        self._lock = threading.Lock()
        self.reused = 0
        #: Reused answers stored with no cost. Their price cannot be recovered.
        self.reused_uncosted = 0
        self._load()

    def _load(self) -> None:
        """Whatever a previous run of this build left. A malformed tail line is skipped rather than
        fatal: it is the line a kill interrupted, and the call it stands for is simply re-asked."""
        if not self.path.is_file():
            return
        for line in self.path.open():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            self._by_request[entry["key"]] = Paid(entry["answer"], entry.get("cost"))

    def get(self, request: dict) -> Paid | None:
        found = self._by_request.get(_key(request))
        if found is not None:
            self.reused += 1
            if found.cost is None:
                self.reused_uncosted += 1
        return found

    def put(self, request: dict, answer: str, cost: dict | None = None) -> None:
        """Written as it arrives, not at the end.

        The point of the file is to survive a build that did not finish, and a file written when the
        build finishes would be empty in exactly that case.
        """
        key = _key(request)
        with self._lock:
            self._by_request[key] = Paid(answer, cost)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "answer": answer, "cost": cost},
                                        ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._by_request)


def _key(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True, default=str).encode("utf-8")).hexdigest()
