"""Which train questions this iteration's candidates are proposed against.

A train split asked for 0 is used whole, every iteration. A split asked for N contributes N of its
question ids, drawn fresh each iteration, so the accuracy the proposer optimises is a sample and a
candidate that only memorised the last one does not keep it.

**Deterministic from (seed, iteration, split).** A resumed run draws the batch it would have drawn,
and two runs of the same experiment are comparable question by question rather than only in
aggregate. The seed is the experiment's; the iteration is what makes consecutive batches differ; the
split keeps two splits from drawing the same permutation.

**One batch per iteration, not one per candidate.** Two candidates of the same iteration are being
compared, and two different question sets is not a comparison.

Nothing here reads a question's text, its answer or any label of it — only its id.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

__all__ = ["Sizes", "Batch", "sample_train_batch"]


@dataclass(frozen=True)
class Sizes:
    """How many questions an iteration draws from each train split.

    **Keyed by split name, and the names are the experiment's.** A split asking for 0 contributes the
    whole of itself; a split not named here is not drawn from at all.
    """

    per_split: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_manifest(cls, block: dict) -> "Sizes":
        """A recorded `train` block, `{split: count}`.

        Anything else raises: a manifest whose block is not that shape is one nobody can say what
        was drawn from, and guessing would resume a run under a batch it never used.
        """
        if not isinstance(block, dict):
            raise ValueError(f"the manifest's `train` block is {type(block).__name__}, not a mapping")
        unknown = [k for k, v in block.items() if isinstance(v, bool) or not isinstance(v, int)]
        if unknown:
            raise ValueError(
                f"the manifest's `train` block is not the {{split: count}} form: "
                f"{', '.join(sorted(map(str, unknown)))} is not a count.")
        return cls(per_split={str(k): int(v) for k, v in block.items()})

    @classmethod
    def from_experiment(cls, experiment: dict) -> "Sizes":
        """The sizes the experiment's `roles.train` declares, resolved by `experiment.load`."""
        from evosearch import experiment as experiments

        sizes = experiments.train_sizes(experiment)
        for name, value in sizes.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"roles.train.{name} is {value!r}; it has to be a whole number")
            if value < 0:
                raise ValueError(f"roles.train.{name} is {value}; 0 means the whole split and there "
                                 f"is nothing below that")
        return cls(per_split=dict(sizes))

    def __bool__(self) -> bool:
        """Whether anything is sampled at all."""
        return any(self.per_split.values())

    def record(self) -> dict:
        """What the manifest carries, so a run can say what it actually drew from."""
        return dict(self.per_split)


@dataclass(frozen=True)
class Batch:
    """One iteration's train questions, and which split each came from."""

    iteration: int
    seed: int
    drawn: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def ids(self) -> tuple[str, ...]:
        """Every question drawn, every split together."""
        return tuple(qid for split in self.drawn for qid in self.drawn[split])

    def of(self, split: str) -> tuple[str, ...]:
        """What this batch drew from one split, or nothing if it drew nothing from it."""
        return tuple(self.drawn.get(split) or ())

    def __len__(self) -> int:
        return len(self.ids)

    def record(self) -> dict:
        """The batch as the run stores it, so which questions an iteration drew stays readable."""
        return {"iteration": self.iteration, "seed": self.seed,
                "drawn": {split: list(ids) for split, ids in self.drawn.items()}}


def sample_train_batch(pools: dict[str, tuple[str, ...]], sizes: dict[str, int],
                       iteration: int, seed: int) -> Batch:
    """The whole batch for one iteration, one entry per train split that draws anything.

    `pools` maps each train split to its question ids. A size of 0 contributes nothing rather than
    raising: a split the experiment declares but does not draw from is a legitimate experiment.

    **A pool smaller than its size is drawn whole, and is not an error.** A small set is a legitimate
    thing to run against, and raising would mean the size had to be edited to match every set it might
    be pointed at. **Asking for questions from a pool that is not there raises**: that is an experiment
    describing a batch the run cannot draw.
    """
    drawn: dict[str, tuple[str, ...]] = {}
    for split, size in sizes.items():
        if not size:
            continue
        if split not in pools:
            raise ValueError(
                f"roles.train.{split} asks for {size} question(s) an iteration and this experiment "
                f"has no questions for splits.{split} to draw them from. Declare the split, or set "
                f"the size to 0.")
        drawn[split] = _shuffled(pools[split], iteration, seed, split)[:size]
    return Batch(iteration=iteration, seed=seed, drawn=drawn)


def _shuffled(ids: tuple[str, ...], iteration: int, seed: int, split: str) -> tuple[str, ...]:
    """The ids in an order that depends on (seed, iteration, split) and on nothing else that moves.

    Sorted first, so the seeded shuffle is the only thing deciding the order. Its own generator rather
    than `random.seed` or a shared one: a draw that depended on how many other draws had happened first
    would make a resumed run differ from an uninterrupted one, which is exactly what determinism is for.
    """
    order = sorted(ids)
    random.Random(f"{seed}:{iteration}:{split}").shuffle(order)
    return tuple(order)
