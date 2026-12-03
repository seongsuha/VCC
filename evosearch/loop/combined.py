"""Several splits, one evaluation job.

A candidate is scored on every split it is trained or validated on, and the splits are *labels*,
not jobs. Submitting one shard array per split would multiply the SLURM traffic and the queue waits
to produce numbers that one array already produces.

So the loop writes one questions file holding every split, remembers which id came from which split,
runs the ordinary evaluation over it, and takes `val.json`'s rows back apart by id afterwards. Split
identity never leaves the loop, so nothing has to be threaded through the evaluation runner, the
shard array or the search index.

    combined = build(experiment, batch, out)     # one file, and the map
    result   = evaluate(questions=combined.path, ...)
    rows     = combined.split(val_rows)          # {split name: [...]}

    the train splits       →  what the proposer is shown
    the validation splits  →  the quality number that selects

**A row whose id is in no split raises.** Silently dropping it would move an accuracy without
anything saying so, and the id could only have come from a stale file or a mismatched key.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evosearch import experiment as experiments
from evosearch.loop.sampling import Batch

__all__ = ["Combined", "build", "train_questions", "proposer_view", "scores", "macro",
           "train_side", "narrowed"]


@dataclass(frozen=True)
class Combined:
    """One evaluation set, and which split each question came from.

    `splits` is the group this was built over, carried rather than assumed: the loop builds over the
    splits it evaluates and `evo test` over the test splits, and a result taken apart under the wrong
    group would report empty splits that were never asked for.
    """

    path: Path
    of_split: dict[str, str]
    splits: tuple[str, ...] = ()
    #: Which of `splits` are drawn per iteration. Carried rather than recognised by name: only the
    #: experiment knows which of its splits is a train one, and a view that guessed would narrow the
    #: wrong ones.
    train_splits: tuple[str, ...] = ()

    #: Which train questions this view scores, when it scores fewer than were asked. `None` means all
    #: of them, which is every iteration but the seed's — see `narrowed`.
    drawn: frozenset[str] | None = None
    #: Which train splits `drawn` was drawn from. A train split asked for 0 is not among them and is
    #: scored whole.
    sampled: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.of_split)

    def ids(self, split: str) -> list[str]:
        """Which questions came from one split, and are scored by this view."""
        return [qid for qid, name in self.of_split.items()
                if name == split and (self.drawn is None or name not in self.sampled
                                      or qid in self.drawn)]

    def counts(self) -> dict[str, int]:
        """How many questions each split contributed, including the ones that contributed none."""
        return {split: len(self.ids(split)) for split in self.splits}

    def split(self, rows: list[dict]) -> dict[str, list[dict]]:
        """The rows, back apart by split. **An id in no split raises.**

        A train row outside `drawn` is dropped rather than refused: it was asked and answered, and
        this view is what says it is not scored.
        """
        apart: dict[str, list[dict]] = {split: [] for split in self.splits}
        for row in rows:
            question_id = str(row.get("id", ""))
            split = self.of_split.get(question_id)
            if split is None:
                raise KeyError(
                    f"scored question {question_id!r} is in none of the splits this iteration "
                    f"evaluated. It could only come from a stale answers file or a key that does "
                    f"not match the questions, and dropping it would move an accuracy silently.")
            if (self.drawn is not None and split in self.sampled
                    and question_id not in self.drawn):
                continue
            apart[split].append(row)
        return apart


def build(experiment: dict, batch: Batch | None, out: Path | str,
          splits: tuple[str, ...] | None = None) -> Combined:
    """Write the file and return the map.

    The train sets contribute the iteration's sampled batch; the validation sets go in whole, the
    same every iteration, which is what makes two candidates' scores comparable at all.

    A `batch` of None means no sampling — the whole train split, which is what an experiment with
    no batch size runs.

    `splits` is which group to build over. `evo test` passes the held-out ones; everything in the
    loop takes the default, and a test split can therefore never reach an iteration by accident.
    """
    train = experiments.splits_for(experiment, experiments.TRAIN)
    if splits is None:
        splits = experiments.evaluated(experiment)
    # Only the splits the batch drew from are narrowed; a train split asked for 0 goes in whole.
    selected = {split: set(ids) for split, ids in batch.drawn.items()} if batch else {}

    questions: list[dict] = []
    of_split: dict[str, str] = {}

    for split in splits:
        resolved = experiment.get(f"_{split}")
        if resolved is None:
            continue
        wanted = selected.get(split)
        for question in json.loads(Path(resolved.questions).read_text()):
            question_id = str(question["id"])
            if wanted is not None and question_id not in wanted:
                continue
            if question_id in of_split:
                raise ValueError(
                    f"question {question_id!r} is in both splits.{of_split[question_id]} and "
                    f"splits.{split}. `experiment.load` refuses this; reaching here means the "
                    f"sets on disk changed under a resumed run.")
            of_split[question_id] = split
            questions.append(question)

    if not questions:
        raise ValueError(
            f"the combined questions file for {experiment.get('id')!r} would be empty. Either no "
            f"split resolved, or the train batch selected nothing that is in the train sets.")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(questions, indent=1) + "\n")
    return Combined(path=out, of_split=of_split, splits=tuple(splits),
                    train_splits=tuple(train))


def scores(apart: dict[str, list[dict]]) -> dict[str, float | None]:
    """How each split scored: its size and its accuracy over every question in it.

    An accuracy is None only for a split with no questions.
    """
    metrics: dict[str, float | None] = {}
    for split, rows in apart.items():
        metrics[f"{split}_n"] = len(rows)
        metrics[f"{split}_accuracy"] = round(
            sum(1 for r in rows if r["score"]["correct"]) / len(rows), 4
        ) if rows else None
    return metrics


def macro(scored: dict, splits: tuple[str, ...], name: str) -> dict[str, float]:
    """One number over a group of splits, as the mean of their accuracies.

    The mean rather than an accuracy over their questions pooled together, so no split is weighted by
    however many questions it happens to hold.

    Nothing at all when the evaluation did not ask every split in the group, because an experiment
    may declare fewer and a number over whichever of them was present would not mean what the same
    name means elsewhere.
    """
    if any(not scored.get(f"{split}_n") for split in splits):
        return {}

    accuracies = [scored[f"{split}_accuracy"] for split in splits]
    return {name: round(sum(accuracies) / len(accuracies), 4)}


def train_side(apart: dict[str, list[dict]], train_splits: tuple[str, ...],
               names: list[str]) -> dict[str, Any]:
    """Each of `names` taken over the train splits alone, as `train_<name>`.

    The train splits are what the proposer is shown, so what it is shown for an objective has to be
    measured on the questions it can see. Taken through `report.summarise`, so a train figure has the
    one definition its whole-batch figure has rather than a second one that happens to agree.
    """
    from evosearch.eval import report

    rows = [row for split in train_splits for row in apart.get(split, [])]
    if not rows:
        return {}
    summary = report.summarise(rows)
    return {f"train_{name}": summary.get(name) for name in names}


def narrowed(combined: Combined, batch: Batch | None) -> Combined:
    """The same evaluation, read as though only this batch's train questions had been asked.

    **What the seed's row is taken from.** Iteration 0 is evaluated on the whole train split, because
    it is measured once and reused and the fuller number costs nothing to keep. Every iteration after
    it is scored on a sampled batch, and a `train_quality` column whose first row is a different
    estimator from all the rest is a column the proposer cannot read a difference out of.

    The validation splits are untouched. They are the same questions every iteration, which is what
    makes two candidates comparable at all.
    """
    if batch is None:
        return combined
    return Combined(path=combined.path, of_split=combined.of_split, splits=combined.splits,
                    train_splits=combined.train_splits, drawn=frozenset(batch.ids),
                    sampled=tuple(batch.drawn))


def train_questions(combined: Combined, out: Path | str) -> Path:
    """Just the train questions, for the copy the proposer reads.

    The proposer is shown what it is being asked to improve. The validation sets share the
    evaluation job only because one job is cheaper than two — a proposer that read them would be
    reading the questions its candidate is ranked by. A split that is both train and validation is
    shown, since it is trained on.
    """
    wanted = {qid for split in combined.train_splits for qid in combined.ids(split)}
    questions = [q for q in json.loads(combined.path.read_text()) if str(q["id"]) in wanted]

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(questions, indent=1) + "\n")
    return out


def proposer_view(combined: Combined, results: Path | str, into: Path | str) -> Path:
    """The train splits' part of an evaluation's output, copied to where the proposer reads it.

    **The evaluation writes everything it produces outside the workspace**, because it produces it
    per question and for every split at once — the per-question results, one trajectory each, a
    turn log each, and a shard log naming every question it asked. Any of those inside the workspace
    puts the validation splits where the proposer can aim at them.

    What the proposer is meant to read is its own train results, and this is what puts them there:
    `val.json` holding the train rows, and one trajectory per train question. `feedback.md` names
    that path and SKILL.md says what the file is for.

    The summary is recomputed rather than copied across. Carried over, its totals would describe the
    whole evaluation while the rows beneath them were part of it, and a proposer reading an accuracy
    that does not match the rows under it is being told something false.
    """
    from evosearch.eval import report

    results, into = Path(results), Path(into)
    wanted = {qid for split in combined.train_splits for qid in combined.ids(split)}
    into.mkdir(parents=True, exist_ok=True)

    stored = json.loads((results / report.VAL_FILE).read_text())
    rows = [row for row in stored["rows"] if str(row.get("id", "")) in wanted]
    report.write_val(into, report.summarise(rows, n_total=len(wanted),
                                            harness=stored.get("harness"),
                                            shards_missing=stored.get("shards_missing")))

    trajectories = into / "trajectories"
    trajectories.mkdir(exist_ok=True)
    for row in rows:
        name = (row.get("trajectory") or "").rpartition("/")[2]
        source = results / "trajectories" / name
        if name and source.is_file():
            shutil.copy2(source, trajectories / name)
    return into / report.VAL_FILE
