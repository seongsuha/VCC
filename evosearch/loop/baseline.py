"""Reusing a measurement instead of paying for it again.

Iteration 0 is the seed harness, and it is what every candidate in a run is read against. It costs
what any other evaluation costs, and **re-running it gives a different number** — so two evolution
runs of one arm measured against two baselines are not comparable, however carefully everything else
was held fixed. A baseline is measured once and reused.

An experiment declares the baseline it freezes:

    baseline_from: <run_id>

and a run created from it starts at iteration 1 with that measurement already in its ledger, under a
manifest written fresh from the experiment file like any other run's. There is nothing to edit, so
there is nothing to forget.

**Everything that could make the two incomparable is refused before anything is spent**: a different
question set, a different build, a different arm, different agent settings, or a change to the
code the measurement depended on. None of these is a warning. A stale baseline produces a number
that looks exactly like a current one, and every candidate in the run is read against it.

A split that is only held out, scored by `evo select` and `evo test`, is not part of that
comparison. The loop never evaluates it, so iteration 0's number is the same whether or not a run
declares one, and a baseline from a run that declared none is reused the same way. A split that is
also trained or validated on stays in the comparison: it is part of what was measured.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from evosearch.experiment import TEST

__all__ = ["copy_baseline", "problems_with", "MEASURED_BY"]

#: The code a baseline's number depends on. A change to any of it means the measurement no longer
#: describes what the candidates will run against.
#:
#: Files *added* since do not count. Something that did not exist when the measurement was taken
#: cannot have changed it, and counting additions would make every baseline stale the first time
#: anything unrelated was written.
MEASURED_BY = ("evosearch/harness", "evosearch/ingest", "evosearch/corpus.py",
               "evosearch/eval", "evosearch/tools", "evosearch/representations")

#: What the design fields are called in a manifest. Compared field by field rather than as a whole,
#: because a manifest also carries when the run started and what it was called.
#: `train` is here because iteration 0's row is taken from the batch those sizes draw, so a baseline
#: measured under different ones is a different estimator from the rows it would be read against;
#: `split_sha256` because a set's name is not proof of its files, and `roles` because which splits
#: are averaged into `quality` is what its number means. A split that is only held out is left out
#: of all three, since the loop never evaluates it.
DESIGN = ("splits", "split_sha256", "roles", "build_id", "representation", "train")


def problems_with(experiment: dict, manifest: dict, runs: Path,
                  project: Path | None = None) -> list[str]:
    """Every reason this experiment cannot reuse the baseline it names. Empty when it can.

    `runs` is where runs live, because a baseline is a sibling of the run about to start; `project`
    is the git checkout, and is only used to ask what has changed since the measurement. They are
    the same tree in ordinary use and different ones in a test, which is why they are two arguments.

    Shared by `evo doctor` and by the run itself, so the two cannot disagree about whether a baseline
    is usable — a check that answers differently depending on which command asked is worse than no
    check.
    """
    named = experiment.get("baseline_from")
    if not named:
        return []

    source = Path(runs) / str(named)
    try:
        _measured_row(source)                  # raises unless there is a measurement to reuse
        recorded = json.loads((source / "manifest.json").read_text())
    except (OSError, ValueError) as refusal:
        return [str(refusal)]

    return [reason for reason in (
        _same_design(source, recorded, experiment, manifest),
        _code_unmoved(recorded.get("git_commit"), manifest.get("git_commit"), project),
    ) if reason]


def copy_baseline(experiment: dict, run_dir: Path, manifest: dict,
                  train_side: Callable[[dict], dict], project: Path | None = None) -> dict:
    """Put the named run's iteration 0 into `run_dir`, and return the manifest to write.

    The baseline is looked for beside `run_dir`, since that is where runs live. Raises on anything
    `problems_with` would report, so a run cannot start on a baseline `evo doctor` would refuse.
    `train_side` takes the copied row and returns the train-side figures this run's objectives ask
    for; they are added to the row before it is written.
    """
    run_dir = Path(run_dir)
    reasons = problems_with(experiment, manifest, run_dir.parent, project)
    if reasons:
        raise ValueError("\n".join(reasons))

    source = run_dir.parent / str(experiment["baseline_from"])
    row = _measured_row(source)
    recorded = json.loads((source / "manifest.json").read_text())
    _copy_measurement(source, run_dir, row, train_side)

    # `baseline_git_commit` beside `git_commit`, so the run says both what iteration 0 was measured
    # on and what everything after it runs on.
    return {**manifest,
            "baseline_from": source.name,
            "baseline_git_commit": recorded.get("git_commit"),
            "baseline_metrics": row.get("metrics", {})}


# ── what is checked ───────────────────────────────────────────────────────────

def _measured_row(source: Path) -> dict:
    """The named run's iteration-0 row. Raises unless it is a measurement that was actually taken."""
    if not (source / "manifest.json").is_file():
        raise ValueError(f"`baseline_from` names {source.name!r}, and there is no run at {source}.")

    ledger = source / "ledger.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()] \
        if ledger.is_file() else []
    zero = next((r for r in rows if r.get("iter") == 0), None)
    if zero is None:
        raise ValueError(f"{ledger} holds no iteration 0, so there is no baseline in it to reuse.")
    if zero.get("status") != "evaluated":
        raise ValueError(
            f"{source.name}'s iteration 0 is {zero.get('status')!r} rather than evaluated "
            f"({zero.get('gate_reason')}), so there is no measurement to reuse.")
    return zero


def _same_design(source: Path, recorded: dict, experiment: dict, manifest: dict) -> str | None:
    """Whether the baseline was measured under the design this run will use."""
    before, now = _measured_design(recorded), _measured_design(manifest)
    differences = [f"    {field:14} baseline {before[field]!r}, this run {now[field]!r}"
                   for field in DESIGN if before[field] != now[field]]

    # The settings the experiment file declares for the solver and the judge, models included.
    for block in ("agent", "judge"):
        declared = dict(experiment.get(block) or {})
        measured = {k: v for k, v in (recorded.get(block) or {}).items() if k in declared}
        if declared != measured:
            differences.append(f"    {block:14} baseline {measured!r}, this run {declared!r}")

    if not differences:
        return None
    return (f"{source.name} was measured under a different design, so its number is not one this "
            f"run's candidates can be read against:\n" + "\n".join(differences) +
            f"\n    Point `baseline_from` at a run that matches, or take a new baseline with "
            f"`--iterations 0`.")


def _measured_design(manifest: dict) -> dict:
    """The manifest's `DESIGN` fields, without the splits that are only held out."""
    roles = dict(manifest.get("roles") or {})
    loop_splits = {split for role, names in roles.items() if role != TEST for split in names or ()}
    held_out = set(roles.pop(TEST, None) or ()) - loop_splits
    design = {field: manifest.get(field) for field in DESIGN}
    if manifest.get("roles") is not None:
        design["roles"] = roles
    for field in ("splits", "split_sha256"):
        if isinstance(design[field], dict):
            design[field] = {name: value for name, value in design[field].items()
                             if name not in held_out}
    return design


def _code_unmoved(baseline_commit: str | None, head: str | None,
                  project: Path | None = None) -> str | None:
    """Whether the code the measurement depended on has changed since it was taken."""
    if not baseline_commit or not head or baseline_commit == head:
        return None

    from evosearch.loop.workspace import PROJECT

    result = subprocess.run(
        ["git", "diff", "--name-status", baseline_commit, head, "--", *MEASURED_BY],
        cwd=project or PROJECT, capture_output=True, text=True)
    if result.returncode != 0:
        return (f"cannot compare the baseline's commit {baseline_commit[:12]} with {head[:12]}: "
                f"{result.stderr.strip()}. Without that there is no way to say whether the baseline "
                f"still describes what the candidates will run against.")

    moved = sorted(line.split("\t", 1)[1] for line in result.stdout.splitlines()
                   if line and not line.startswith("A"))
    if not moved:
        return None
    return (f"the baseline was measured at {baseline_commit[:12]} and {len(moved)} file(s) it "
            f"depends on have changed since:\n" +
            "\n".join(f"    {name}" for name in moved[:10]) +
            (f"\n    … and {len(moved) - 10} more" if len(moved) > 10 else "") +
            f"\n    The measurement no longer describes what the candidates will run against, so it "
            f"has to be taken again with `--iterations 0`.")


# ── what is copied ────────────────────────────────────────────────────────────

#: What iteration 0 is, on disk. `eval/iter_000/` is the whole evaluation and is outside the
#: workspace; the copy under `workspace/` is its train rows, which is what the proposer reads.
#: Both travel, because a run that held one without the other would be missing either its own record
#: or the proposer's.
MEASUREMENT = ("eval/iter_000", "workspace/candidates/iter_000")


def _copy_measurement(source: Path, run_dir: Path, row: dict,
                      train_side: Callable[[dict], dict]) -> None:
    """The measurement, and nothing else: the row and its results.

    The results are copied rather than pointed at, so a run holds its own iteration 0 and does not
    stop making sense when the baseline directory is moved or deleted.
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    for relative in MEASUREMENT:
        results = source / relative
        if not results.is_dir():
            continue
        target = run_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(results, target)

    row = {**row, "per_question": _repointed(row.get("per_question"), source, run_dir)}
    row["metrics"] = {**(row.get("metrics") or {}), **train_side(row)}
    (run_dir / "ledger.jsonl").write_text(json.dumps(row) + "\n")



def _repointed(per_question: str | None, source: Path, run_dir: Path) -> str | None:
    """The results path as it is in this run, or unchanged when it pointed somewhere else."""
    if not per_question:
        return per_question
    try:
        inside = Path(per_question).resolve().relative_to(source.resolve())
    except ValueError:
        return per_question
    return str(run_dir.resolve() / inside)
