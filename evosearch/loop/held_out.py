"""Choosing the compiled version, and scoring candidates against the held-out sets.

The loop never opens these splits. Their answers are kept out of the key it scores against, so no
path it takes can reach one however it is called, and this module loads them itself from the splits
it was asked for. A starting system can be scored before the loop measures it on the train split.

`select` chooses the compiled version: every candidate the run kept is scored on the experiment's
`validation` split, and the most accurate is scored on the test splits. `score` scores one named
candidate.

    evo select --run <run_id>
    evo test --run <run_id> --candidate iter_000 --name test_start

Every held-out split goes in one job, the way the loop puts its splits in one, and the rows come
back apart by split — so each split's number arrives from one array rather than one array each.

    runs/<run_id>/
      <name>.jsonl                one row per candidate scored, appended, never rewritten
      <name>/<candidate>/
        val.json                  the graded summary and every row, **without the answers**
        trajectories/             one per question

`val.json` is the name `report.write_val` gives it and is left alone; what is different here is what
is *not* in it. `summarise` is called without the key, so no expected answer is written beside any
row — the held-out answers are the one thing that must never become readable, and not passing them is
how that stays true rather than a rule someone has to remember.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from evosearch.eval import report
from evosearch import experiment as experiments
from evosearch.loop import combined as combined_set
from evosearch.loop import frontier
from evosearch.loop.evaluate import evaluate as evaluate_candidate
from evosearch.loop.run import LEDGER, _head, build_cost, inherited_build, read_ledger

__all__ = ["select", "score", "frontier_of", "held_out_key", "problems_with"]


def select(run_dir: Path | str, experiment: dict, *,
           evaluate: Callable[..., Any] | None = None) -> tuple[str, dict[str, dict]]:
    """The compiled version, and the validation metrics of every candidate it was chosen from.

    Every candidate on the run's frontier is scored on the experiment's `validation` split, under
    `val/`. The most accurate is chosen; on a tie, the one with fewer tokens per question, then fewer
    turns. It is then scored on the test splits, under `test/`.
    """
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    metrics = {candidate: score(run_dir, experiment, candidate, name="val",
                                question_set=experiment["_validation"],
                                evaluate=evaluate)["metrics"]
               for candidate in frontier_of(run_dir, manifest.get("objectives", []))}
    chosen = min(metrics, key=lambda candidate: (-metrics[candidate]["accuracy"],
                                                 metrics[candidate]["tokens_mean"],
                                                 metrics[candidate]["turns_mean"]))
    score(run_dir, experiment, chosen, name="test", evaluate=evaluate)
    return chosen, metrics


def problems_with(run_dir: Path, experiment: dict, candidate_id: str, *,
                  question_set: experiments.Split | None = None) -> list[str]:
    """Every reason this candidate cannot be scored on the held-out sets. Empty when it can."""
    problems = []
    test = experiments.splits_for(experiment, experiments.TEST)
    if question_set is None and not any(experiment.get(f"_{split}") for split in test):
        problems.append(
            f"{experiment.get('id')!r} declares no held-out split. Name one under "
            f"`roles.test`, and declare it under `splits:`.")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    problems += _changed_since_the_run(manifest, experiment)

    row = next((r for r in read_ledger(run_dir) if r.get("candidate") == candidate_id), None)
    if row is None:
        if _unmeasured_seed(manifest, candidate_id) is None:
            problems.append(f"{run_dir.name} has no {candidate_id!r} in its {LEDGER}")
    elif row.get("status") != "evaluated":
        problems.append(
            f"{candidate_id} is {row.get('status')!r} rather than evaluated "
            f"({row.get('gate_reason')}), so there is no candidate to score.")
    elif not row.get("seed") and not _source(run_dir, candidate_id).is_file():
        problems.append(f"no candidate file at {_source(run_dir, candidate_id)}")
    elif row.get("seed"):
        try:
            _seed_of(manifest, row)
        except ValueError as unmatched:
            problems.append(str(unmatched))
    return problems


def _changed_since_the_run(manifest: dict, experiment: dict) -> list[str]:
    """Every way the held-out sets the file names now differ from the ones the run declared.

    The experiment file is read again at scoring time, and a held-out number is a claim about the
    run; a test role or a set that moved since would put another benchmark's number under its name.
    """
    recorded = manifest.get("split_sha256")
    if recorded is None:
        return [f"the manifest of {manifest.get('run_id')!r} records no `split_sha256`, so the "
                f"held-out sets cannot be checked against the ones the run declared"]
    test = list(experiments.splits_for(experiment, experiments.TEST))
    declared = list((manifest.get("roles") or {}).get(experiments.TEST) or [])
    # A run that held nothing out never ran against a held-out set, so there is none that could have
    # moved since; the sets named now are recorded, with their checksums, on the row they score.
    if not declared:
        return []
    if test != declared:
        return [f"the run held out {declared or 'nothing'} and the experiment file now names "
                f"{test or 'nothing'} under `roles.test`"]
    problems = []
    for split in test:
        resolved = experiment.get(f"_{split}")
        if resolved is None:
            continue
        if (resolved.name != (manifest.get("splits") or {}).get(split)
                or resolved.sha256 != recorded.get(split)):
            problems.append(
                f"splits.{split} is {resolved.name!r} with {resolved.sha256}, and the run declared "
                f"{(manifest.get('splits') or {}).get(split)!r} with {recorded.get(split)}")
    return problems


def score(run_dir: Path | str, experiment: dict, candidate_id: str, *, name: str,
          question_set: experiments.Split | None = None,
          evaluate: Callable[..., Any] | None = None, judge_client: Any = None) -> dict:
    """Score one candidate on the held-out sets, and return the row that was appended.

    Raises on anything `problems_with` reports. Each candidate is attached to its recorded build.
    """
    run_dir = Path(run_dir)
    reasons = problems_with(run_dir, experiment, candidate_id, question_set=question_set)
    if reasons:
        raise ValueError("\n".join(reasons))

    # An explicitly selected set belongs to this evaluation, not to the search configuration.
    if question_set is not None:
        experiment = {**experiment, f"_{name}": question_set,
                      "_roles": {**experiment["_roles"], experiments.TEST: [name]}}

    evaluate = evaluate or evaluate_candidate
    manifest = json.loads((run_dir / "manifest.json").read_text())
    ledger = read_ledger(run_dir)
    out = run_dir / name / candidate_id

    # A starting system is evaluated the way the loop evaluated it: its own agent class, build and
    # representation, from the seed the run recorded. Passing no candidate would load the default
    # agent, which is a different system for any seed that names a class of its own.
    row = next((r for r in ledger if r.get("candidate") == candidate_id), None)
    seed = (_unmeasured_seed(manifest, candidate_id) if row is None else
            _seed_of(manifest, row) if row.get("seed") else None)
    if seed is not None:
        candidate, attached, representation = seed.agent_class, seed.build_id, seed.representation
        agent = {**(manifest.get("agent") or {}), "class": seed.agent_class}
    else:
        candidate = _source(run_dir, candidate_id)
        attached = inherited_build(ledger, candidate_id) or manifest.get("build_id")
        agent, representation = manifest.get("agent", {}), manifest.get("representation")

    combined = combined_set.build(experiment, None, out=run_dir / "sets" / f"{name}.json",
                                  splits=experiments.splits_for(experiment, experiments.TEST))
    result = evaluate(
        candidate=candidate, out=out, questions=combined.path, key=held_out_key(experiment),
        judge=experiment["_judge"], build_id=attached,
        harness=f"{name}/{candidate_id}", agent=agent,
        representation=representation, judge_client=judge_client,
        held_out=True,
        question_timeout_s=manifest["evaluation"]["question_timeout_s"])

    apart = combined.split(json.loads(Path(result.val_path).read_text())["rows"])
    row = {
        "candidate": candidate_id,
        "splits": {name: getattr(experiment.get(f"_{name}"), "name", None)
                   for name in experiments.splits_for(experiment, experiments.TEST)},
        "split_sha256": {name: dict(experiment[f"_{name}"].sha256)
                         for name in experiments.splits_for(experiment, experiments.TEST)},
        "metrics": {**dict(result.metrics), **_per_split(experiment, apart),
                    "build_wall_s": build_cost(attached)},
        "build_id": attached,
        "per_question": str(result.val_path),
        # The commit this scoring ran from, which is not the run's: code can change between the end
        # of a search and its held-out measurement, and the row has to say what produced it.
        "git_commit": _head(),
    }
    with (run_dir / f"{name}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def held_out_key(experiment: dict) -> dict[str, str]:
    """Every held-out answer, which `experiment._key` deliberately does not carry.

    Built here, at the point of use, rather than resolved with the rest. The loop is handed one key
    and that key has no held-out answer in it, so a scoring path can only reach these by asking.
    """
    key: dict[str, str] = {}
    for split in experiments.splits_for(experiment, experiments.TEST):
        resolved = experiment.get(f"_{split}")
        if resolved is not None:
            key.update(resolved.key)
    return key


def frontier_of(run_dir: Path | str, objectives: list[dict]) -> list[str]:
    """The candidates the run kept, its frontier, oldest first."""
    return frontier.pareto(read_ledger(Path(run_dir)), objectives)


def _unmeasured_seed(manifest: dict, candidate_id: str) -> experiments.Seed | None:
    """Return the starting system at this candidate's position, if it is a seed."""
    if not manifest.get("seeds"):
        return None
    return next((seed for number, seed in enumerate(experiments.seeds_of(manifest))
                 if candidate_id == f"iter_{number:03d}"), None)


def _seed_of(manifest: dict, row: dict) -> experiments.Seed:
    """The starting system a seed row was measured as, from the seeds the run recorded.

    Read from the manifest rather than the experiment file, because the manifest is what the run
    decided and a file edited since would describe a different system. Raises when the row names a
    substrate the run has no seed for: scoring it as something else would put another system's
    number under this one's name.
    """
    for seed in experiments.seeds_of(manifest):
        if seed.substrate == row.get("seed"):
            return seed
    raise ValueError(
        f"{row.get('candidate')} is the {row.get('seed')!r} starting system, but the run's manifest "
        f"records no seed of that name, so there is no class or build to score it as.")


def _source(run_dir: Path, candidate_id: str) -> Path:
    return run_dir / "workspace" / "candidates" / candidate_id / "candidate.py"


def _per_split(experiment: dict, apart: dict[str, list[dict]]) -> dict[str, float | None]:
    """How each held-out split scored, and `test_quality` over them.

    Each split's number stays beside the mean of them, because they are different claims about a
    candidate and one figure over them all would let a gain on either hide a loss on the other.

    The mean is taken the same way `quality` is on the validation splits, so what a run was selected
    on and what it is finally reported on are the same measurement over different questions.
    """
    scored = combined_set.scores(apart)
    return {**scored, **combined_set.macro(
        scored, experiments.splits_for(experiment, experiments.TEST), "test_quality")}
