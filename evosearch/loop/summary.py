"""What a finished run did, read from everything it left behind.

`evo results` prints the ledger: one row per iteration, the declared objectives, and nothing else.
That is the right thing to keep small, and it is not enough to read a run by. This is the other half
— the questions asked once a run is over, each answered from a file the run already wrote:

    did it learn            accuracy per iteration, per split, against the seed
    what did it cost        what a candidate cost to build and to answer one question with, what
                            the batch took under this budget, and what the iteration itself took
    what did not run        every rejected iteration and the rung that stopped it
    what descended from what the lineage, and which candidates a frontier kept
    what the repertoire did which skills appeared, survived, were rewritten or dropped

**Nothing here is recomputed that the run recorded.** Skill transitions, per-split accuracies and
per-split activations are all on the ledger row because the loop knew them exactly at the time;
working them out again from bodies or from rows would be reconstructing something that was never in
doubt, and reconstruction is where a summary starts disagreeing with the run.

**It reads, and never writes.** A summary that edited a run would make the run a function of how
often it had been looked at.

**And it names no winner.** The frontier is a ranking on the validation splits, so the held-out
column reads `test.jsonl`: it says "not measured" until `evo select` has chosen the compiled version
on the validation split and scored it on the test splits, and says what that found afterwards.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evosearch.loop import frontier as front
from evosearch.loop import skills as skill_set

__all__ = ["summarise", "render", "learning", "cost", "refusals", "lineage", "repertoire"]


def summarise(run_dir: Path | str) -> dict:
    """Everything below, over one run directory."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    rows = _ledger(run_dir)
    objectives = manifest.get("objectives", [])

    return {
        "run": _design(run_dir, manifest, rows),
        "learning": learning(rows),
        "cost": cost(rows),
        "refusals": refusals(run_dir, rows),
        "lineage": lineage(rows, objectives),
        "repertoire": repertoire(run_dir, rows),
        "held_out": _held_out(run_dir),
    }


def _ledger(run_dir: Path) -> list[dict]:
    path = run_dir / "ledger.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _design(run_dir: Path, manifest: dict, rows: list[dict]) -> dict:
    """What the run was, as its manifest recorded it at the moment it began."""
    return {
        "run_id": run_dir.name,
        "experiment": manifest.get("experiment"),
        "representation": manifest.get("representation"),
        "build_id": manifest.get("build_id"),
        # What the run started from, so a summary of one beginning from several names all of them.
        "seeds": manifest.get("seeds") or [],
        "splits": manifest.get("splits") or {},
        "train": manifest.get("train") or {},
        "validation_splits": list(_validation_splits(manifest)),
        "seed": (manifest.get("agent") or {}).get("seed"),
        "model": (manifest.get("agent") or {}).get("model"),
        "commit": manifest.get("git_commit"),
        "iterations_declared": (manifest.get("loop") or {}).get("iterations"),
        "iterations_recorded": len(rows),
        "evaluated": sum(1 for r in rows if r.get("status") == "evaluated"),
    }


# ── did it learn ──────────────────────────────────────────────────────────────

#: The two numbers a run always has, in the order the curve prints them. `quality` is what selects —
#: the mean of the validation splits — and the per-split columns follow, read off the rows by
#: `scored_splits` and reported apart rather than summed.
HEADLINE = ("quality", "accuracy")


def scored_splits(rows: list[dict]) -> tuple[str, ...]:
    """Which splits these rows were scored on, in first-seen order."""
    found: dict[str, None] = {}
    for row in rows:
        for key in (row.get("metrics") or {}):
            if key.endswith("_accuracy") and not key.endswith("_whole_split"):
                found.setdefault(key[:-len("_accuracy")], None)
    return tuple(found)


def _validation_splits(manifest: dict) -> tuple[str, ...]:
    """Which splits this run validated on, from the roles it recorded. Raises if it recorded none."""
    from evosearch import experiment as experiments

    roles = experiments.roles_of(manifest)["_roles"]
    return tuple(str(name) for name in roles[experiments.VALIDATION])


def learning(rows: list[dict]) -> dict:
    """Accuracy per iteration and per split, and how far each ended from the seed.

    **The delta is against iteration 0**, which is the only candidate every other one is comparable
    to: a run's seed is measured once and every candidate after it is read against that number.
    """
    scored = scored_splits(rows)
    tracked = (*HEADLINE, *scored)
    curve, seed = [], None
    for row in rows:
        if row.get("status") != "evaluated":
            continue
        metrics = row.get("metrics") or {}
        point = {"iter": row.get("iter"), "candidate": row.get("candidate"),
                 "accuracy": metrics.get("accuracy"), "quality": metrics.get("quality"),
                 **{split: metrics.get(f"{split}_accuracy") for split in scored}}
        if seed is None:
            seed = point
        curve.append(point)

    return {"curve": curve,
            "seed": seed,
            "tracked": list(tracked),
            "best": {split: _best(curve, split) for split in tracked},
            "moved": {split: _moved(curve, seed, split) for split in tracked}}


def _best(curve: list[dict], split: str) -> dict | None:
    """The highest a split ever reached, and which candidate reached it. **Not a winner** — one
    split's best is one number out of several a candidate is read on."""
    scored = [point for point in curve if isinstance(point.get(split), (int, float))]
    if not scored:
        return None
    top = max(scored, key=lambda point: point[split])
    return {"candidate": top["candidate"], "value": top[split]}


def _moved(curve: list[dict], seed: dict | None, split: str) -> float | None:
    """How far the best got from the seed, or None where either end was not measured."""
    best = _best(curve, split)
    start = (seed or {}).get(split)
    if best is None or not isinstance(start, (int, float)):
        return None
    return round(best["value"] - start, 4)


# ── what it cost ──────────────────────────────────────────────────────────────

#: What a candidate is read on for cost: its substrate, paid once, and one question, paid every
#: time. Kept apart rather than summed, because which of them matters depends on how many questions
#: are ever asked.
#:
#: One question has two figures because the distribution is long-tailed. The mean carries the tail
#: and the median describes the ordinary question, and a candidate can move one without the other.
COST_AXES = ("build_wall_s", "question_wall_s_mean", "question_wall_s_median")

#: The same query work seen as a batch under a fixed hardware budget. Reported beside the axes above
#: rather than among them: it is what a deployment at this concurrency would take, which is the
#: amortization question and not a property of the candidate alone.
THROUGHPUT = ("query_batch_wall_s", "query_batch_cost")


def cost(rows: list[dict]) -> dict:
    """What a candidate costs, and what an iteration of the loop costs. They are different questions.

    A candidate's costs are building its substrate and answering one question with it.
    `query_batch_cost` is `query_batch_wall_s` over the questions asked.

    The iteration's `wall_s` is the proposer, the gates and the evaluation together — what a run
    actually takes, rather than the part of it any one stage is responsible for. It says how long a
    run takes to do, and nothing about the candidate.
    """
    per = [{"iter": row.get("iter"),
            "wall_s": row.get("wall_s"),
            "turns_mean": (row.get("metrics") or {}).get("turns_mean"),
            "tokens_mean": (row.get("metrics") or {}).get("tokens_mean"),
            "tool_tokens_mean": (row.get("metrics") or {}).get("tool_tokens_mean"),
            **{name: (row.get("metrics") or {}).get(name)
               for name in COST_AXES + THROUGHPUT},
            "attempts": row.get("attempts")}
           for row in rows]
    walls = [row.get("wall_s") for row in rows if isinstance(row.get("wall_s"), (int, float))]
    return {
        "per_iteration": per,
        "wall_s_total": round(sum(walls), 1) if walls else 0.0,
        "wall_s_median": round(sorted(walls)[len(walls) // 2], 1) if walls else None,
        "attempts_total": sum(row.get("attempts") or 0 for row in rows),
    }


# ── what did not run ──────────────────────────────────────────────────────────

def refusals(run_dir: Path | str, rows: list[dict]) -> dict:
    """Every iteration that produced no number, and the rung that stopped it.

    The reason is on the row; which rung it was comes from the gate record beside the run, which
    keeps every rung of every attempt rather than only the one that stopped the last.
    """
    run_dir = Path(run_dir)
    rejected = [{"iter": row.get("iter"), "candidate": row.get("candidate"),
                 "attempts": row.get("attempts"), "reason": row.get("gate_reason"),
                 "gate": _stopped_at(run_dir, row.get("iter"))}
                for row in rows if row.get("status") == "rejected"]

    by_gate: dict[str, int] = {}
    for entry in rejected:
        if entry["gate"]:
            by_gate[entry["gate"]] = by_gate.get(entry["gate"], 0) + 1
    return {"rejected": rejected, "by_gate": dict(sorted(by_gate.items())),
            "n_rejected": len(rejected)}


def _stopped_at(run_dir: Path, iteration: Any) -> str | None:
    """Which rung failed on the last attempt of one iteration, from the gate record."""
    if iteration is None:
        return None
    path = run_dir / "gates" / f"iter_{int(iteration):03d}.json"
    if not path.is_file():
        return None
    history = (json.loads(path.read_text()).get("history") or [])
    if not history:
        return None
    for result in history[-1].get("results") or []:
        if not result.get("ok"):
            return result.get("gate")
    return None


# ── what descended from what ──────────────────────────────────────────────────

def lineage(rows: list[dict], objectives: list[dict]) -> dict:
    """Parent to child, with the depth each candidate sits at and what a frontier kept.

    The frontier is recomputed here rather than read, because a candidate on it at iteration 3 may
    be dominated by iteration 8 and nothing stored could say so.
    """
    on_frontier = set(front.pareto(rows, objectives))
    parents = {row.get("candidate"): row.get("parent") for row in rows}

    entries = []
    for row in rows:
        candidate = row.get("candidate")
        entries.append({
            "candidate": candidate,
            "parent": row.get("parent"),
            "depth": _depth(candidate, parents),
            "status": row.get("status"),
            "on_frontier": candidate in on_frontier,
            "children": sum(1 for p in parents.values() if p == candidate),
        })
    return {"tree": entries,
            "on_frontier": sorted(on_frontier),
            "deepest": max((e["depth"] for e in entries), default=0),
            "axis_movement": front.axis_movement(rows, objectives)}


def _depth(candidate: str | None, parents: dict[str, str | None]) -> int:
    """How many steps from the seed. Terminates because a parent is always an earlier iteration."""
    depth, seen = 0, set()
    while candidate is not None and candidate not in seen:
        seen.add(candidate)
        candidate = parents.get(candidate)
        if candidate is not None:
            depth += 1
    return depth


# ── what the repertoire did ───────────────────────────────────────────────────

def repertoire(run_dir: Path | str, rows: list[dict]) -> dict:
    """Every skill the run invented, what happened to it, and how often it was used.

    Per iteration the transitions come off the ledger row, which the loop wrote when it knew them.
    Per skill, the life of it is assembled from those: where it appeared, where it was rewritten,
    where it was dropped, and whether it was still in the repertoire at the end.

    Activations are counted per split. **The validation count is the comparable one** — a drawn
    train batch rotates, so a skill used more often at one iteration may only have met more
    questions it suits.
    """
    run_dir = Path(run_dir)
    per_iteration, lives = [], {}

    for row in rows:
        candidate = row.get("candidate")
        moves = row.get("skills") or {}
        activated = row.get("skills_activated") or {}
        held = sorted(skill_set.effective(
            run_dir / "workspace" / "candidates" / str(candidate)))

        per_iteration.append({
            "iter": row.get("iter"), "candidate": candidate, "parent": row.get("parent"),
            "inherited": moves.get("inherited") or [],
            "added": moves.get("added") or [],
            "modified": moves.get("modified") or [],
            "dropped": moves.get("dropped") or [],
            # The row's, never recounted from the snapshot. Two answers to one question is how a
            # summary starts disagreeing with the run it is describing; a row without the count
            # gives None rather than a number arrived at another way.
            "n_skills": moves.get("n_skills"),
            "holds": held,
            "body_tokens": moves.get("body_tokens"),
            "activated": activated,
        })

        for name in held:
            life = lives.setdefault(name, {"name": name, "origin": candidate, "present_in": [],
                                           "rewritten_in": [], "dropped_in": [],
                                           "activations": {}})
            life["present_in"].append(candidate)
        for name in moves.get("modified") or []:
            lives.get(name, {}).setdefault("rewritten_in", []).append(candidate)
        for name in moves.get("dropped") or []:
            lives.setdefault(name, {"name": name, "origin": None, "present_in": [],
                                    "rewritten_in": [], "dropped_in": [],
                                    "activations": {}})["dropped_in"].append(candidate)
        for split, counts in activated.items():
            for name, n in counts.items():
                life = lives.setdefault(name, {"name": name, "origin": None, "present_in": [],
                                               "rewritten_in": [], "dropped_in": [],
                                               "activations": {}})
                life["activations"][split] = life["activations"].get(split, 0) + n

    last = rows[-1]["candidate"] if rows else None
    for life in lives.values():
        life["survived"] = last in life["present_in"]

    return {"per_iteration": per_iteration,
            "skills": dict(sorted(lives.items())),
            "invented": sorted(n for n, life in lives.items() if life["present_in"]),
            "n_at_the_end": len(per_iteration[-1]["inherited"] +
                                per_iteration[-1]["added"] +
                                per_iteration[-1]["modified"]) if per_iteration else 0}


def _held_out(run_dir: Path) -> dict:
    """What the test splits scored, from `test.jsonl` as `evo select` writes it, or that nothing
    has been scored there yet.

    Reported either way. A summary that simply left the line out when nothing was measured would let
    the validation frontier read as the result.
    """
    path = Path(run_dir) / "test.jsonl"
    if not path.is_file():
        return {"measured": False, "rows": []}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {"measured": bool(rows), "rows": rows}


# ── reading it ────────────────────────────────────────────────────────────────

def render(record: dict) -> str:
    """The summary as a page of text. Plain, and in the order the questions get asked."""
    run, out = record["run"], []

    out += [f"{run['experiment']}   run {run['run_id']}   commit {str(run['commit'] or '')[:7]}",
            *([f"  representation  {run['representation']}   build {run['build_id']}"]
              if not run.get("seeds") else
              [f"  seed            {s['substrate']}: {s['representation']} on {s['build_id']}"
               for s in run["seeds"]]),
            f"  agent seed      {run['seed']}",
            "  train batch     " + (", ".join(f"{n} from {s}" for s, n in
                                            (run.get("train") or {}).items() if n)
                                  or "the whole train split") + " per iteration",
            f"  iterations      {run['evaluated']} evaluated of {run['iterations_recorded']} "
            f"recorded, {run['iterations_declared']} asked for", ""]

    tracked = tuple(record["learning"].get("tracked") or HEADLINE)
    out += ["the learning curve", _curve_header(tracked)]
    for point in record["learning"]["curve"]:
        out.append(_curve_row(point, tracked))
    out.append("")
    for split, moved in record["learning"]["moved"].items():
        best = record["learning"]["best"].get(split)
        if best is not None:
            out.append(f"  {split:<12} best {best['value']:<8} ({best['candidate']})"
                       f"   {_signed(moved)} from the seed")
    out.append("")

    money = record["cost"]
    out += ["what it cost",
            f"  the run took {_hours(money['wall_s_total'])} in all, median "
            f"{_hours(money['wall_s_median'])} an iteration, "
            f"{money['attempts_total']} proposer attempt(s)", ""]
    out += _cost_table(money["per_iteration"])

    refused = record["refusals"]
    out.append(f"what did not run  ({refused['n_rejected']} of "
               f"{run['iterations_recorded']} iterations)")
    if refused["by_gate"]:
        out.append("  stopped at:  " + ", ".join(f"{gate} ×{n}"
                                                 for gate, n in refused["by_gate"].items()))
    for entry in refused["rejected"]:
        out.append(f"  iter {entry['iter']:<4} {entry['gate'] or '—':<10} "
                   f"{str(entry['reason'] or '')[:90]}")
    out.append("")

    tree = record["lineage"]
    out += [f"lineage   deepest {tree['deepest']}, {len(tree['on_frontier'])} on the val frontier"]
    for entry in tree["tree"]:
        marks = "  frontier" if entry["on_frontier"] else ""
        out.append(f"  {'  ' * entry['depth']}{entry['candidate']}"
                   f"  <- {entry['parent'] or 'the seed'}{marks}")
    out.append("")
    for name, movement in tree["axis_movement"].items():
        if not movement["moved"]:
            out.append(f"  {name} never moved — a column, not an objective")
    out.append("")

    skills = record["repertoire"]
    if skills["skills"]:
        out += [f"skills   {len(skills['invented'])} ever in the repertoire, "
                f"{skills['n_at_the_end']} at the end",
                f"  {'iter':>4}  {'declared / inherited':<46}{'activated (val)':<24}tokens"]
        validation = set(run["validation_splits"])
        for entry in skills["per_iteration"]:
            moves = ", ".join(
                [f"+{n}" for n in entry["added"]] + [f"~{n}" for n in entry["modified"]] +
                [f"-{n}" for n in entry["dropped"]] + entry["inherited"]) or "—"
            counted: dict[str, int] = {}
            for split, per_skill in (entry["activated"] or {}).items():
                if split in validation:
                    for skill, count in (per_skill or {}).items():
                        counted[skill] = counted.get(skill, 0) + count
            val = ", ".join(f"{n} {c}" for n, c in counted.items()) or "—"
            out.append(f"  {entry['iter']:>4}  {moves[:44]:<46}{val[:22]:<24}"
                       f"{_number(entry['body_tokens'])}")
        out.append("")
        for name, life in skills["skills"].items():
            out.append(f"  {name:<24} from {life['origin'] or '?'}, "
                       f"in {len(life['present_in'])} candidate(s), "
                       f"{'survived' if life['survived'] else 'dropped'}"
                       f"   activations {life['activations'] or '{}'}")
        out.append("")

    held = record["held_out"]
    if not held["measured"]:
        out.append("on the held-out sets: not measured. `evo select --run <id>`")
    else:
        out.append("on the held-out sets")
        for row in held["rows"]:
            numbers = "  ".join(f"{k} {v}" for k, v in sorted((row.get("metrics") or {}).items())
                                if k.endswith("accuracy"))
            out.append(f"  {row['candidate']:<12}{numbers}")
    return "\n".join(out)


def _cost_table(per: list[dict]) -> list[str]:
    """What each candidate cost, or nothing at all where no iteration measured it.

    A run whose rows carry neither cost prints no table rather than a column of dashes, which would
    read as candidates that were free.
    """
    measured = [row for row in per
                if any(isinstance(row.get(axis), (int, float)) for axis in COST_AXES)]
    if not measured:
        return []

    columns = COST_AXES + THROUGHPUT
    lines = [f"  {'iter':>4}" + "".join(f"{name:>22}" for name in columns)]
    for row in per:
        lines.append(f"  {row['iter']:>4}"
                     + "".join(f"{_number(row.get(name)):>22}" for name in columns))
    return lines + ["",
                    "  build is paid once and a question every time it is asked, so which matters "
                    "depends on how many are. The last two are the same query work as a batch under "
                    "this hardware budget rather than per question.", ""]


def _curve_header(tracked: tuple[str, ...]) -> str:
    return f"  {'iter':>4}" + "".join(f"{s.replace('_', ' '):>13}" for s in tracked)


def _curve_row(point: dict, tracked: tuple[str, ...]) -> str:
    return f"  {point['iter']:>4}" + "".join(f"{_number(point.get(split)):>13}"
                                             for split in tracked)


def _number(value: Any) -> str:
    return "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def _signed(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value:+.4f}"


def _hours(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)):
        return "—"
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"
