"""What a run is configured by, once it has started.

**A run is one experiment.** Its manifest records the whole design at the moment it began, and a
resumed run is configured by that rather than by the experiment file as it stands today. A run whose
objectives, question sets or batch size changed partway through is two experiments sharing one
ledger, and the frontier compares their candidates as though they were one.

This is the reasoning that already governs the commit a workspace is rebuilt from, applied to
everything else the file declares. It also means an edit made to set up the next run cannot reach
one already going, which is a foot-gun with no upside.

Two things are read fresh instead, and both are deliberate:

    the skill    so a correction to the proposer's prompt reaches a run already under way
    the code     the loop and the evaluation import whatever is installed, and each row says which

Anything else changes only through an explicit flag, and a flag writes down what it changed — a run
that cannot say what it was configured by cannot be compared with another.
"""

from __future__ import annotations

import time
from typing import Any

from evosearch import experiment as experiments

__all__ = ["in_force", "differences", "record_override",
           "DECIDED_BY_THE_MANIFEST", "READ_FRESH", "SET_BY_THE_RUN"]

#: What a resumed run takes from its manifest rather than from the experiment file.
DECIDED_BY_THE_MANIFEST = ("objectives", "representation", "build_id",
                           "train", "agent", "evaluation", "loop", "splits")

#: Declared in the experiment file, and deliberately read from it every time. The proposer's prompt
#: is the one thing worth correcting mid-run: frozen with the rest, a run could never be given a
#: fixed prompt without being started over.
READ_FRESH = {"loop": ("skill",)}

#: Recorded by the run as an override rather than taken from the file.
SET_BY_THE_RUN = {"loop": ("iterations",)}


def in_force(manifest: dict, experiment: dict) -> dict:
    """The experiment as the run started it, for a run that is being continued.

    Returns a new dictionary; the one passed in is left alone.

    **Splits are checked rather than substituted.** Every other setting can be taken from the
    manifest and applied, but a question set is a file: taking the name and resolving it again would
    mean reading whatever now sits under that name, which is not the same guarantee. So a file
    pointing at other sets stops the resume instead — see `_check_same_splits`.
    """
    from evosearch.loop.sampling import Sizes

    settled = dict(experiment)
    for name in DECIDED_BY_THE_MANIFEST:
        if name != "splits" and name in manifest:
            settled[name] = _merged(name, manifest[name], experiment.get(name))

    # The batch sizes the run actually drew with.
    if "train" in manifest:
        roles = {role: value for role, value in (settled.get("_roles") or {}).items()}
        roles[experiments.TRAIN] = Sizes.from_manifest(manifest["train"]).per_split
        settled["_roles"] = roles
    _check_same_splits(manifest, experiment)
    return settled


def _check_same_splits(manifest: dict, experiment: dict) -> None:
    """Raise unless the file still names the sets, the files and the roles this run started on.

    A resumed run must evaluate what it has been evaluating: iteration 0's number came from those
    questions, under those roles, and every candidate after it is read against that. Comparing the
    earlier iterations with the later ones would otherwise be comparing two benchmarks. A manifest
    that recorded no checksums or no roles cannot be checked, and is refused before anything runs.
    """
    missing = [field for field in ("splits", "split_sha256", "roles") if field not in manifest]
    if missing:
        raise ValueError(
            f"this run's manifest records no {', '.join(missing)}, so whether the file still names "
            f"the questions and roles it started on cannot be checked. Start a new run.")
    now = {"splits": _declared("splits", experiment),
           "split_sha256": {name: dict(experiment[f"_{name}"].sha256)
                            for name in experiments.declared(experiment)},
           "roles": {role: list(experiments.splits_for(experiment, role))
                     for role in experiments.ROLES}}
    moved = [f"    {field}.{name}: the run used {manifest[field].get(name)!r}, "
             f"the file now gives {now[field].get(name)!r}"
             for field in now for name in sorted(set(manifest[field]) | set(now[field]))
             if manifest[field].get(name) != now[field].get(name)]
    if moved:
        raise ValueError(
            "this run cannot be resumed against different question sets or roles:\n" +
            "\n".join(moved) + "\n    Iteration 0's number came from the sets it started on and "
            "every candidate is read against it. Restore the file, or start a new run.")


def _merged(name: str, from_manifest: Any, from_file: Any) -> Any:
    """One setting as the run started it.

    Blocks are merged key by key rather than replaced, because a manifest records values the file
    never declared — the model the services were serving, the iteration count the run was given —
    and those belong to the run rather than to its design.
    """
    if not isinstance(from_manifest, dict) or not isinstance(from_file, dict):
        return from_manifest
    kept = {k: v for k, v in from_file.items() if k in READ_FRESH.get(name, ())}
    return {**from_manifest, **kept}


def differences(manifest: dict, experiment: dict) -> list[str]:
    """Every setting the experiment file now disagrees with the manifest about.

    Reported, never refused: editing the file to set up the next run while one is still going is
    ordinary. What is not ordinary is that being invisible.
    """
    found: list[str] = []
    for name in DECIDED_BY_THE_MANIFEST:
        was, now = manifest.get(name), _declared(name, experiment)
        if was is None or now is None:
            continue
        if isinstance(was, dict) and isinstance(now, dict):
            # Over the file's keys rather than the manifest's. A manifest records a whole block
            # with every default filled in, so comparing the other way round would report a
            # disagreement for every setting the file simply does not mention.
            found += [f"{name}.{key}: the manifest says {was.get(key)!r}, the file says {value!r}"
                      for key, value in sorted(now.items())
                      if key not in _ignored(name) and was.get(key) != value]
        elif was != now:
            found.append(f"{name}: the manifest says {was!r}, the file says {now!r}")
    return found


def _ignored(name: str) -> tuple[str, ...]:
    """Keys of one block that cannot disagree — either the run set them, or it re-reads them."""
    return SET_BY_THE_RUN.get(name, ()) + READ_FRESH.get(name, ())


def _declared(name: str, experiment: dict) -> Any:
    """What the experiment file says, in the shape the manifest records it.

    Two blocks are not recorded as written, and comparing either as written reports a disagreement
    on a file nobody edited. Splits are named in the file and resolved by the loader, so the
    manifest holds the set names. Train sizes are declared per role and recorded per split.
    """
    if name == "splits":
        return {split: getattr(experiment.get(f"_{split}"), "name", None)
                for split in experiments.declared(experiment)}
    if name == "train":
        from evosearch.loop.sampling import Sizes

        return Sizes.from_experiment(experiment).record()
    return experiment.get(name)


def record_override(manifest: dict, setting: str, was: Any, now: Any) -> dict:
    """Write down a deliberate change, so the record says what the run actually used.

    Appended rather than replaced: a run carried further twice has been carried further twice, and a
    record that kept only the last one would say it happened once.
    """
    manifest.setdefault("overrides", []).append({
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "setting": setting, "was": was, "now": now})
    return manifest
