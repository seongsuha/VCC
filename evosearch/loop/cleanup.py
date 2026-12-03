"""Removing one build execution's indices, when and only when it is safe to.

    evo cleanup --build <build_id>/<build_exec_id>            report what would be removed
    evo cleanup --build <build_id>/<build_exec_id> --delete   remove it

**Ownership is read from the index, never inferred from its name.** Every index a build writes
records its owner — build, execution and role — in its own mapping, so the indices of an execution
are exactly those whose record names it. An index with no such record, or one naming anything else,
is never touched.

**Use is looked for everywhere a reference could be.** An execution id is a timestamp and a random
suffix, so any file that mentions it is a file that may attach to it: an experiment's seed, a run's
manifest or ledger, another build's record, a config. Every checkout of the repository — the main
tree and each of its worktrees — is searched for it whole, apart from git's own directory and the
execution's own. A single mention anywhere refuses the deletion.

**Anything that cannot be established refuses.** An execution with no finished manifest may be a
build still running. An index with an alias may be read under another name. A search that fails
has found nothing either way. Each of these stops the deletion rather than being taken as clear.

Deleting writes the server's state for those indices to `scratch/` first, and leaves the execution's
directory in place with `cleaned.json` beside its manifest saying what was removed and when; an
attach to it then fails on the missing index rather than on a missing directory.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evosearch.ingest import identity
from evosearch.ingest import manifest as manifest_module

__all__ = ["Plan", "checkouts", "mentions", "plan", "delete", "CLEANED_FILE"]

#: Written into an execution's directory once its indices are removed.
CLEANED_FILE = "cleaned.json"


@dataclass
class Plan:
    """What removing one execution's indices would do, and every reason it may not."""

    reference: str
    indices: list[str] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return not self.refusals


def checkouts(project: Path) -> list[Path]:
    """The main tree and every worktree of the repository `project` is a checkout of."""
    done = subprocess.run(["git", "-C", str(project), "worktree", "list", "--porcelain"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git could not list the worktrees of {project}: {done.stderr.strip()}")
    found = [Path(line.split(" ", 1)[1]) for line in done.stdout.splitlines()
             if line.startswith("worktree ")]
    if not found:
        raise RuntimeError(f"git listed no worktrees for {project}")
    return found


def mentions(checkout: Path, needle: str, own: Path) -> list[str]:
    """Every file in `checkout` naming `needle`, except under `.git` and the directory `own`."""
    done = subprocess.run(["grep", "-rlF", "--exclude-dir=.git", needle, str(checkout)],
                          capture_output=True, text=True)
    if done.returncode not in (0, 1):
        raise RuntimeError(f"searching {checkout} for {needle} failed: {done.stderr.strip()}")
    own = own.resolve()
    return [line for line in done.stdout.splitlines()
            if own not in Path(line).resolve().parents]


def plan(es: Any, build_root: Path, ref: str, project: Path) -> Plan:
    """What removing `ref`'s indices would do. Changes nothing."""
    execution = identity.load_execution(build_root, ref)
    directory = execution.directory(build_root)
    result = Plan(reference=ref)

    finished = directory / manifest_module.MANIFEST_FILE
    if not finished.is_file():
        result.refusals.append(f"{ref} has no finished {manifest_module.MANIFEST_FILE}; it may be a "
                               f"build still running")
    if (directory / CLEANED_FILE).is_file():
        result.refusals.append(f"{ref} was already cleaned; see {directory / CLEANED_FILE}")

    for checkout in checkouts(project):
        for path in mentions(checkout, execution.build_exec_id, directory):
            result.refusals.append(f"{path} names {ref}")

    mappings = es.indices.get_mapping(index="*").body
    aliases = es.indices.get_alias(index="*").body
    for name, body in sorted(mappings.items()):
        meta = (body.get("mappings") or {}).get("_meta") or {}
        if (meta.get("build_id"), meta.get("build_exec_id")) != (execution.build_id,
                                                                 execution.build_exec_id):
            continue
        named = sorted((aliases.get(name) or {}).get("aliases") or {})
        if named:
            result.refusals.append(f"{name} is also read as {named}")
        result.indices.append(name)

    # Indices the build recorded and the cluster does not hold mean the wrong cluster, or indices
    # already removed by hand; either way this plan cannot say what it would remove.
    if finished.is_file():
        recorded = set(json.loads(finished.read_text())["index_ids"].values())
        if recorded != set(result.indices):
            result.refusals.append(f"{ref}'s manifest records {sorted(recorded)}, and the cluster "
                                   f"holds {sorted(result.indices) or 'none'} of them as its own")
    return result


def delete(es: Any, build_root: Path, result: Plan, scratch: Path) -> Path:
    """Remove the indices a plan names. Raises unless the plan allows it. Returns the state file."""
    if not result.allowed:
        raise RuntimeError(f"{result.reference} may not be cleaned: " + "; ".join(result.refusals))
    scratch.mkdir(parents=True, exist_ok=True)
    state = scratch / (f"es_state_{time.strftime('%Y%m%d_%H%M%S')}_"
                       f"{result.reference.replace('/', '__')}.json")
    named = ",".join(result.indices)
    state.write_text(json.dumps({
        "reference": result.reference,
        "taken": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "indices": es.cat.indices(index=named, format="json") if named else [],
        "settings": es.indices.get_settings(index=named).body if named else {},
        "mappings": es.indices.get_mapping(index=named).body if named else {},
    }, indent=1, default=str) + "\n")
    for name in result.indices:
        es.indices.delete(index=name)
    directory = identity.load_execution(build_root, result.reference).directory(build_root)
    (directory / CLEANED_FILE).write_text(json.dumps({
        "removed": result.indices, "state": str(state),
        "cleaned": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1) + "\n")
    return state
