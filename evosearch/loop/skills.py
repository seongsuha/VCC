"""What skills a candidate actually has: its parent's, plus whatever it changed.

A candidate subclasses the base agent rather than the candidate before it, so nothing reaches it from
its parent by ordinary Python. Left that way a repertoire could never accumulate — a skill invented at
one iteration would be gone at the next unless the proposer copied it forward, and whether that
happened would depend on the proposer's diligence rather than on whether the skill was any good.

So the loop merges. Before a candidate is gated it is given its parent's **effective set**, its own
declarations are applied over that, and the result is written beside it:

    candidates/iter_NNN/effective_skills.json

**That file is what runs.** The gate validates it and the evaluation loads it, so `candidate.py`
alone does not say what a candidate had — its directory does.

Three operations, each named by the candidate itself:

    a name the parent did not have         added
    a name the parent had, redeclared      modified
    a name listed in `skills_dropped`      dropped

A name touched by none of them is inherited unchanged, and that is the case the whole mechanism
exists for.

**One step, never a walk.** A parent's record already holds what *its* parent gave it, so inheritance
reads exactly one file. It is also why a parent with no record contributes nothing rather than being
reconstructed — there is no ancestry here to search, only a predecessor to read.

**The transitions are recorded, not left to be worked out later.** Which skill appeared at which
iteration and which of them survived is the question this mechanism exists to answer, and recovering
it afterwards by comparing bodies would be reconstructing something the loop knew exactly at the time.

**Inheritance follows the parent, not the iteration before.** A candidate's parent is chosen from a
frontier and can be several iterations back, so the two are frequently not the same candidate.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from evosearch.loop.outcome import InfrastructureFailure

__all__ = ["SKILLS_FILE", "materialise", "read", "effective", "declared_by", "conflicts",
           "body_tokens", "CHARS_PER_TOKEN"]

SKILLS_FILE = "effective_skills.json"

#: Four characters to a token, so this needs no tokenizer and cannot fail for want of one. It is only
#: ever read against a cap with a wide margin, where being approximate costs nothing.
CHARS_PER_TOKEN = 4


def body_tokens(skills: dict[str, dict]) -> int:
    """About what these bodies cost, all together."""
    return sum(len(str(entry.get("body", ""))) // CHARS_PER_TOKEN for entry in skills.values())


def _sha(description: Any, body: Any) -> str:
    """A short digest of what the agent would be shown. Both halves, because a description is the
    only thing it sees until it activates the skill."""
    return hashlib.sha256(f"{description}\n{body}".encode()).hexdigest()[:16]


def declared_by(agent_class: Any) -> tuple[dict[str, dict], tuple[str, ...]]:
    """What a candidate class says about skills: the ones it declares, and the ones it drops.

    Raises `ValueError`, in the words the proposer repairs against, when either is the wrong shape.
    """
    declared = getattr(agent_class, "skills", None) or {}
    dropped = getattr(agent_class, "skills_dropped", None) or ()
    if not isinstance(declared, dict):
        raise ValueError(f"`skills` is {type(declared).__name__}, not a dict. It maps a skill name to "
                         f"{{'description': ..., 'body': ...}}.")
    if isinstance(dropped, str):                  # a bare string is 'every letter of it'
        dropped = (dropped,)
    if not isinstance(dropped, (list, tuple)):
        raise ValueError(f"`skills_dropped` is {type(dropped).__name__}, not a list of skill names.")
    return dict(declared), tuple(str(name) for name in dropped)


def conflicts(declared: dict[str, dict], dropped: tuple[str, ...]) -> list[str]:
    """Names a candidate both redeclares and drops, which have no meaning together.

    Refused rather than resolved. Either order is defensible and neither is what anyone meant, so a
    candidate that says both is one whose author has not decided.
    """
    both = sorted(set(declared) & set(dropped))
    if not both:
        return []
    return [f"skill(s) {', '.join(repr(name) for name in both)} appear in both `skills` and "
            f"`skills_dropped`. A name cannot be declared and removed by the same candidate — keep "
            f"the declaration to rewrite it, or the drop to remove it."]


# ── the merge ─────────────────────────────────────────────────────────────────

def merge(parent_record: dict | None, declared: dict[str, dict], dropped: tuple[str, ...],
          iteration: int, parent: str | None) -> dict:
    """The candidate's effective set, and how it differs from its parent's.

    Assumes `conflicts` is empty; a candidate that contradicts itself is refused before this runs.
    A dropped name the parent never had is simply not there afterwards, which is what was asked for.
    """
    inherited_from = dict((parent_record or {}).get("effective_skills") or {})

    added, modified, inherited = [], [], []
    effective_skills: dict[str, dict] = {}

    for name, entry in inherited_from.items():
        if name in dropped:
            continue
        if name not in declared:
            effective_skills[name] = dict(entry)
            inherited.append(name)

    for name, entry in declared.items():
        description, body = entry.get("description"), entry.get("body")
        before = inherited_from.get(name)
        if before is not None and before.get("body_sha") == _sha(description, body):
            # Redeclared exactly as it arrived. Nothing changed, so nothing is claimed to have.
            effective_skills[name] = dict(before)
            inherited.append(name)
            continue
        effective_skills[name] = {
            "description": description,
            "body": body,
            "body_sha": _sha(description, body),
            "origin_iter": (before or {}).get("origin_iter", iteration),
            "last_modified_iter": iteration,
        }
        (modified if before is not None else added).append(name)

    return {
        "candidate": f"iter_{iteration:03d}",
        "parent": parent,
        "inherited": sorted(inherited),
        "added": sorted(added),
        "modified": sorted(modified),
        # Only what this candidate actually removed. A name it listed that the parent never had is
        # not a transition, and reporting it as one would invent a skill to have lost.
        "dropped": sorted(set(dropped) & set(inherited_from)),
        "n_skills": len(effective_skills),
        "body_tokens": body_tokens(effective_skills),
        "effective_skills": dict(sorted(effective_skills.items())),
    }


# ── on disk ───────────────────────────────────────────────────────────────────

def read(directory: Path | str | None) -> dict | None:
    """One candidate's record, or None when it has none.

    None is an answer, not a failure: a root candidate has no parent directory to read, and a
    candidate file read outside a run has no record beside it. Either way there is nothing to
    inherit.
    """
    if directory is None:
        return None
    path = Path(directory) / SKILLS_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def effective(directory: Path | str | None) -> dict[str, dict[str, str]]:
    """`{name: {description, body}}` — the skills themselves, as the agent is given them.

    Empty when there is no record, which is exactly what a candidate with no lineage and no
    declarations should be handed.
    """
    record = read(directory)
    if not record:
        return {}
    return {name: {"description": entry.get("description", ""), "body": entry.get("body", "")}
            for name, entry in (record.get("effective_skills") or {}).items()}


def write_empty(directory: Path | str, iteration: int) -> dict:
    """A record for a candidate that has no file of its own — which is the seed, at iteration 0.

    The seed carries no skills, and the first candidate inherits from it. Writing the empty record
    rather than leaving it out is what keeps a missing record meaning one thing inside a run.
    """
    record = merge(None, {}, (), iteration, parent=None)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SKILLS_FILE).write_text(json.dumps(record, indent=1) + "\n")
    return record


def materialise(candidate: Path | str, parent_directory: Path | str | None,
                iteration: int, parent: str | None) -> dict | None:
    """Work out this candidate's effective set and write it beside the candidate.

    Returns None, writing nothing, when the file cannot be imported, declares its skills in the wrong
    shape, or contradicts itself. None is reported here: the gate ladder runs straight afterwards and
    says which it was, in the words the proposer repairs against.

    Written for every candidate the loop handles, including one with no parent and no skills, so that
    within a run the record's absence never has to be interpreted.
    """
    from evosearch.eval.runner import class_from_file

    candidate = Path(candidate)
    try:
        agent_class = class_from_file(candidate)
    except Exception:                                           # noqa: BLE001
        return None

    try:
        declared, dropped = declared_by(agent_class)
    except ValueError:
        return None
    if conflicts(declared, dropped):
        return None

    inherited = read(parent_directory)
    if parent is not None and inherited is None:
        raise InfrastructureFailure(
            f"iteration {iteration} inherits from {parent}, and there is no skill record at "
            f"{parent_directory}. Every candidate writes one, the seed included, so this is a record "
            f"that went missing rather than a parent with no skills — and reading it as an empty set "
            f"would silently drop everything {parent} carried.")

    record = merge(inherited, declared, dropped, iteration, parent)
    (candidate.parent / SKILLS_FILE).write_text(json.dumps(record, indent=1) + "\n")
    return record
