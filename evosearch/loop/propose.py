"""One turn of the proposer: Claude, in the workspace, writing one candidate.

    read SKILL.md          from the workspace, as the experiment shipped it
    build the task prompt  which iteration, which attempt, what two files to write
    launch                 cwd is the workspace root
    answer                 did `candidate.py` appear — nothing more

**It does not judge.** Whether the code is any good is the gates' question, and whether the loop tries
again is the loop's. This returns a boolean about a file on disk, and every reason it might be False
is written down next to the session.

**The workspace is a boundary the proposer is asked to respect, not one it is held inside.** It sits
within the project tree and the package is installed in the environment, so anything not extracted is
still reachable by relative path or by import. What extraction gives is a copy of the code that cannot
change under a run, and control over how much is handed over; `SKILL.md` states the boundary, and a
proposer that crosses it shows up in the trajectory beside the session.

**So the task prompt says none of it again.** Saying it twice is an edit to the experiment's design
made in the wrong file. Nor does the prompt point at a spread of log paths: `feedback.md` is one file
at the root.

**Where the session log goes matters.** It goes to the *run* directory, one level above the workspace,
never inside it. Inside, the proposer could read its own previous transcripts verbatim, and then
`feedback.md` would no longer be what it sees of the past — which is a claim the whole design rests on.

Each attempt therefore leaves a record of what it was told and what it did:

    <run>/proposer/iter_NNN/attempt_N/prompt.txt        the task, as sent
                                     /skill.txt        SKILL.md, as sent
                                     /feedback.md      as it stood at launch
                                     /candidate.py     what this attempt wrote
                                     /proposal.json
                                     /session.json     what came back
                                     /stream.jsonl     every event, raw

`feedback.md`, `candidate.py` and `proposal.json` are the copies that would not otherwise exist: each
lives at a fixed path that the next attempt overwrites. See `_snapshot_feedback` and
`_snapshot_candidate`.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from evosearch.loop import claude
from evosearch.loop.feedback import FEEDBACK_FILE
from evosearch.loop.workspace import Workspace

__all__ = ["propose", "task_prompt", "session_dir", "DEFAULTS", "ProposerUnavailable"]


class ProposerUnavailable(RuntimeError):
    """The proposer could not run for a reason outside the experiment: the plan's usage limit. Not a
    failed attempt; the run stops."""


DEFAULTS = {
    # Pinned, not the `opus` alias. An alias is whatever is current, and a three-day run that starts on
    # one model and finishes on another has no single proposer in it.
    "model": "claude-opus-5-5",
    "timeout_s": 2400,
    "effort": "high",
    "tools": list(claude.TOOLS_DEFAULT),
}


def session_dir(workspace: Workspace, iteration: int, attempt: int) -> Path:
    """`<run>/proposer/iter_NNN/attempt_N/` — beside the workspace, deliberately not inside it."""
    return (workspace.root.parent / "proposer" / f"iter_{iteration:03d}" / f"attempt_{attempt}")


def task_prompt(iteration: int, attempt: int, attempts_allowed: int | None = None,
                choose_parent: bool = False) -> str:
    """The per-iteration instruction. Deliberately short.

    Everything about how to do the work lives in SKILL.md, which is the experiment's design.
    Anything said twice here is an edit to that design made in the wrong file.
    """
    directory = f"candidates/iter_{iteration:03d}"
    lines = [
        f"Run iteration {iteration} of the evolution loop.",
        "",
        "Your working directory is the workspace. Follow the workspace access rules in `SKILL.md`.",
        "",
        "`feedback.md` is what is known about the iterations before this one.",
        "",
        "## Write exactly two files",
        "",
        f"**`{directory}/candidate.py`** — one Python file defining exactly one agent class. It must "
        "have a `representation` and a `predict` method; either may be inherited.",
        "",
        f"**`{directory}/proposal.json`**:",
        "",
        "```json",
        "{",
        *(['  "parent": "which candidate this one is a change to",'] if choose_parent else []),
        '  "theme": "one sentence, in your own words, saying what this candidate changes",',
        '  "rebuild": true,',
        '  "expected": "what you think will happen, and why"',
        "}",
        "```",
        "",
        # No word about what anything costs. Saying what is cheap and what is not is a steer about
        # which change to make, and this prompt is a surface the proposer reads just as much as
        # SKILL.md is.
        "`rebuild` is true if this candidate changes what the substrate's build produces and "
        "therefore requires a fresh build, false if it can run against the existing build. `theme` "
        "must be non-empty. `expected` is recorded.",
        *(["",
           "`parent` is one of the candidates `feedback.md` offers, and naming one that is not "
           "offered is refused. Start from that candidate's file rather than from nothing, and read "
           "your own change against it before you finish — `feedback.md` gives both commands.",
           ] if choose_parent else []),
    ]

    if attempt > 1:
        of = f" of {attempts_allowed}" if attempts_allowed else ""
        lines += [
            "",
            "---",
            "",
            f"**This is repair attempt {attempt}{of}.** A previous attempt this iteration wrote a "
            "candidate that did not pass the checks. The reason is at the end of `feedback.md`. Fix "
            "it and write the two files again — same paths, overwriting what is there.",
        ]

    return "\n".join(lines)


def propose(workspace: Workspace, iteration: int, attempt: int = 1,
            config: dict | None = None, launcher: Any = None, task: str | None = None) -> bool:
    """Launch the proposer once. True if a candidate file exists afterwards.

    `launcher` is a parameter with a default for the same reason the evaluator's `submit` is: a test
    cannot spend forty minutes and a subscription call. The design does not need the seam.

    `task` is the per-attempt prompt for a caller whose task is not an evolution iteration — System
    Porting sends its own. Without it the prompt is `task_prompt`'s.
    """
    settings = {**DEFAULTS, **(config or {})}
    launcher = launcher or claude.run
    tools = tuple(settings["tools"])

    skill_path = workspace.root / "SKILL.md"
    if not skill_path.is_file():
        raise FileNotFoundError(
            f"no SKILL.md in the workspace at {skill_path}. The workspace is built with one copied "
            f"in, so its absence means the workspace was not built by Workspace.create.")

    # The proposer writes into this; created here so a missing directory is never the reason a
    # candidate did not appear.
    target = workspace.iteration_dir(iteration, make=True)
    logs = session_dir(workspace, iteration, attempt)
    _snapshot_feedback(workspace, logs)

    # **A repair attempt starts with the broken candidate still on disk**, deliberately: the proposer
    # should be able to read what it wrote last time. That makes "does candidate.py exist" the wrong
    # question from attempt 2 onward — it would be True for a proposer that did nothing at all, and the
    # loop would re-gate unchanged code, fail identically, and spend every attempt on it. So what
    # is recorded is the file's content before, and the answer is whether it changed.
    before = _fingerprint(target / "candidate.py")

    session = launcher(
        prompt=task if task is not None else
        task_prompt(iteration, attempt, settings.get("attempts_allowed"),
                    choose_parent=bool(settings.get("choose_parent"))),
        cwd=workspace.root,
        model=settings["model"],
        system_prompt=skill_path.read_text(),
        allowed_tools=tools,
        timeout_s=int(settings["timeout_s"]),
        effort=settings.get("effort"),
        log_dir=logs,
    )

    after = _fingerprint(target / "candidate.py")
    produced = after is not None and after != before
    _snapshot_candidate(target, logs)
    _note(logs, session, produced, unchanged=(after is not None and after == before))
    if session.environment.get("rate_limit_status") == "rejected":
        raise ProposerUnavailable(f"the plan's usage limit stopped the session; its log is in {logs}")
    return produced


def _snapshot_feedback(workspace: Workspace, logs: Path) -> None:
    """Copy `feedback.md` as it stands at launch, into this attempt's log directory.

    **Without this a finished run keeps one feedback file out of however many it wrote.** There is a
    single `feedback.md` at a fixed path in the workspace: rewritten at the start of every iteration
    and appended to after every failed gate. A 25-iteration run therefore ends holding iteration 25's
    copy and nothing else, and what the proposer was told at iterations 1 through 24 is gone.

    Per attempt rather than per iteration, because the repair notes mean attempt 3 read a different
    file than attempt 1 did — and which reason it was given is usually the interesting part.

    **Before the launcher, not after.** The proposer has Write and Edit and `feedback.md` is inside its
    workspace, so a copy taken afterwards records what the file ended up as rather than what the
    proposer was handed. Those are the same thing almost always, and the point of a log is the
    almost.
    """
    source = workspace.root / FEEDBACK_FILE
    try:
        logs.mkdir(parents=True, exist_ok=True)
        if source.is_file():
            shutil.copy2(source, logs / FEEDBACK_FILE)
    except OSError:
        pass


def _snapshot_candidate(target: Path, logs: Path) -> None:
    """Copy what this attempt wrote — the candidate and its proposal — into its log directory.

    **The iteration writes to one pair of paths, so a repair overwrites what the attempt before it
    produced.** Only the surviving attempt's files are left, and what the earlier ones proposed is
    then recoverable only from the raw event stream. Whether a repair fixed the candidate or replaced
    the idea is a question about those files.

    **After the launcher, not before**, which is the opposite of the feedback snapshot: this records
    what the attempt produced rather than what it was handed.
    """
    try:
        logs.mkdir(parents=True, exist_ok=True)
        for name in ("candidate.py", "proposal.json"):
            source = target / name
            if source.is_file():
                shutil.copy2(source, logs / name)
    except OSError:
        pass


def _fingerprint(path: Path) -> str | None:
    """The file's content, hashed. None if it is not there.

    Content rather than mtime: a proposer that rewrites the same bytes has not produced anything new,
    and a filesystem with coarse timestamps should not be able to decide otherwise.
    """
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _note(logs: Path, session: Any, produced: bool, unchanged: bool = False) -> None:
    """One readable line per attempt, so a run's proposer history is a file rather than a query.

    `unchanged` is its own outcome and not folded into the others. A proposer that ran for forty
    minutes and left the file exactly as it was is a different problem from one that crashed, and the
    two would be indistinguishable if both read "no candidate".

    Never raises: a log that cannot be written must not be the thing that fails an iteration.
    """
    try:
        outcome = ("wrote a candidate" if produced else
                   "timed out" if getattr(session, "timed_out", False) else
                   f"exited {getattr(session, 'exit_code', '?')}" if not getattr(session, "ok", True)
                   else "left the existing candidate unchanged" if unchanged
                   else "finished without writing a candidate")
        counts = session.counts() if hasattr(session, "counts") else {}
        line = (f"{outcome}  {getattr(session, 'duration_s', 0)}s  "
                f"${getattr(session, 'cost_usd', 0):.4f}  "
                f"tools={counts or '{}'}\n")
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "outcome.txt").write_text(line)
        history = logs.parent.parent / "proposer.log"
        with history.open("a") as handle:
            handle.write(f"{logs.parent.name} {logs.name}  {line}")
    except (OSError, AttributeError, TypeError):
        pass
