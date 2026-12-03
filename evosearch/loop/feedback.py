"""The one file the proposer reads about the past.

**This is the guidance channel, not a formatting job**, and how much guidance is given changes the
outcome. The mechanism is behavioural: given a menu of techniques the proposer tends to try a
different one every iteration, and given none it keeps deepening what it already built.

So the order below is a research choice rather than a layout preference: **the parent first, the wider
picture last.** A file that opens with a scoreboard of everything unsolved is a technique menu by
another name.

    1  the candidates that may be built on, and what each of them measured
    2  your last candidate, and what it changed
    3  what has been tried, one line each
    4  iterations that did not run, and whose fault that was

**Every candidate that may be chosen is described the same way.** Section 1 is a table with one row
per eligible candidate, carrying the same fields for each. The candidate that ran most recently gets
no extra column and no block of its own numbers, because an asymmetry in how a choice is presented is
a recommendation whether or not it is meant as one — and the only thing recency recommends is itself,
which says nothing about whether a candidate is a good place to continue from.

**Only the declared objectives are reported, and the file says they are what selects.** A run measures
far more than it optimises, and a number printed beside the objective reads as a second goal. Which of
the rest explains a score is the proposer's question, and `val.json` holds every question, every
verdict and the grader's reason — choosing a summary of it here would answer that question for it.

**The numbers are the train splits', and the objectives are named in full.** Each split has one job:
train is the feedback, validation selects, and the test splits are read once at the end. So the
proposer is told exactly what it is judged on and shown the same measurements taken on the questions
it can see — a candidate handed its validation score could aim at the set that ranks it, and the
ranking would stop meaning anything. Those measurements are the aggregate over the train splits; no
split's own number is shown. Validation reaches the proposer through one channel only, which is the
pool of candidates it may choose a parent from. An experiment that validates on its train split
shows the same numbers either way.

Section 4 is a correctness requirement rather than guidance. Without the gate's reason, a candidate
that never ran reads like one that scored zero, and a proposer reasoning correctly from that evidence
would resubmit the same candidate over and over.

It is written **from the ledger**, which lives outside the workspace, so the writer projects the
fields it may use rather than formatting whatever it is handed — a field added to a ledger row has to
be let in here deliberately.
"""

from __future__ import annotations

import difflib
import textwrap
from pathlib import Path

__all__ = ["write_feedback", "write_repair_note", "ALLOWED_FIELDS", "FEEDBACK_FILE"]

FEEDBACK_FILE = "feedback.md"

#: The only ledger fields that may reach the workspace. A projection rather than a blocklist: a field
#: added to a ledger row does not reach the proposer until it is named here.
#:
#: `frontier` is deliberately not here: it is not a ledger field. It is recomputed from the rows
#: every time, because a candidate on the frontier now may be dominated three iterations later.
#:
#: `build_dir` is deliberately not here. It is the real build at the project root, where the
#: manifest holds every measurement the run took; what the proposer is given is `build_view`, the
#: projection of it inside the workspace.
ALLOWED_FIELDS = ("iter", "candidate", "parent", "theme", "rebuild", "status", "attempts",
                  "metrics", "gate_reason", "wall_s", "build_view")

DIFF_LINES = 60

#: How wide the history block is, and how many lines one candidate's theme may take.
#:
#: A theme is one sentence naming one coherent idea, which is the contract the proposer writes to —
#: and such a sentence is routinely longer than a column and shorter than three lines. Wrapped rather
#: than cut, so a history says what was tried rather than how it began; capped, so that one candidate
#: writing an essay does not cost the shape of a list read by glancing down it.
HISTORY_WIDTH = 110
THEME_LINES = 3

#: How much of a theme the eligible-parent table carries, in characters.
#:
#: The column is what the table is read for — the other columns say how a candidate did, and this one
#: is the only thing saying what it was. So it is cut wide enough that a row still names the change
#: and what that change was called, which is roughly a theme's first clause; cut to a column's width
#: it would name neither, and every row would read alike.
#:
#: Nothing is lost by the cut. `What has been tried` below prints every theme in full, for every
#: candidate, and this column is a way into that list rather than a replacement for it.
TABLE_THEME_CHARS = 160

#: What the proposer is shown in place of an objective measured on the set that selects it: the same
#: measurement taken on the train splits, recorded under this prefix. A candidate told its validation
#: score could aim at the questions that place it, and a ranking aimed at is not a ranking.
TRAIN_PREFIX = "train_"

#: Measurements of the candidate itself rather than of any questions asked of it, so no split is in
#: them and they are shown as they are.
OF_THE_CANDIDATE = ("build_wall_s",)


def write_feedback(path: Path | str, ledger: list[dict], iteration: int,
                   parent_source: Path | str | None = None,
                   candidate_source: Path | str | None = None,
                   objectives: list[dict] | None = None,
                   parent: str | None = None,
                   eligible: list[str] | None = None,
                   substrates: dict | None = None) -> Path:
    """Rewrite the feedback file. Rewritten, never appended — the proposer should read the current
    situation, not scroll a history it has to reconstruct.

    `parent` is the candidate this iteration builds on, when the loop has already chosen it.
    `eligible` is the pool to choose from, when choosing is the proposer's job — the two are
    alternatives, and which one arrives is the parent-choice policy's business rather than this
    file's. One of them is always stated, because a candidate written against the wrong baseline
    cannot be read as one change however carefully it was made.

    **The pool is the whole of what selection says here.** Nothing in this file reports whether a
    candidate survived it — not the last one, and not any of the rows in the history — because
    everything that ranks candidates is measured on the questions the proposer does not see.
    """
    substrates = substrates or {}
    #: Which rows are starting systems, so that the one thing they cannot do — be copied — is said
    #: about whichever iterations they occupy rather than about a particular id.
    seeds = {row.get("candidate"): row.get("seed") for row in ledger if row.get("seed")}
    path = Path(path)
    rows = [_projected(row) for row in ledger]
    last = rows[-1] if rows else None
    lines = [f"# Iteration {iteration}", ""]

    if last is None:
        lines += ["Nothing has run yet. This is the first candidate."]
    else:
        lines += _which_parent(parent, eligible, last, iteration, seeds, substrates,
                               rows, objectives)
        # When a pool was offered, every candidate in it — this one included — has already been
        # described on the same columns. Saying it twice for one of them is what singles it out.
        lines += _last_candidate(last, objectives, metrics_shown=eligible is None)
        lines += _diff_section(parent_source, candidate_source)

    lines += _what_has_been_tried(rows)
    lines += _did_not_run(rows)

    path.write_text("\n".join(lines).rstrip() + "\n")
    return path


def write_repair_note(path: Path | str, gates: dict, attempt: int, attempts_allowed: int) -> Path:
    """Append the gate's own words, mid-iteration, and say plainly that nothing was evaluated.

    Not a different prompt and not a repair strategy — one more paragraph in the file the proposer
    already reads. The reason is the gate's `reason` verbatim, because that is the sentence with the
    information in it.
    """
    path = Path(path)
    stopped = _stopped(gates)
    reason = (stopped or {}).get("reason", "no reason was recorded")
    gate = (stopped or {}).get("gate", "a gate")

    text = path.read_text() if path.is_file() else ""
    text += "\n".join([
        "", f"## Attempt {attempt} of {attempts_allowed} did not pass the gates", "",
        f"Gate `{gate}` said:", "", "```", str(reason), "```", "",
        "Your code was not evaluated. Fix this and write the candidate again in the same directory.",
        "",
    ])
    path.write_text(text)
    return path


# ── the sections ──────────────────────────────────────────────────────────────

def _cell(value) -> str:
    """One table cell. A pipe inside a theme would end the row, so it is spelled out instead."""
    return str(value).replace("|", "/").replace("\n", " ").strip()


def _shortened(theme: str) -> str:
    """A theme cut to the table's width, at the last word that fits.

    On a word rather than mid-one, because half a word is not a shorter phrase but a different and
    briefly confusing one — and the words being cut are the names the candidate gave to what it
    built, which are the part of a theme worth arriving at whole.
    """
    if len(theme) <= TABLE_THEME_CHARS:
        return theme
    cut = theme[:TABLE_THEME_CHARS]
    spaced = cut.rsplit(" ", 1)[0] if " " in cut else cut
    return spaced.rstrip(" ,;:.") + " …"


def _metric_cell(metrics: dict, key: str | None) -> str:
    """A measurement, or the em dash that says it was never taken.

    The two are different facts about a candidate and the table has to keep them apart: a blank cell
    reads as a zero, and a candidate that produced no value for an axis is not a candidate that
    produced a bad one.
    """
    value = (metrics or {}).get(key) if key else None
    if value is None:
        return "—"
    if isinstance(value, float):
        # To four places, and a whole number without its `.0`, so a count does not read as a ratio.
        text = str(round(value, 4))
        return text[:-2] if text.endswith(".0") else text
    return _cell(value)


def _columns(objectives: list[dict] | None, rows: list[dict]) -> tuple[list[str], list[str | None]]:
    """The metric columns of a candidate table: one per declared objective, headed by its name."""
    shown = _shown(objectives, rows)
    return [name for name, _ in shown], [key for _, key in shown]


def _offered(eligible: list[str], rows: list[dict], substrates: dict,
             objectives: list[dict] | None) -> list[str]:
    """The table of candidates that may be built on — **one row each, the same fields for each.**

    What a proposer needs in order to choose is what the alternatives are and what each of them
    turned out to be, and it needs that in a form where the alternatives can be compared. So this is
    a table rather than a list with one entry annotated: the fields are the same for every row, they
    are filled from each candidate's own ledger row, and a candidate missing one carries a dash
    rather than dropping out of the comparison.

    The order is the pool's own. It is deliberately not sorted by any metric — a table sorted by an
    outcome answers the question the proposer is being asked to answer.
    """
    by_name = {str(r.get("candidate")): r for r in rows}
    names, keys = _columns(objectives, rows)
    headings = ["candidate", "parent", "substrate", *names, "theme"]

    body = []
    for name in eligible:
        row = by_name.get(name) or {}
        metrics = row.get("metrics") or {}
        theme = _shortened(_cell(row.get("theme") or "no theme was recorded"))
        body.append([name,
                     _cell(row.get("parent") or "—"),
                     _cell(substrates.get(name) or "—"),
                     *[_metric_cell(metrics, key) for key in keys],
                     theme])

    lines = _table(headings, body)

    # Where each substrate is described. Named once per substrate rather than once per row: repeating
    # the same path down a column is noise in a table meant to be read across.
    seen = []
    for name in eligible:
        substrate = substrates.get(name)
        if substrate and substrate not in seen:
            seen.append(substrate)
    if seen:
        lines += [f"`{s}` is described in `representations/{s}/REFERENCE.md`." for s in seen] + [""]
    return lines


def _which_parent(parent: str | None, eligible: list[str] | None, last: dict,
                  iteration: int, seeds: dict, substrates: dict,
                  rows: list[dict] | None = None,
                  objectives: list[dict] | None = None) -> list[str]:
    """What this candidate is a change to, said before anything else.

    Two shapes, because two policies. When the loop has chosen, it is named, and the most recently
    evaluated candidate is named too when it is a different one — a candidate written against the
    newest result while being recorded against a different parent is two changes described as one.

    When the proposer chooses, the pool is tabulated and the command to read its own change is given.
    Not guidance about what to try: the paths change every iteration, and a candidate that cannot see
    what it altered cannot tell whether it altered one thing.
    """
    latest = str(last.get("candidate") or "")
    here = f"candidates/iter_{iteration:03d}/candidate.py"

    if eligible is not None:
        if not eligible:
            return ["No candidate is eligible to build on, which is a fault in the run rather than "
                    "in anything you write.", ""]
        starting = [name for name in eligible if name in seeds]
        lines = ["## Eligible parent candidates", "",
                 *_offered(eligible, rows or [], substrates, objectives),
                 # Said plainly, because the alternative is a proposer reading these as current
                 # standings. Each row was measured on the questions its own iteration evaluated,
                 # which differ between rows whenever the train split rotates.
                 "These metrics are historical outcomes from the questions evaluated when each "
                 "candidate was created. Use the table as context when choosing where to continue "
                 "the search.", ""]
        if latest and latest in eligible:
            lines += [f"`{latest}` was the previous proposal.", ""]
        lines += [_selects_on(objectives), "",
                  # Neutral on purpose. The question is which system is the better place to continue
                  # from, and a file that answers it anywhere has stopped asking it.
                  "Choose the eligible parent whose existing system is the best starting point for "
                  "the research direction you want to explore. Do not assume that a newer candidate "
                  "is better. Name it as `parent` in `proposal.json`.", "",
                  "Start from that candidate's file rather than from nothing, and change one thing "
                  "about it:", "",
                  "```", f"  cp candidates/<parent>/candidate.py {here}", "```", "",
                  # A starting system is the installed harness rather than a file: nothing to copy.
                  *([f"{', '.join(f'`{n}`' for n in starting)} "
                     f"{'is a starting system' if len(starting) == 1 else 'are starting systems'} "
                     f"rather than a file. Choosing one means writing from the minimal candidate its "
                     f"reference gives, and there is nothing to diff against.", ""] if starting else []),
                  "Then read your own change before you finish, so you can see whether it is one "
                  "change or several:", "",
                  "```", f"  diff -u candidates/<parent>/candidate.py {here}", "```", ""]
        return lines

    if not parent:
        return []
    lines = [f"Your parent is `{parent}`: the candidate yours is a change to.", ""]
    if latest and latest != parent:
        lines = [f"Your parent is `{parent}`: the candidate yours is a change to.",
                 f"`{latest}` was evaluated most recently. It is not your parent.", ""]
    return lines


def _shown(objectives: list[dict] | None, rows: list[dict]) -> list[tuple[str, str]]:
    """Each declared objective, paired with the metric the proposer may be shown for it.

    With no objectives declared there is nothing to select on, so every *visible* metric is shown
    rather than none — which is the one case where this is not a list of objectives at all.
    """
    declared = [str(o["name"]) for o in (objectives or []) if o.get("name")]
    if not declared:
        present = {k for r in rows for k in (r.get("metrics") or {})}
        return [(name, name) for name in sorted(present) if _visible(name)]

    return [(name, _visible_for(name)) for name in declared]


def _visible_for(name: str) -> str:
    """The metric that stands for objective `name` in what the proposer reads."""
    return name if name in OF_THE_CANDIDATE else TRAIN_PREFIX + name


def _visible(metric: str) -> bool:
    """Whether a recorded metric may reach the proposer."""
    return metric.startswith(TRAIN_PREFIX) or metric in OF_THE_CANDIDATE


def _selects_on(objectives: list[dict] | None) -> str:
    """The sentence naming what the run optimises, in the objectives' own words."""
    # Bracketed rather than comma'd, so a list of several does not read as twice as many items.
    named = [f"{o['name']} ({'maximised' if o.get('direction', 'max') == 'max' else 'minimised'})"
             for o in (objectives or []) if o.get("name")]
    if not named:
        return "This run declares no objective, so nothing distinguishes one candidate from another."
    listed = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
    return (f"This run selects on {listed}. Those decide which candidates are dominated; which of "
            f"the ones that are not is built on next is the run's own selection rule.")


def _last_candidate(last: dict, objectives: list[dict] | None = None,
                    metrics_shown: bool = True) -> list[str]:
    """What the candidate before this one changed. **Its own numbers only, and only sometimes.**

    `metrics_shown` is false when a pool of parents was offered, because then this candidate's
    measurements are already in that table beside everybody else's, on the same columns. Repeating
    them here under a heading naming this one as yours is a recommendation to continue from it —
    which is the choice the proposer is supposed to be making for itself two sections up.

    It is true when the loop chose the parent itself. There is no pool then, so there is nothing for
    this to be uneven against, and it is the only place the proposer learns what its own candidate
    measured.

    When they are shown: no parent value and no difference against one. The train batch is drawn
    again every iteration, so the two numbers were taken on different questions — a difference
    between them is the change of code and the change of questions added together, and neither part
    can be read out of the sum.
    """
    # The theme in the proposer's own words, echoed back. Nothing is added to it and it is not
    # categorised, so the proposer is never handed back a label of ours.
    heading = "Your last candidate" if metrics_shown else "The previous proposal"
    lines = [f"## {heading}: {last.get('candidate', '?')}", "",
             str(last.get("theme") or "no theme was recorded"), ""]

    if last.get("status") != "evaluated":
        # It did not run, so nothing about its numbers means anything. The gate's own words go here
        # verbatim, because that is the sentence with the information in it.
        lines += ["### It did not run", "",
                  "```", str(last.get("gate_reason") or "no reason was recorded"), "```", "",
                  f"**Your code was never evaluated, so it has no result.** "
                  f"{last.get('attempts', 1)} attempt(s) were made.", ""]
        return lines

    if metrics_shown:
        metrics = last.get("metrics") or {}
        lines += ["### What happened, on the train batch", ""]
        for _, shown in _shown(objectives, [last]):
            # **Said, not left blank.** An objective this candidate produced no value for is one
            # nothing can be compared against, so it sits on the frontier beside everything — and a
            # reader who cannot see why will read that as a result. It also distinguishes a
            # measurement that was not taken from one that came back zero.
            value = metrics.get(shown)
            if value is None:
                lines.append(f"  {shown:28} not measured — this candidate produced no value for it")
                continue
            lines.append(f"  {shown:28} {value}")
        lines += ["", _selects_on(objectives), ""]

    lines += ["Per-question results, including the expected answer and the grader's reason for "
              "each verdict, are in this iteration's `eval/val.json`.", ""]

    # Reading the code a candidate wrote and reading what running that code produced are different
    # things, and nothing else in here says where the second one went. The path named is the copy in
    # the workspace rather than the build itself — see `Workspace.show_build`.
    if last.get("build_view"):
        lines += [f"That candidate built its own corpus. Its `build_manifest.json` is at "
                  f"`{last['build_view']}/build_manifest.json`, and records what went in, what was "
                  f"declared and never populated, and anything the build reported as a problem.", ""]
    return lines


def _diff_section(parent_source: Path | str | None, candidate_source: Path | str | None) -> list[str]:
    if not (parent_source and candidate_source):
        return []
    try:
        before = Path(parent_source).read_text().splitlines()
        after = Path(candidate_source).read_text().splitlines()
    except OSError:
        return []

    diff = list(difflib.unified_diff(before, after, "parent", "yours", lineterm="", n=2))
    if not diff:
        return ["### Where it changed", "", "Nothing — it is byte-identical to its parent.", ""]

    body = diff[:DIFF_LINES]
    if len(diff) > DIFF_LINES:
        body.append(f"... {len(diff) - DIFF_LINES} more lines")
    return ["### Where it changed", "", "```diff", *body, "```", ""]


def _what_has_been_tried(rows: list[dict]) -> list[str]:
    """One line per candidate: what it changed, and what it was a change to.

    **What was tried, not what it scored.** A past candidate's number was taken on the set that
    selects, or on a train batch that has since been drawn again — so neither is something this can
    carry. What is durable across iterations, and what a list like this is actually read for, is
    which ideas are already spent.

    **No survival mark.** Which candidates may be built on is a decision this iteration needs, and it
    is made in its own section against the pool as it stands. Repeating it here as a column would
    instead be a standing reading of the whole population under the rule that selects — every past
    candidate labelled surviving or not — which is more of that rule than choosing a parent takes.
    """
    if not rows:
        return []

    lines = ["## What has been tried", "", "```"]
    for row in rows:
        theme = str(row.get("theme") or "no theme was recorded")
        if row.get("status") != "evaluated":
            theme += "  (never ran)"
        # Each candidate's own parent, so the lineage is visible: which ideas were built on what is
        # not reconstructible from a list of themes.
        from_whom = f"from {row.get('parent') or '—'}"
        prefix = f"  {str(row.get('candidate', '?')):<11}{from_whom:<16}"

        wrapped = textwrap.wrap(theme, width=max(HISTORY_WIDTH - len(prefix), 20)) or [""]
        if len(wrapped) > THEME_LINES:
            wrapped = [*wrapped[:THEME_LINES - 1], wrapped[THEME_LINES - 1].rstrip() + " …"]
        lines.append((prefix + wrapped[0]).rstrip())
        lines += [(" " * len(prefix) + more).rstrip() for more in wrapped[1:]]
    return lines + ["```", ""]


def _did_not_run(rows: list[dict]) -> list[str]:
    rejections = _rejections(rows)
    return ["## Iterations that did not run", "", *rejections] if rejections else []


def _rejections(rows: list[dict]) -> list[str]:
    """Each rejected iteration among `rows`, with the gate's reason verbatim."""
    lines = []
    for row in rows:
        if row.get("status") != "rejected":
            continue
        lines += [f"**{row.get('candidate', '?')}** — never evaluated, after "
                  f"{row.get('attempts', 1)} attempt(s).", "",
                  "```", str(row.get("gate_reason") or "no reason was recorded"), "```", ""]
    return lines


def _table(headings: list[str], body: list[list[str]]) -> list[str]:
    """A markdown table with every column as wide as its widest cell, and a blank line after it."""
    widths = [max(len(h), *(len(r[i]) for r in body)) if body else len(h)
              for i, h in enumerate(headings)]
    def line(cells): return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    return [line(headings), "|" + "|".join("-" * (w + 2) for w in widths) + "|",
            *[line(r) for r in body], ""]


# ── helpers ───────────────────────────────────────────────────────────────────

def _projected(row: dict) -> dict:
    """Only the allowed fields. The ledger holds more than the workspace may see."""
    return {k: v for k, v in row.items() if k in ALLOWED_FIELDS}


def _stopped(gates: dict) -> dict | None:
    for result in gates.get("results") or []:
        if not result.get("ok"):
            return result
    return None
