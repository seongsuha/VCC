"""Cheap checks before expensive work, in order of what they cost.

A candidate with a typo should die in two seconds, not after three hours of indexing. So the rungs run
cheapest first and stop at the first failure — three seconds of checks can save three hours.

    imports    does it import          ~2 s        subprocess, so a hang cannot take the loop with it
    proposal   is there a proposal     instant     a theme in the proposer's words, and `rebuild`
    skills     do its skills fit       instant     the skill contract and the token caps
    build      does the build finish   up to 3 h   only if the proposal says `rebuild`
    smoke      does one question       ~1 min      the cheapest thing that exercises the whole path
               survive

**Three ladders, because the rungs need the GPU node in different modes.** `node_free_gates` is
imports, proposal and skills; `build_gates` is one build stage; `gate_smoke` is the last. The loop
runs them as separate steps, and one attempt's rungs are recorded together.

**Every rung returns a reason, and that matters more than any single check.** A record that says only
`failed` makes an iteration permanently undiagnosable. The reason written here is the sentence the
proposer reads and acts on.

**A failure here is the proposer's to fix. There is no second kind** — see `outcome.py`. So this module
never decides whose fault anything is; it says what happened, in words, and the loop hands that back.

Two things it deliberately does not do. It never retries the proposer and never counts attempts — the
repair loop is the outer loop's business. And it raises only `InfrastructureFailure`, for our own
equipment failing: a gate that throws for any other reason reports itself as a failure with the
exception as its reason.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from evosearch.loop.outcome import (Gates, GateResult, InfrastructureFailure, failed, passed,
                                    timed)

__all__ = ["node_free_gates", "build_gates", "PROPOSAL_FIELDS", "IMPORT_TIMEOUT_S", "gate_imports",
           "gate_proposal", "gate_build", "gate_smoke", "gate_skills",
           "find_candidate_class", "import_candidate"]

#: What `proposal.json` must carry. **Deliberately not a taxonomy.**
#:
#: A required `mechanism` field — "prompt", "orchestration", "tool", "representation" — would inject
#: our framing as a hard requirement, and a gate is the strongest possible way to deliver framing,
#: because the candidate is rejected for ignoring it. Framing changes what a proposer tries, so it
#: belongs in the skill, where it is the experiment's declared design, and not in a gate.
#:
#: It would also buy almost nothing. The only operational question is whether to run the three-hour
#: build gate, and `rebuild` asks that directly. The rest is a label.
#:
#: `theme` is free text in the proposer's own words. The gate checks it exists; whether it is really
#: one theme is not machine-checkable, and an enum does not make it so — a candidate changing five
#: things satisfies one as easily as a candidate changing nothing.
PROPOSAL_FIELDS = ("theme", "rebuild")

#: Generous on purpose. A candidate carrying the real dependency stack imports in about 2 s warm on
#: local disk, and far slower cold off network storage under load — a timeout tuned to the warm case
#: kills iterations in batches, and the failure looks like a broken candidate.
IMPORT_TIMEOUT_S = 300
IMPORT_RETRIES = 1

#: Caps on what a candidate's research skills may cost, in tokens, approximated at four characters
#: per token so the gate needs no tokenizer and cannot itself fail.
#:
#: **These are the one thing in the context that can never be reclaimed.** An activated skill body
#: goes into the system message, inside `PRESERVED_PREFIX`, because a tool result would be pruned
#: away mid-episode — so every token of body is a token pruning can never give back to evidence.
#:
#: The per-body cap does a second job. A procedure that needs more than a thousand tokens is usually
#: a manual for particular tools rather than a way of working, which is the distinction the skill
#: prompt asks for and which nothing here can check directly.
SKILL_BODY_TOKENS = 1_000
SKILL_TOTAL_TOKENS = 8_000
CHARS_PER_TOKEN = 4

_PROBE = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("candidate_under_test", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print("IMPORT_OK")
"""


# ── the ladder ────────────────────────────────────────────────────────────────

def node_free_gates(candidate: Path | str, proposal: dict | None = None,
                    import_timeout_s: int = IMPORT_TIMEOUT_S) -> Gates:
    """The rungs that need no GPU node, in order, stopping at the first failure.

    Imports, proposal and skills. Stopping is the point: after a failed import there is nothing to
    inspect, and running the build anyway would spend hours on a file that cannot be loaded.
    """
    candidate = Path(candidate)
    results: list[GateResult] = []

    def record(result: GateResult) -> GateResult:
        results.append(result)
        return result

    if not record(timed(lambda: gate_imports(candidate, timeout_s=import_timeout_s)))["ok"]:
        return Gates(passed=False, results=results)

    if not record(timed(lambda: gate_proposal(proposal)))["ok"]:
        return Gates(passed=False, results=results)

    if not record(timed(lambda: gate_skills(candidate)))["ok"]:
        return Gates(passed=False, results=results)

    return Gates(passed=True, results=results)


def build_gates(candidate: Path | str, build_runner: Callable[..., dict], stage: str,
                execution: str | None = None) -> list[GateResult]:
    """One stage of the candidate's own build.

    `execution` is the reference the deriving stage reported, handed to the index stage so that it
    builds the same execution; the other stages create their own.
    """
    return [timed(lambda: gate_build(Path(candidate), build_runner, stage, execution=execution))]


# ── imports · does it import ──────────────────────────────────────────────────

def gate_imports(candidate: Path, timeout_s: int = IMPORT_TIMEOUT_S,
                 retries: int = IMPORT_RETRIES) -> GateResult:
    """Import the file in a subprocess, so a hang or a crash cannot take the loop with it.

    Retried once, on timeout only. A file that raises will raise again; a filesystem that was slow may
    not be, and one free retry is cheaper than a repair round.

    The timeout is generous — see `IMPORT_TIMEOUT_S`.
    """
    if not candidate.is_file():
        return failed("imports", f"no file at {candidate}")

    attempts = 0
    while True:
        attempts += 1
        try:
            done = subprocess.run([sys.executable, "-c", _PROBE, str(candidate)],
                                  capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if attempts <= retries:
                continue
            return failed(
                "imports",
                f"importing this file did not finish within {timeout_s} s, on attempt {attempts} of "
                f"{retries + 1}. Importing a candidate loads the harness and its dependencies, which "
                f"takes a couple of seconds normally — so either something at module level is doing "
                f"real work or blocking, or the filesystem was slow and another attempt may pass.",
                attempts=attempts)

        if done.returncode == 0 and "IMPORT_OK" in done.stdout:
            return passed("imports", attempts=attempts)

        return failed("imports", _last_traceback_line(done.stderr) or
                               f"import exited {done.returncode} with nothing on stderr",
                               attempts=attempts)


def _last_traceback_line(stderr: str) -> str:
    """The line that says what went wrong, which is the last one, not the first.

    This goes verbatim into `feedback.md`, so it is the sentence the proposer reads and acts on.
    """
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    return lines[-1][:500] if lines else ""


# ── finding the candidate class ───────────────────────────────────────────────

def find_candidate_class(module: Any) -> Any:
    """The one agent class the module defines, or a sentence saying why there is not one.

    Exactly one, rather than a magic name: a required name is a rule to remember, and "how many agent
    classes did you define" is a question with a checkable answer.
    """
    from evosearch.harness.agent import VideoResearchAgent

    defined = [value for value in vars(module).values()
               if isinstance(value, type) and issubclass(value, VideoResearchAgent)
               and value is not VideoResearchAgent
               and getattr(value, "__module__", None) == module.__name__]

    if not defined:
        return ("this file defines no VideoResearchAgent subclass. A candidate is one class that "
                "subclasses VideoResearchAgent and overrides what it wants to change.")
    if len(defined) > 1:
        names = ", ".join(sorted(c.__name__ for c in defined))
        return (f"this file defines {len(defined)} VideoResearchAgent subclasses ({names}). "
                f"A candidate is exactly one, so there is no question which will be evaluated.")
    return defined[0]


def module_name(candidate: Path) -> str:
    """The name a candidate file is imported under: unique to its resolved path."""
    import hashlib

    resolved = str(Path(candidate).resolve())
    return f"candidate_{hashlib.sha1(resolved.encode()).hexdigest()[:16]}_{Path(candidate).stem}"


def import_candidate(candidate: Path) -> Any:
    """Import the file in this process, for inspection. Safe only after the imports rung has passed.

    Two things worth knowing. The name is derived from the file's whole path, because two candidates
    gated in one process — two runs at the same iteration, under one coordinator — would otherwise
    overwrite each other in `sys.modules` and the second would be inspected as the first.

    And this runs the candidate's module-level code in *our* process, which is unavoidable —
    inspecting a class means importing it. The imports rung has shown it terminates, but a
    candidate that allocates a GPU or starts a thread at import time does that here.
    """
    import importlib.util

    name = module_name(candidate)
    spec = importlib.util.spec_from_file_location(name, candidate)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module                     # so dataclasses and typing resolve
    spec.loader.exec_module(module)
    return module


# ── proposal · is there a proposal ────────────────────────────────────────────

def gate_proposal(proposal: dict | None) -> GateResult:
    """A theme in the proposer's own words, and whether the index needs rebuilding.

    **Neither is a category we supply.** `theme` is free text — the gate checks that something is
    there, not what it says. `rebuild` is operational: it is the only thing that decides whether the
    three-hour build gate runs, and getting it wrong is expensive in one direction and silent in the
    other, so it is asked for rather than inferred.

    A missing `rebuild` is not defaulted. `False` would silently skip the build gate for a candidate
    that needed it, and the failure would surface hours later as an evaluation against an index that
    does not contain what the candidate built.
    """
    if proposal is None:
        return failed("proposal", "no proposal.json was written alongside the candidate")

    if not str(proposal.get("theme", "")).strip():
        return failed(
            "proposal", "proposal.json declares no `theme`. One sentence, in your own words, saying "
                        "what this candidate changes.")

    rebuild = proposal.get("rebuild")
    if not isinstance(rebuild, bool):
        return failed(
            "proposal", f"proposal.json must set `rebuild` to true or false — it is "
                        f"{rebuild!r}. True if this candidate changes what the substrate's build "
                        f"produces and therefore requires a fresh build, false if it can run "
                        f"against the existing build.")

    return passed("proposal", rebuild=rebuild)


# ── skills · do its skills fit ────────────────────────────────────────────────

def gate_skills(candidate: Path) -> GateResult:
    """The skills a candidate actually has are well formed, and do not eat the context.

    **Checked over the effective set, not the declarations.** A candidate inherits its parent's
    skills and declares only what it changes, so the bodies that will sit in its prompt are mostly
    ones it did not write — and those are the ones that cost it context. The loop materialises that
    set beside the candidate before this runs; with no record, a candidate has no lineage and its
    declarations are the whole of what it has.

    **This checks plumbing, not meaning.** Whether a body is a way of conducting research or a
    manual for particular tools is a judgement, and no gate can make it — a body reading "call
    search_documents with doc_type=game_stat_team" would satisfy every check here. That distinction
    lives in the skill prompt and in reading what actually gets written. What this refuses is a
    skill that would fail at turn one of the first question, or a repertoire large enough to cost
    the agent the room it needs for evidence.

    Passes immediately when a candidate has no skills at all, which is every root candidate that
    declares none.
    """
    from evosearch.loop import skills as skill_set

    try:
        module = import_candidate(candidate)
    except Exception as failure:                                    # noqa: BLE001
        return failed("skills", f"importing it raised {type(failure).__name__}: {failure}")

    found = find_candidate_class(module)
    if isinstance(found, str):
        return failed("skills", found)

    try:
        declared, dropped = skill_set.declared_by(found)
    except ValueError as malformed:
        return failed("skills", str(malformed))
    contradiction = skill_set.conflicts(declared, dropped)
    if contradiction:
        return failed("skills", contradiction[0])

    record = skill_set.read(Path(candidate).parent)
    skills = skill_set.effective(Path(candidate).parent) if record else declared
    #: Which of the bodies below this candidate wrote, so a failure can say whose they are.
    inherited = sorted(set(skills) - set(declared))

    if not skills:
        return passed("skills", declared=0, effective=0)

    total = 0
    for name, entry in skills.items():
        if not isinstance(name, str) or not name.strip():
            return failed("skills", f"a skill name is {name!r}. Names must be non-empty strings.")
        if "\n" in name or "`" in name:
            return failed("skills", f"the skill name {name!r} contains a newline or a backtick, "
                                    f"which would break the one-line catalog the agent reads.")
        if not isinstance(entry, dict):
            return failed("skills", f"skill {name!r} is {type(entry).__name__}, not a dict with "
                                    f"'description' and 'body'.")

        description = entry.get("description", "")
        body = entry.get("body", "")
        if not isinstance(description, str) or not description.strip():
            return failed("skills", f"skill {name!r} has no description. The description is the "
                                    f"only thing the agent sees before it activates the skill.")
        if "\n" in description.strip():
            return failed("skills", f"skill {name!r} has a multi-line description. The catalog is "
                                    f"one line per skill; the procedure belongs in `body`.")
        if not isinstance(body, str) or not body.strip():
            return failed("skills", f"skill {name!r} has an empty body, so activating it would "
                                    f"spend one of the agent's turns and deliver nothing.")

        tokens = len(body) // CHARS_PER_TOKEN
        total += tokens
        if tokens > SKILL_BODY_TOKENS:
            whose = "inherited skill" if name in inherited else "skill"
            return failed("skills", f"{whose} {name!r} has a body of about {tokens} tokens, over "
                                    f"the {SKILL_BODY_TOKENS} allowed for one. An activated body "
                                    f"sits in the system message for the rest of the question and "
                                    f"is never pruned, so it costs the agent room it needs for "
                                    f"evidence.")

    if total > SKILL_TOTAL_TOKENS:
        return failed("skills", _over_the_repertoire_cap(skills, inherited, total))

    return passed("skills", declared=len(declared), effective=len(skills), inherited=inherited,
                  dropped=sorted(dropped), body_tokens=total, names=sorted(skills))


def _over_the_repertoire_cap(skills: dict, inherited: list[str], total: int) -> str:
    """Why the bodies are too big, and whose they are.

    **The cap is on the repertoire, not on what this candidate wrote.** Most of a candidate's skills
    arrive from its parent, so a candidate can be refused entirely for bodies it did not write — and
    a reason naming only its own declarations would send the proposer to shrink something that was
    not the problem. What it can do about it is drop or rewrite, and both need it to know which
    skills are inherited.
    """
    carried = sum(len(str(skills[name].get("body", ""))) // CHARS_PER_TOKEN for name in inherited)
    return (f"the effective skill repertoire is about {total} tokens, over the "
            f"{SKILL_TOTAL_TOKENS} allowed — of which about {carried} come from the "
            f"{len(inherited)} skill(s) inherited from the parent "
            f"({', '.join(sorted(inherited)) or 'none'}). Skills accumulate down a lineage, and all "
            f"of them can be active at once with none of them prunable, so the cap is on the whole "
            f"repertoire rather than on what this candidate added. Drop one with "
            f"`skills_dropped`, or rewrite an inherited body to be shorter.")


# ── build · does the build finish ─────────────────────────────────────────────

def gate_build(candidate: Path, build_runner: Callable[..., dict], stage: str,
               execution: str | None = None) -> GateResult:
    """Run the candidate's own build, and check the report it comes back with.

    Only reached when the proposal says `rebuild`. Hours, and the most expensive rung by two orders of
    magnitude, which is the whole argument for the ordering above.

    The runner is injected because a real build needs a GPU node and an Elasticsearch endpoint, and
    because what counts as a build is the representation's business, not this module's.
    """
    try:
        module = import_candidate(candidate)
        found = find_candidate_class(module)
        if isinstance(found, str):
            return failed("build", found, stage=stage)

        report = build_runner(found, stage, execution)
    except InfrastructureFailure:
        raise
    except Exception as failure:                                    # noqa: BLE001
        return failed("build", f"{type(failure).__name__}: {failure}", stage=stage)

    if not report.get("ok", True):
        problems = report.get("problems") or ["the build reported failure without saying why"]
        return failed("build", "; ".join(str(p) for p in problems)[:500], stage=stage)

    # The deriving stage of a build that also indexes has nothing to verify yet; the index stage
    # that follows is checked as the whole build.
    if stage == "derive" and report.get("stage") == "derive":
        return passed("build", stage=stage, build_id=report.get("build_id"), out=report.get("out"))

    unmeasured = _unmeasured_build(report)
    if unmeasured:
        return failed("build", unmeasured, stage=stage)

    # `out` is where the build went, which the smoke question then attaches to.
    return passed("build", stage=stage, build_id=report.get("build_id"), out=report.get("out"),
                  index_time_s=report.get("index_time_s"))


def _unmeasured_build(report: dict) -> str | None:
    """Did this build write down what it cost?

    `Representation.build()` meters itself, and a candidate normally overrides the *parts* — sources,
    derive, embed — none of which contain a line of measurement. But `build()` is overridable too, and
    that is deliberate: changing the shape of the pipeline is a legitimate thing for a candidate to do.

    **A candidate that overrides it and drops the meter produces no metrics, and nothing else would
    notice.** The build succeeds, the manifest verifies, and the cost of that representation is simply
    missing from the record — which is worse than a wrong number, because a wrong number is visible.

    So this checks the file rather than the code: the same rule as everywhere else here, that what a
    build did is settled by what it wrote and not by what it says.
    """
    from evosearch.ingest.merge import metrics_paths
    from evosearch.ingest.meter import METRICS_FILE

    directory = report.get("out") or report.get("build_dir")
    if not directory:
        return None                       # nothing to look in; the runner did not say where
    build = Path(directory)
    if (build / METRICS_FILE).is_file() or metrics_paths(build):
        return None

    return (f"the build finished but wrote no {METRICS_FILE} in {build}. Every build measures what it "
            f"cost, and `Representation.build()` does that for you — if you overrode `build()`, keep "
            f"the metering it does, or call `super().build(...)`.")


# ── smoke · does one question survive ─────────────────────────────────────────

def gate_smoke(agent_factory: Callable[[], Any], question: dict, out: Path | str) -> GateResult:
    """One question, all the way through. The cheapest thing that exercises the whole path.

    Uses the same `answer_questions` the real evaluation uses rather than its own path, so passing here
    means something about the run that follows.

    A smoke test asks *did it run*, not *did it answer well* — a wrong answer to one question is not
    evidence of anything, and rejecting on it would throw away candidates for noise.

    The row and its trajectory are kept in `out`, beside the run, where neither the proposer nor a
    deployment agent can read them.
    """
    from evosearch.eval.runner import answer_questions

    try:
        agent = agent_factory()
    except Exception as failure:                                    # noqa: BLE001
        return failed("smoke", f"the candidate could not be constructed: "
                                        f"{type(failure).__name__}: {failure}")

    try:
        rows = answer_questions(agent, [question], str(out), question_timeout_s=None)
    except Exception as failure:                                    # noqa: BLE001
        return failed("smoke", f"{type(failure).__name__}: {failure}")

    if not rows:
        return failed("smoke", "the smoke question produced no row at all")

    row = rows[0]
    if row.get("infrastructure"):
        # Ours, not the candidate's — the harness sets this flag only when the model server could not
        # be reached. Failing the gate would reject working code, spend one of its repair attempts,
        # and tell the proposer to fix something that was never wrong.
        raise InfrastructureFailure(
            f"the smoke gate could not reach the model server, so nothing was learned about the "
            f"candidate: {row.get('error') or 'no detail recorded'}")
    if row.get("error"):
        return failed("smoke", str(row["error"])[:500])

    return passed("smoke", turns_used=row.get("turns_used"),
                  tools_called=row.get("tools_called"), answered=bool(row.get("predicted_answer")))

