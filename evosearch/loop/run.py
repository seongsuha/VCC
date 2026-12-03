"""The loop: propose, gate, repair, evaluate, record, repeat.

One iteration:

    write feedback.md          the only thing the proposer reads about the past
    propose                    Claude, in the workspace, writing candidate.py
    gate                       the rungs that need no GPU node, cheapest first
    build                      the candidate's own build, when it declares one, on the node
    smoke                      one question, end to end, against the build it will be scored on
      any rung failed → write the reason into feedback.md and propose again, up to
                        `loop.repair_attempts` times, five unless set
      every attempt failed → record it as rejected, with every reason, and move on
    evaluate                   8 SLURM workers over the question set, then the judge
    record                     one typed row in ledger.jsonl
    frontier                   recomputed over whatever axes the experiment declared

**The steps are a `Driver`'s, and the run-group coordinator calls them** — see `evosearch/run_group.py`.
The build and the smoke question need the shared node in different modes, so every run, alone or in a
group, goes through the coordinator's one cycle; a run alone is a group of one.

**Nothing here classifies a failure**, because no available signal determines whose it is — a timeout
is a slow filesystem or an infinite loop at module level. A gate failure is the proposer's to fix, it
buys a repair attempt, and the repair loop absorbs a transient problem on its own, because a slow import
simply passes next time. See `outcome.py`.

**Nothing about the candidate raises out of an iteration.** Whatever it does becomes a row with a
reason. Only our own equipment failing raises, and stops the run without a row.

**Reproducibility is the recorded commit, not a copy.** The manifest records the commit, and the
workspace is extracted from that commit so the code cannot change under a running experiment.
Uncommitted changes are not recorded, so start a run from a clean tree. A resumed run extracts
**its own manifest's commit**, never HEAD — otherwise resuming quietly becomes a different
experiment.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from evosearch import experiment as experiments
from evosearch.experiment import Seed, seeds_of
from evosearch.loop import baseline as baseline_reuse
from evosearch.loop import combined as combined_set
from evosearch.loop import frontier, parents as parent_selection, sampling
from evosearch.loop import settings as run_settings
from evosearch.loop import skills as skill_set
from evosearch.loop.combined import Combined
from evosearch.loop.evaluate import MEASURED, agent_settings
from evosearch.loop.evaluate import answer as answer_candidate
from evosearch.loop.evaluate import evaluate as evaluate_candidate
from evosearch.loop.feedback import write_feedback, write_repair_note
from evosearch.loop.build_profile import Profile, classify
from evosearch.loop.gates import IMPORT_TIMEOUT_S, build_gates, gate_smoke, node_free_gates
from evosearch.loop.outcome import GateResult, Gates, InfrastructureFailure, Status, timed
from evosearch.loop.propose import ProposerUnavailable, propose as propose_candidate
from evosearch.loop.workspace import PROJECT, Workspace

__all__ = ["run", "resume", "prepare", "reopen", "Driver", "Iteration", "require_proposer", "write_manifest",
           "manifest_for", "inherited_build", "build_cost", "is_seed", "substrate_of", "seed_of",
           "append_ledger", "read_ledger", "LEDGER", "MANIFEST"]

LEDGER = "ledger.jsonl"
MANIFEST = "manifest.json"
FRONTIER = "frontier.json"


# ── starting ──────────────────────────────────────────────────────────────────

def _head(project: Path | None = None) -> str:
    """The commit the code is running from, whether or not the tree is clean."""
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=project or PROJECT,
                          capture_output=True, text=True, check=True).stdout.strip()


def _agent_model(experiment: dict) -> str:
    """The solver model the experiment declares."""
    model = (experiment.get("agent") or {}).get("model")
    if not isinstance(model, str) or not model.strip() or model != model.strip():
        raise ValueError("agent.model must be a non-empty model name without surrounding whitespace")
    return model


def _judge_fields(judge: Any) -> dict:
    """The resolved grader, minus its api_key — a manifest is read by more people than a run is."""
    if judge is None:
        return {}
    from evosearch.eval.judge import prompt_identity

    return {"model": judge.model, "timeout_s": judge.timeout_s, **prompt_identity(judge.sport)}


def write_manifest(run_dir: Path, experiment: dict, commit: str, extra: dict | None = None,
                   run_id: str | None = None) -> dict:
    """`manifest()`, written to disk. The run's id is its directory's name unless one is given."""
    manifest = manifest_for(run_id or run_dir.name, experiment, commit, extra)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def manifest_for(run_id: str, experiment: dict, commit: str,
                 extra: dict | None = None) -> dict:
    """Everything about this run, exhaustively, so comparison is a query later rather than a schema now.

    Nothing declares what is held fixed. Record it all, and let a comparison report what actually
    differed — otherwise a difference between two runs is only visible if someone thought to record
    it in advance.

    Kept apart from writing it because `evo doctor` needs to know what a run *would* record, in order
    to say whether a frozen baseline still matches it, and doctor must not create a run directory to
    find that out.
    """
    return {
        "run_id": run_id,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "experiment": experiment.get("id"),
        "representation": experiment.get("representation"),
        "build_id": experiment.get("build_id"),
        # The sport, video mode, corpus root and fingerprint every seed was built from, and so every
        # rebuild of the run is pinned to.
        "corpus": experiment["_corpus"],
        # What the run starts from, recorded in full: a manifest naming one substrate could not say
        # what a run beginning from several was, and comparison afterwards is read off this file.
        "seeds": [{"substrate": s.substrate, "representation": s.representation,
                   "build_id": s.build_id, "class": s.agent_class}
                  for s in seeds_of(experiment)],
        "splits": {name: getattr(experiment.get(f"_{name}"), "name", None)
                   for name in experiments.declared(experiment)},
        # Which questions and answers each split was, byte for byte, as the files the run read.
        "split_sha256": {name: dict(experiment[f"_{name}"].sha256)
                         for name in experiments.declared(experiment)},
        "train": sampling.Sizes.from_experiment(experiment).record(),
        "roles": {role: list(experiments.splits_for(experiment, role))
                  for role in experiments.ROLES},
        # The model the experiment declares, checked to be named.
        "agent": {**(experiment.get("agent") or {}), "model": _agent_model(experiment)},
        "evaluation": experiments.evaluation_settings(experiment),
        "judge": {**{k: v for k, v in (experiment.get("judge") or {}).items() if k != "api_key"},
                  **_judge_fields(experiment.get("_judge"))},
        "objectives": experiment.get("objectives", []),
        "loop": experiment.get("loop", {}),
        "git_commit": commit,
        **(extra or {}),
    }


# ── the ledger ────────────────────────────────────────────────────────────────

def append_ledger(run_dir: Path, row: dict) -> None:
    """One line per iteration, appended, never rewritten.

    Every row carries its reason. `outcome: "failed"` on its own is a row nobody can diagnose
    afterwards.
    """
    with (Path(run_dir) / LEDGER).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_ledger(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / LEDGER
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue                 # a half-written last line: a killed job, not a reason to fail
    return rows


def finished(ledger: list[dict], iterations: int, seeds: int) -> bool:
    """Whether a ledger holds every iteration a run of `iterations` from `seeds` starting systems has.

    The starting systems take the first iterations, so what a run is finished at is the last of them
    plus the evolved candidates asked for. A run from one substrate is the same sum with one seed.
    """
    return bool(ledger) and max(row["iter"] for row in ledger) >= iterations + seeds - 1


# ── the loop ──────────────────────────────────────────────────────────────────

def run(experiment: dict, run_dir: Path | str, iterations: int | None = None,
        propose: Callable[..., bool] | None = None,
        evaluate: Callable[..., Any] | None = None,
        project: Path | None = None,
        gate_arguments: Callable[..., dict] | None = None,
        run_id: str | None = None) -> int:
    """Start a run and drive it to the end, alone. `iterations=0` makes a baseline and stops.

    Raises whatever stopped it. See `prepare` for everything about starting one.
    """
    from evosearch import run_group

    run_group.run_alone(prepare(experiment, run_dir, iterations, propose=propose,
                                evaluate=evaluate, project=project,
                                gate_arguments=gate_arguments, run_id=run_id))
    return 0


def _proposer_corpus(experiment: dict, project: Path | None,
                     manifest: dict | None = None) -> Path:
    """Resolve the seed corpus for a proposer, checking the recorded run identity on resume."""
    from evosearch.corpus import CorpusSpec

    corpus = experiment["_corpus"]
    if manifest is not None and manifest.get("corpus") != corpus:
        raise ValueError("the seed corpus differs from the corpus recorded by this run")
    target = (Path(project or PROJECT) / corpus["corpus_root"]).resolve(strict=True)
    if manifest is not None and manifest.get("proposer_corpus_root") != str(target):
        raise ValueError("the proposer corpus target differs from the target recorded by this run")
    current = CorpusSpec(corpus["sport"], corpus["video_mode"], target).fingerprint()
    if current != corpus["corpus_fingerprint"]:
        raise ValueError("the proposer corpus fingerprint differs from its seed build")
    return target


def prepare(experiment: dict, run_dir: Path | str, iterations: int | None = None,
            propose: Callable[..., bool] | None = None,
            evaluate: Callable[..., Any] | None = None,
            project: Path | None = None,
            gate_arguments: Callable[..., dict] | None = None,
            run_id: str | None = None) -> Driver:
    """Start a run: its manifest, its workspace and whatever it begins holding. Returns its driver.

    An experiment naming `baseline_from` does not measure one: the named run's iteration 0 is copied
    in and this one begins at iteration 1. The manifest is still written from the experiment file, so
    what the run selects on is what the file says.

    `run_id` is what the run's builds and indices are named for, and is the directory's name unless
    given.

    `propose` and `evaluate` are parameters so every branch below can be exercised without a live model
    or the cluster. The defaults are the real ones.
    """
    run_dir = Path(run_dir)
    loop = experiment.get("loop", {})
    iterations = loop.get("iterations", 0) if iterations is None else iterations

    # Before anything is written. `claude` missing from PATH is a setup mistake, and discovering it as
    # five rejected iterations would be five rows of noise for something that was never going to work.
    if iterations > 0 and propose is None:
        require_proposer()
    # The smoke gate's question: trivial and outside the question set, so it shows only that a
    # candidate runs, and about a game in the experiment's own corpus.
    if iterations > 0 and not loop.get("smoke_question"):
        raise ValueError(f"{experiment.get('id')!r} proposes and names no `loop.smoke_question`")

    if experiment.get("baseline_from") and iterations == 0:
        raise ValueError(
            f"{experiment.get('id')!r} names `baseline_from` and asks for 0 iterations, which is a "
            f"request to measure a baseline and to reuse one at the same time. Drop one of them.")

    _check_baseline_reuse(experiment)
    source_corpus = _proposer_corpus(experiment, project)

    commit = _head(project)
    # The count the run is actually using, not the file's: `resume` reads this field to decide
    # whether there is anything left to do.
    extra = {"loop": {**loop, "iterations": iterations}, "proposer_corpus_root": str(source_corpus)}
    manifest = write_manifest(run_dir, experiment, commit, extra=extra, run_id=run_id)

    # Before the workspace, so a refused baseline leaves nothing behind but the manifest.
    start = 0
    if experiment.get("baseline_from"):
        manifest = baseline_reuse.copy_baseline(experiment, run_dir, manifest,
                                                _reused_train_side(experiment, manifest, run_dir),
                                                project)
        (run_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"  iteration 0 from {manifest['baseline_from']}: "
              f"{manifest.get('baseline_metrics', {})}")
        start = 1

    workspace = Workspace.create(
        run_dir, commit=commit,
        skill=Path(experiment["_dir"]) / loop["skill"],
        questions=experiment["_questions"],
        build=experiment.get("_build"), project=project,
        representation=[seed.representation for seed in seeds_of(experiment)],
        reference_paths=_references(experiment),
        source_corpus=source_corpus,
        corpus_descriptions=loop.get("proposer_corpus_descriptions"),
        sport=experiment["_corpus"]["sport"])

    return Driver(experiment, manifest, run_dir, workspace, iterations, start,
                  propose, evaluate, gate_arguments)


def resume(run_dir: Path | str, experiment: dict, propose: Callable[..., bool] | None = None,
           evaluate: Callable[..., Any] | None = None, project: Path | None = None,
           iterations: int | None = None,
           gate_arguments: Callable[..., dict] | None = None) -> int:
    """Continue a stopped run and drive it to the end, alone. Raises whatever stopped it.

    See `reopen` for everything about continuing one.
    """
    from evosearch import run_group

    driver = reopen(run_dir, experiment, propose=propose, evaluate=evaluate, project=project,
                    iterations=iterations, gate_arguments=gate_arguments)
    if driver is not None:
        run_group.run_alone(driver)
    return 0


def reopen(run_dir: Path | str, experiment: dict, propose: Callable[..., bool] | None = None,
           evaluate: Callable[..., Any] | None = None, project: Path | None = None,
           iterations: int | None = None,
           gate_arguments: Callable[..., dict] | None = None) -> Driver | None:
    """Continue a run that stopped — a time limit, a reboot, a service restart. Returns its driver,
    or None when it has already finished.

    **On its own manifest's commit, never HEAD.** Extracting the current code into a resumed run's
    workspace would make the second half of the experiment a different experiment — and on its own
    manifest's settings, for the same reason. See `loop/settings.py`; the experiment file is read
    only for the things named there as exceptions.

    `iterations` raises the target, so a finished run can be carried further rather than replaced —
    which keeps the baseline and every candidate already evaluated, and is the only way a proposer
    ever reads a previous candidate's result instead of only the seed's. It is an override, and is
    written down as one.
    """
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / MANIFEST).read_text())
    done = read_ledger(run_dir)

    for difference in run_settings.differences(manifest, experiment):
        print(f"  the experiment file differs from the manifest, which decides: {difference}")
    experiment = run_settings.in_force(manifest, experiment)
    source_corpus = _proposer_corpus(experiment, project, manifest)

    declared = manifest.get("loop", {}).get("iterations", 0)
    if iterations is None:
        iterations = declared
    elif iterations != declared:
        run_settings.record_override(manifest, "loop.iterations", declared, iterations)
        manifest["loop"]["iterations"] = iterations       # it is a longer run now, so it says so
        (run_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")

    if finished(done, iterations, len(seeds_of(experiment))):
        return None

    # **The workspace is protected from a code change; the loop and the evaluation are not.** They
    # import the installed package, which is whatever is checked out now. So a resume after any commit
    # scores the second half of a run with code the first half never saw, and `git_commit` above would
    # claim otherwise. Each row records the commit that actually produced it.
    manifest["code_commit"] = _head(project)
    (run_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")

    workspace = Workspace.create(
        run_dir, commit=manifest["git_commit"],           # <- the manifest's, not HEAD
        # The experiment's rather than the manifest's, which is what `READ_FRESH` names the skill
        # for: a resumed run takes its settings from the manifest, and the proposer's prompt is the
        # one worth correcting part way through.
        skill=Path(experiment["_dir"]) / experiment["loop"]["skill"],
        questions=experiment["_questions"],
        build=experiment.get("_build"), project=project,
        representation=[seed.representation for seed in seeds_of(experiment)],
        reference_paths=_references(experiment),
        source_corpus=source_corpus,
        corpus_descriptions=experiment["loop"].get("proposer_corpus_descriptions"),
        sport=experiment["_corpus"]["sport"])

    start = (max(r["iter"] for r in done) + 1) if done else 0
    return Driver(experiment, manifest, run_dir, workspace, iterations, start,
                  propose, evaluate, gate_arguments)



def _train_batch(experiment: dict, manifest: dict, sizes: sampling.Sizes,
                 iteration: int) -> sampling.Batch | None:
    """The questions this iteration proposes against, or None for the whole train split.

    Seeded from the experiment's own seed, so two runs of one experiment are comparable question by
    question rather than only in aggregate, and a resumed run draws what it would have drawn.
    """
    if not sizes:
        return None

    # **Not defaulted.** The batch is reproducible only through this number, so a run whose seed
    # quietly became zero would still look deterministic and would not be the run anyone meant to
    # compare against.
    seed = (manifest.get("agent") or {}).get("seed")
    if seed is None:
        raise ValueError(
            "the train batch is sampled, but the experiment declares no `agent.seed`. The batch an "
            "iteration draws is reproducible only from that number, so without it a resumed run "
            "and a rerun would each draw something different and nothing would say so.")
    return sampling.sample_train_batch(
        pools={split: _question_ids(experiment, split) for split in sizes.per_split
               if experiment.get(f"_{split}") is not None},
        sizes=sizes.per_split,
        iteration=iteration,
        seed=int(seed))


def _question_ids(experiment: dict, split: str) -> tuple[str, ...]:
    """A split's question ids, from the question file the evaluation is built from."""
    questions = json.loads(Path(experiment[f"_{split}"].questions).read_text())
    return tuple(str(question["id"]) for question in questions)


def _write_batch(run_dir: Path, batch: sampling.Batch) -> None:
    """Which questions one iteration drew, beside the evaluation file it selects from."""
    path = run_dir / "sets" / f"iter_{batch.iteration:03d}_batch.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(batch.record(), indent=1) + "\n")


# ── one run's steps ───────────────────────────────────────────────────────────

@dataclass
class Iteration:
    """What the open iteration has settled so far. Everything it settles is also written to disk."""

    number: int
    started: float
    #: The starting system this iteration measures, for one of a run's first iterations.
    baseline: Seed | None = None
    combined: Combined | None = None
    #: Who may be built on, which `begin` asks the pool rule for. None until it has; an empty pool
    #: would be a survival rule nobody chose.
    eligible: list[str] | None = None
    ledger: list[dict] = field(default_factory=list)
    #: The parent: the policy's answer, or the first valid one a proposal named.
    parent: str | None = None
    attempt: int = 0
    #: Every attempt that has ended, as the gates file records it.
    attempts: list[dict] = field(default_factory=list)
    #: The open attempt's rungs, its proposal and candidate, and what its gate arguments are.
    results: list = field(default_factory=list)
    read: dict | None = None
    arguments: dict = field(default_factory=dict)
    inherited: str | None = None
    seed: Seed | None = None
    profile: Profile | None = None
    #: A candidate a stopped run left written, and the rungs it had passed, both from disk.
    written: dict | None = None
    passed_before: list = field(default_factory=list)


class Driver:
    """One run, as the steps the coordinator calls: one iteration, split where the node is needed.

    An iteration opens with `begin`, then `propose` runs the proposer and the gates that need no GPU
    node. Its profile names the build stages it needs, each run by `build`, and `smoke` asks the
    candidate one question. A failure at the build or the smoke question is followed by `repair`,
    which spends one attempt of the same budget the node-free gates spend and leaves the new
    candidate needing its build and smoke again. When the budget is spent, `reject` gives the
    iteration's rejected row.

    Evaluation is two steps, because the coordinator runs them as two phases: `answer` has the worker
    array answer every question and grades nothing, and `grade` judges the answers on disk and gives
    the row. `record` writes whichever row the iteration ended with.

    A step returns whether the candidate passed. Anything it raises is not a result: it stops the
    coordinator with its traceback.

    **The run directory is the state.** This object holds only what the open iteration has computed,
    so a driver made again from the directory continues where the last one stopped: a written
    candidate is gated rather than proposed again, and a build or smoke pass the gates file records
    for that same file is kept.
    """

    def __init__(self, experiment: dict, manifest: dict, run_dir: Path, workspace: Workspace,
                 iterations: int, start: int, propose: Callable[..., bool] | None,
                 evaluate: Callable[..., Any] | None,
                 gate_arguments: Callable[..., dict] | None) -> None:
        self.experiment = experiment
        self.manifest = manifest
        self.run_dir = Path(run_dir)
        self.workspace = workspace
        self.propose_candidate = propose or propose_candidate
        self.evaluate_candidate = evaluate or evaluate_candidate
        self.gate_arguments = gate_arguments or _gate_arguments
        self.objectives = manifest.get("objectives", [])
        self.attempts_allowed = manifest.get("loop", {}).get("repair_attempts", 5)
        self.sizes = sampling.Sizes.from_experiment(experiment)
        self.policy = (manifest.get("loop") or {}).get("parent_choice",
                                                       parent_selection.DEFAULT_POLICY)
        parent_selection.defers(self.policy)     # refuse an unknown one before anything is spent
        # **Every substrate the run starts from is measured before any of them is built on.** They
        # take the first iterations in the order they are declared.
        self.seeds = seeds_of(experiment)
        self.end = iterations + len(self.seeds)
        self.next = start
        self.current: Iteration | None = None

    @property
    def name(self) -> str:
        return self.run_dir.name

    def done(self) -> bool:
        """Whether every iteration this run was asked for has a row."""
        return self.next >= self.end

    def measuring_a_seed(self) -> bool:
        """Whether the open iteration measures a starting system, which has no candidate to gate."""
        return self.current is not None and self.current.baseline is not None

    # ── opening an iteration ──────────────────────────────────────────────────

    def begin(self) -> None:
        """Open the next iteration: its questions, who may be built on, and the proposer's feedback.

        The questions and the parent are decided per iteration rather than per candidate, because
        every child of one iteration is scored on the same questions and offered the same parents.
        """
        number = self.next
        if number < len(self.seeds):
            self.current = Iteration(number=number, started=time.time(),
                                     baseline=self.seeds[number])
            return

        experiment, manifest = self.experiment, self.manifest
        batch = _train_batch(experiment, manifest, self.sizes, number)
        if batch is not None:
            _write_batch(self.run_dir, batch)
        combined = combined_set.build(experiment, batch,
                                      out=self.run_dir / "sets" / f"iter_{number:03d}.json")
        ledger = read_ledger(self.run_dir)
        # **Survival first, then choice.** Who may be built on is the frontier's answer, live against
        # the population as it stands; which of them this iteration explores is the policy's.
        eligible = parent_selection.eligible_parents(ledger, self.objectives)
        it = Iteration(number=number, started=time.time(), combined=combined, eligible=eligible,
                       ledger=ledger)
        if not parent_selection.defers(self.policy):
            it.parent = parent_selection.choose_parent(self.policy, eligible, ledger,
                                                       seed=(manifest.get("agent") or {}).get("seed"))

        # What the proposer is asked to improve: the train splits, and never a validation split that
        # is not also trained on.
        if combined is not None:
            self.workspace.write_questions(combined_set.train_questions(
                combined, out=self.run_dir / "sets" / f"iter_{number:03d}_train.json"))
        write_feedback(self.workspace.root / "feedback.md", ledger, number,
                       substrates={row["candidate"]: substrate_of(ledger, row["candidate"])
                                   for row in ledger},
                       parent_source=_source_of(self.workspace, it.parent),
                       objectives=self.objectives, parent=it.parent,
                       eligible=eligible if parent_selection.defers(self.policy) else None)

        self.current = it
        self._restore()

    def _restore(self) -> None:
        """Take up what a stopped run's gates file says about the open iteration.

        Its ended attempts stay spent and stay on record. An attempt that was still open, or that had
        passed and was being evaluated, is taken up again with the rungs it passed for the same file.
        A written candidate whose attempt ended in failure is not gated again; the next attempt
        proposes. An attempt recorded without its candidate's digest cannot be matched to the file on
        disk, so the file is gated as the next attempt.
        """
        it = self.current
        path = self.workspace.root.parent / "gates" / f"iter_{it.number:03d}.json"
        history = (json.loads(path.read_text()).get("history") or []) if path.is_file() else []
        written = self.workspace.read_proposal(it.number)
        if not history:
            it.written = written
            return
        last = history[-1]
        if last.get("open") or last.get("passed"):
            it.attempts, it.attempt = history[:-1], last["attempt"] - 1
            it.written = written
            if written is not None:
                it.passed_before = _passed_on_disk(last, written["candidate"])
            return
        it.attempts, it.attempt = history, last["attempt"]
        same = written is not None and last.get("candidate_sha256") == _sha256(written["candidate"])
        it.written = None if same else written

    # ── proposing, and the gates that need no node ────────────────────────────

    def propose(self) -> bool:
        """Attempt until a candidate passes the node-free gates. False when the budget is spent.

        **A stopped run resumes at the candidate it has, not at the proposer.** A candidate already
        written for this iteration is gated as its first attempt, which costs seconds, rather than
        asking forty minutes of proposing to reproduce it.
        """
        it = self.current
        while it.attempt < self.attempts_allowed:
            it.attempt += 1
            it.results, it.read, it.profile = [], None, None
            carried: list = []
            if it.written is not None:
                read, carried = it.written, it.passed_before
                it.written, it.passed_before = None, []
                print(f"  iter {it.number:03d}: a candidate is already written, so it is gated "
                      f"rather than proposed again")
            else:
                read = self._ask_the_proposer()
                if read is None:
                    continue
            if self._gate_without_the_node(read, carried):
                return True
        return False

    def _ask_the_proposer(self) -> dict | None:
        """The proposal and candidate this attempt produced, or None with the attempt closed."""
        it = self.current
        try:
            produced = self.propose_candidate(
                workspace=self.workspace, iteration=it.number, attempt=it.attempt,
                config={**self.manifest.get("loop", {}).get("proposer", {}),
                        "attempts_allowed": self.attempts_allowed,
                        "choose_parent": parent_selection.defers(self.policy)})
        except ProposerUnavailable:
            # The plan's usage limit: not the proposer's failure, so no attempt is spent on it. The
            # run stops here with its record intact.
            raise
        except Exception as failure:                           # noqa: BLE001
            self._close(_failed("propose", f"{type(failure).__name__}: {failure}"))
            return None
        if not produced:
            self._close(_failed("propose", "the proposer produced nothing"))
            return None
        read = self.workspace.read_proposal(it.number)
        if read is None:
            self._close(_failed("propose", "the proposer reported success but wrote no "
                                           "candidate.py"))
        return read

    def _gate_without_the_node(self, read: dict, carried: list) -> bool:
        """Anchor the parent, settle the skills, and run the node-free gates on one candidate.

        **A deferred policy is answered by the proposal**, so the parent is resolved once per attempt
        from what was written, and everything that hangs off it is resolved with it: the build the
        candidate inherits, its repertoire, and its lineage. The first attempt that names a valid
        parent fixes it for the iteration; a later one naming another is refused and repairs.

        `carried` is the build and smoke rungs a stopped run passed for this same file, kept rather
        than run again.
        """
        it = self.current
        it.read = read
        if parent_selection.defers(self.policy):
            try:
                it.parent = parent_selection.parent_from_proposal(read["proposal"], it.eligible,
                                                                  frozen=it.parent)
            except parent_selection.PolicyError as refusal:
                self._close(_failed("parent", str(refusal)))
                return False
        it.inherited = inherited_build(it.ledger, it.parent)
        it.seed = seed_of(self.experiment, it.ledger, it.parent)
        # Before anything reads them: the gate and the evaluation both read the effective skills,
        # and a repertoire settled by one of its readers would hand the other a different agent.
        skill_set.materialise(self.workspace.iteration_dir(it.number) / "candidate.py",
                              _candidate_dir(self.workspace, it.parent),
                              iteration=it.number, parent=it.parent)
        it.arguments = self.gate_arguments(self.experiment, self.manifest, read["candidate"],
                                           seed=it.seed, inherited=it.inherited)
        gates = node_free_gates(read["candidate"], proposal=read["proposal"],
                                import_timeout_s=it.arguments.get("import_timeout_s",
                                                                  IMPORT_TIMEOUT_S))
        it.results = list(gates["results"])
        if not gates.passed:
            self._close()
            return False

        if read["proposal"].get("rebuild"):
            if it.arguments.get("build_runner") is None:
                raise ValueError(
                    f"{self.experiment.get('id')!r} declares no corpus to build from, and "
                    f"iter_{it.number:03d}'s proposal asks for a rebuild. A rebuild that is not run "
                    f"would leave the candidate scored on a build it did not make.")
            try:
                it.profile = classify(read["proposal"], read["candidate"])
            except Exception as failure:                       # noqa: BLE001
                self._close(_failed("build", f"the build could not be described: "
                                             f"{type(failure).__name__}: {failure}"))
                return False
        it.results += carried
        self._write_open()
        return True

    # ── the node's steps ──────────────────────────────────────────────────────

    def pending_stages(self) -> list[tuple[str, str | None]]:
        """The build stages the open candidate still needs, each with the node mode it needs."""
        it = self.current
        if it is None or it.baseline is not None or it.profile is None:
            return []
        done = {result.get("stage") for result in it.results
                if result.get("gate") == "build" and result.get("ok")}
        return [(stage, mode) for stage, mode in it.profile.stages() if stage not in done]

    def build(self, stage: str) -> bool:
        """Run one stage of the candidate's build on the node. Whether it passed."""
        it = self.current
        execution = None
        if stage == "index":
            # The index stage builds the execution its own deriving stage created.
            derived = [result["build_id"] for result in it.results
                       if result.get("gate") == "build" and result.get("stage") == "derive"
                       and result.get("ok")]
            if not derived:
                raise RuntimeError(f"iter_{it.number:03d} reached its index stage with no passed "
                                   f"deriving stage to take the build execution from")
            execution = derived[-1]
        rungs = build_gates(it.read["candidate"], it.arguments["build_runner"], stage,
                            execution=execution)
        digest = _sha256(it.read["candidate"])
        for rung in rungs:
            rung["candidate_sha256"] = digest
        it.results += rungs
        if all(rung["ok"] for rung in rungs):
            self._write_open()
            return True
        self._close()
        return False

    def smoked(self) -> bool:
        """Whether the open candidate holds a valid smoke pass: this file, against this build."""
        it = self.current
        if it.baseline is not None:
            return True
        digest, attached = _sha256(it.read["candidate"]), self._built().built
        return any(result.get("gate") == "smoke" and result.get("ok")
                   and result.get("candidate_sha256") == digest
                   and result.get("build_id") == attached for result in it.results)

    def smoke(self) -> bool:
        """Ask the candidate the smoke question, against the build it will be evaluated on.

        Raises `KeyError` when the gate arguments carry no agent or no question: no candidate is
        evaluated without a smoke pass. The model server being unreachable raises
        `InfrastructureFailure`: nothing was learned about the candidate.
        """
        it = self.current
        factory, question = it.arguments["agent_factory"], it.arguments["smoke_question"]
        attached = self._built().built
        attempt = sum(result.get("gate") == "smoke" for result in it.results) + 1
        out = self.workspace.root.parent / "gates" / f"iter_{it.number:03d}_smoke_{attempt}"
        result = timed(lambda: gate_smoke(lambda: factory(attached), question, out))
        result.update(candidate_sha256=_sha256(it.read["candidate"]), build_id=attached)
        it.results.append(result)
        if result["ok"]:
            self._write_open()
            return True
        self._close()
        return False

    def repair(self) -> bool:
        """One more attempt after a failure at the build or the smoke question.

        The failure has already been written for the proposer. Returns what `propose` returns.
        """
        return self.propose()

    # ── ending an iteration ───────────────────────────────────────────────────

    def reject(self) -> dict:
        """The row for an iteration whose candidate spent its whole repair budget."""
        it = self.current
        last = Gates(it.attempts[-1]) if it.attempts else None
        stopped = last.stopped if last is not None else None
        return _row(it.number, it.parent, None, Status.REJECTED, self.attempts_allowed,
                    it.started, self.manifest,
                    gate_reason=(stopped or {}).get("reason", "no reason was recorded"),
                    candidate_dir=self.workspace.iteration_dir(it.number))

    def answer(self) -> None:
        """Have the worker array answer every question for the open candidate or starting system.

        Grades nothing. Whatever the answering raises is raised.
        """
        it = self.current
        if it.baseline is not None:
            seed = it.baseline
            candidate, build_id, representation = seed.agent_class, seed.build_id, seed.representation
            agent = {**(self.experiment.get("agent") or {}), "class": seed.agent_class}
            questions = combined_set.build(
                self.experiment, None,
                out=self.run_dir / "sets" / f"iter_{it.number:03d}.json").path
        else:
            it.attempts.append(self._entry(Gates(passed=True, results=it.results)))
            _write_gates(self.workspace, it.number, it.attempts)
            candidate = it.read["candidate"]
            build_id = _evaluation_build(self._built().built, it.inherited, it.seed)
            representation = it.seed.representation
            agent = self.experiment.get("agent", {})
            questions = it.combined.path if it.combined else self.experiment["_questions"]
        answer_candidate(candidate=candidate, out=_results_dir(self.run_dir, it.number),
                         questions=questions, build_id=build_id, agent=agent,
                         representation=representation,
                         question_timeout_s=self.manifest["evaluation"]["question_timeout_s"])

    def grade(self) -> dict:
        """Judge the answers `answer` left on disk. Returns the iteration's row.

        Whatever the grading raises is raised.
        """
        it = self.current
        if it.baseline is not None:
            return _baseline_row(self.experiment, self.manifest, self.run_dir, self.workspace,
                                 self.evaluate_candidate, self.sizes,
                                 seed=it.baseline, iteration=it.number)
        gates = self._built()
        built_view = self.workspace.show_build(f"iter_{it.number:03d}", gates.built_at)
        return _evaluate(self.experiment, self.manifest, self.run_dir, it.number, it.parent,
                         it.read, it.attempt, it.started, self.evaluate_candidate, seed=it.seed,
                         built=gates.built, built_at=gates.built_at,
                         built_wall_s=gates.built_wall_s,
                         built_view=built_view,
                         inherited=it.inherited, combined=it.combined)

    def record(self, row: dict) -> None:
        """Write the row and move the run on to its next iteration."""
        it = self.current
        _record(self.run_dir, row, self.objectives)
        _update_frontier(self.run_dir, self.objectives)
        self.next = it.number + 1
        self.current = None

    # ── the gates record ──────────────────────────────────────────────────────

    def _built(self) -> Gates:
        return Gates(passed=False, results=self.current.results)

    def _close(self, failure: GateResult | None = None) -> None:
        """End the open attempt as failed, write it down, and tell the proposer why."""
        it = self.current
        if failure is not None:
            it.results.append(failure)
        gates = Gates(passed=False, results=it.results)
        it.attempts.append(self._entry(gates))
        _write_gates(self.workspace, it.number, it.attempts)
        write_repair_note(self.workspace.root / "feedback.md", gates, it.attempt,
                          self.attempts_allowed)

    def _write_open(self) -> None:
        """Write the attempts so far with the open one last, so a stopped run keeps its passes."""
        it = self.current
        _write_gates(self.workspace, it.number,
                     [*it.attempts, {**self._entry(Gates(passed=False, results=it.results)),
                                     "open": True}])

    def _entry(self, gates: Gates) -> dict:
        """One attempt as the gates file records it, with its candidate's digest when it wrote one."""
        it = self.current
        digest = ({"candidate_sha256": _sha256(it.read["candidate"])}
                  if it.read is not None and Path(it.read["candidate"]).is_file() else {})
        return {"attempt": it.attempt, **gates, **digest}


def _failed(gate: str, reason: str) -> GateResult:
    from evosearch.loop.outcome import failed

    return failed(gate, reason)


def _sha256(path: Path | str) -> str:
    """The candidate file's digest: a pass recorded for it is valid while this is unchanged."""
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _passed_on_disk(attempt: dict, candidate: Path) -> list:
    """The rungs an attempt in a stopped run's record passed for this same candidate file.

    Only the rungs stamped with this file's digest: a pass for an earlier file says nothing about this
    one. Every build, index and smoke rung is stamped when it runs.
    """
    digest = _sha256(candidate)
    return [GateResult(result) for result in attempt.get("results") or []
            if result.get("ok") and result.get("candidate_sha256") == digest]


def is_seed(row: dict) -> bool:
    """Whether this row is one a run started from, rather than one it produced.

    A property of the row, because a run may start from several substrates and only the first of them
    could ever have been recognised by its id.
    """
    return bool(row.get("seed"))


def substrate_of(ledger: list[dict], candidate: str | None) -> str | None:
    """Which substrate a candidate came from, followed back through its parents.

    The same walk `inherited_build` makes, and for the same reason: a lineage's origin is a fact about
    where it began, so it is read from the row that began it rather than copied onto every descendant
    where two copies could drift apart. A candidate's own representation is a different question and
    is whatever it declares.
    """
    rows = {row.get("candidate"): row for row in ledger}
    for _ in range(len(rows) + 1):
        row = rows.get(candidate)
        if row is None:
            return None
        if row.get("seed"):
            return str(row["seed"])
        candidate = row.get("parent")
    return None


def seed_of(experiment: dict, ledger: list[dict], candidate: str | None) -> Seed:
    """The starting system a candidate descends from.

    **What a lineage's build and representation are read off.** A run beginning from several
    substrates has no single answer to "which build is this run pointed at", so a descendant's is its
    own seed's, found by the walk `substrate_of` makes. A run beginning from one takes the same path
    and arrives at the only seed there is.

    Raises rather than falling back on the experiment. A row whose lineage reaches no seed is a ledger
    that cannot say which corpus its candidate was written against, and attaching it to some other
    substrate's build would answer a question about one system with an index built for another.

    **A candidate with no parent is the one exception, and only where there is nothing to choose
    between.** Nothing survived to be built on — a baseline whose evaluation failed leaves an empty
    pool — so the candidate descends from no lineage. A run starting from one substrate has a single
    answer to what it was written against; a run starting from several has none, and guessing is the
    thing this raises over.
    """
    seeds = seeds_of(experiment)
    if candidate is None:
        if len(seeds) == 1:
            return seeds[0]
        raise InfrastructureFailure(
            f"a candidate with no parent cannot be attached to one of {len(seeds)} starting "
            f"substrates, and its build and representation are its seed's. Nothing was eligible to "
            f"be built on, which is the thing to look at.")

    substrate = substrate_of(ledger, candidate)
    for seed in seeds:
        if seed.substrate == substrate:
            return seed
    raise InfrastructureFailure(
        f"{candidate} traces back to substrate {substrate!r}, which this experiment does not start "
        f"from. It starts from {', '.join(repr(s.substrate) for s in seeds)}, and a candidate's build "
        f"and representation are its seed's.")


def inherited_build(ledger: list[dict], parent: str | None) -> str | None:
    """The build the nearest ancestor made, or None when no ancestor made one.

    **What a candidate that builds nothing attaches to.** It inherits its parent's representation, and
    with it the description of a corpus the parent laid out — so the corpus it needs is the parent's,
    and the tools it was handed read that one. A line in which nothing ever built gets None, and its
    seed's build is then the right answer.

    Walks parent to parent, which terminates because a parent is always an earlier iteration.

    Public because scoring a finished run against the held-out sets has to attach a candidate to the
    same build the loop scored it on, and answering that by any other route would be a second rule
    about which index a candidate belongs to.
    """
    rows = {row.get("candidate"): row for row in ledger}
    for _ in range(len(rows) + 1):
        row = rows.get(parent)
        if row is None:
            return None
        if row.get("build_id"):
            return row["build_id"]
        parent = row.get("parent")
    return None


def _evaluate(experiment: dict, manifest: dict, run_dir: Path, iteration: int, parent: str | None,
              read: dict, attempt: int, started: float,
              evaluate: Callable[..., Any], seed: Seed, built: str | None = None,
              built_at: str | None = None, built_wall_s: float | None = None,
              built_view: str | None = None,
              inherited: str | None = None, combined: Combined | None = None) -> dict:
    """Score one candidate. Returns its evaluated row; whatever the evaluation raises is raised.

    Three answers to "which build is this scored against", in order. `built` is what this candidate's
    own build gate built, and it comes first because a candidate scored against any other build is
    being asked about a change it was not allowed to make. `inherited` is what its nearest ancestor
    built, which is the corpus a candidate that built nothing was written against — see
    `inherited_build`. The seed's build is last, for a line in which nothing ever built.

    `built_at` is where this candidate's build went, which is ours and is at the project root.
    `built_view` is where the readable part of it was copied inside the workspace, and is what the
    proposer is told about — see `Workspace.show_build`.

    **`seed` is the last of the three, and is this lineage's rather than the run's.** A run beginning
    from several substrates has no build of its own to fall back on, and the one a candidate belongs
    to is the one its line started from.
    """
    attached = _evaluation_build(built, inherited, seed)
    result = evaluate(candidate=read["candidate"], out=_results_dir(run_dir, iteration),
                      questions=combined.path if combined else experiment["_questions"],
                      key=experiment["_key"],
                      judge=experiment["_judge"],
                      build_id=attached,
                      harness=f"iter_{iteration:03d}", agent=experiment.get("agent", {}),
                      representation=seed.representation,
                      question_timeout_s=manifest["evaluation"]["question_timeout_s"])

    _show_the_proposer(combined, run_dir, iteration, read["dir"])
    return _row(iteration, parent, read["proposal"], Status.EVALUATED, attempt, started,
                manifest, result=result, built=built, built_at=built_at, combined=combined,
                candidate_dir=read["dir"], build_wall_s=build_cost(attached),
                build_gate_wall_s=built_wall_s, built_view=built_view)


def _evaluation_build(built: str | None, inherited: str | None, seed: Seed) -> str:
    """The build a candidate is evaluated against: its own, its nearest ancestor's, or its seed's."""
    return built or inherited or seed.build_id


def _results_dir(run_dir: Path, iteration: int) -> Path:
    """Where one iteration's evaluation writes. **Outside the workspace, always.**

    Everything an evaluation produces is per question and covers every split at once, so the
    directory it is given decides whether the validation splits are readable by the proposer. It is
    given this one, and `_show_the_proposer` copies the train splits' part of it in.

    Derived from the run and the iteration rather than passed around, because `answers_present`
    reads the same path to decide whether the shard array has already run — a resumed run has to
    look where the answers actually are.
    """
    return Path(run_dir) / "eval" / f"iter_{iteration:03d}"


def _show_the_proposer(combined: Combined | None, run_dir: Path, iteration: int,
                       candidate_dir: Path) -> None:
    """Put the train splits' results where the proposer reads them.

    Nothing to do without a split map: an experiment evaluating one set has nothing to keep back,
    and the results are then simply outside the workspace and named by the ledger.
    """
    if combined is None:
        return
    combined_set.proposer_view(combined, _results_dir(run_dir, iteration), candidate_dir / "eval")


# ── rows ──────────────────────────────────────────────────────────────────────

def _require_finished_build(experiment: dict, build_id: str) -> None:
    """Raise when the build a candidate attaches to is not there: providing it is ours, and the
    smoke question would otherwise fail the candidate for it."""
    described = experiment.get("_build") or []
    if not described:
        return
    # `_build` holds execution directories, `builds/<build_id>/<build_exec_id>`, and `build_id` is a
    # reference of the same shape.
    directory = described[0].parent.parent / build_id
    if not (directory / "build_manifest.json").is_file():
        raise FileNotFoundError(f"{build_id} names no finished build at {directory}")


def _gate_arguments(experiment: dict, manifest: dict, candidate: Path, seed: Seed,
                    inherited: str | None = None) -> dict:
    """What the gates need, in one place: the node-free rungs, the build and the smoke question.

    The smoke gate is the reason this exists: it needs an agent built from *this* candidate and one
    real question, and the loop refuses to evaluate a candidate without both.

    `inherited` is the build a candidate that does not rebuild attaches to.

    **The smoke question attaches to the build the evaluation will use**, which is the candidate's
    nearest ancestor's, or its lineage's seed where no ancestor built one: a candidate inherits its
    parent's representation, and with it indices only the parent's build wrote.
    """
    from evosearch.eval.runner import load_agent
    from evosearch.loop.rebuild import make_build_runner

    loop = manifest.get("loop", {})
    agent = experiment.get("agent", {}) or {}
    attached = inherited or seed.build_id
    _require_finished_build(experiment, attached)

    return {
        "import_timeout_s": loop.get("import_timeout_s", 300),
        # Only used when the proposal declares `rebuild`; None when the experiment describes no
        # corpus to build from, where the loop refuses a proposal that asks for a rebuild.
        "build_runner": make_build_runner(experiment, manifest,
                                          candidate_id=Path(candidate).parent.name,
                                          candidate_path=candidate,
                                          namespace=str(manifest.get("run_id") or "")),
        # The same model, turn budget, conversation and generation settings the real evaluation
        # uses, so passing here says something about the run that follows rather than about a
        # cheaper version of it.
        # Given the build the gates want it attached to, which is the one this candidate just made
        # when it made one. Falling back to the one it inherits is what a candidate that builds
        # nothing runs against, and is also what the evaluation does.
        "agent_factory": lambda built=None: load_agent(
            str(candidate), built or attached, representation=seed.representation,
            **agent_settings(agent)),
        "smoke_question": {"id": "smoke", "question": loop["smoke_question"]},
    }


def _skill_transitions(candidate_dir: Path | None) -> dict:
    """What this candidate did to the repertoire it inherited, from the record beside it.

    Carried onto the row because the loop knows it exactly at the time, and working it out later by
    comparing bodies would be reconstructing something that was never in doubt. The bodies stay in
    the record; what travels is which names moved and how large the repertoire became.
    """
    record = skill_set.read(candidate_dir) if candidate_dir else None
    if record is None:
        return {}
    return {name: record[name] for name in
            ("inherited", "added", "modified", "dropped", "n_skills", "body_tokens")}


def build_cost(build_id: str | None) -> float | None:
    """What the substrate a candidate ran against cost to build, or None when nothing measured it.

    Read from that build's own record rather than carried down the lineage, so a candidate that
    built nothing and the candidate that built what it attached to report one number by one route.
    A build with no measurement is reported as unmeasured rather than as free, which is what keeps
    it off a frontier it was never placed on.

    Public because scoring a finished run against the held-out sets has to say what the candidate it
    scored cost, and answering that another way would be a second rule about what a build costs.
    """
    from evosearch.ingest import manifest as manifest_module
    from evosearch.representations.base import BUILD_ROOT

    return manifest_module.build_wall_s(BUILD_ROOT / build_id) if build_id else None


def _metrics(manifest: dict, result: Any, combined: Combined | None,
             build_wall_s: float | None) -> dict[str, Any]:
    """Every number about this candidate: what the evaluation produced, how each split scored, and
    what the substrate it ran against cost to build.

    **Empty for a candidate that was never evaluated.** A rejected row carrying a metrics dict is a
    row the frontier believes it can rank.
    """
    if result is None:
        return {}
    return {**dict(getattr(result, "metrics", {}) or {}),
            **_split_metrics(experiments.roles_of(manifest), result, combined,
                             manifest["objectives"]),
            "build_wall_s": build_wall_s}


def _row(iteration: int, parent: str | None, proposal: dict | None, status: Status,
         attempts: int, started: float, manifest: dict, result: Any = None,
         gate_reason: str | None = None, built: str | None = None,
         built_at: str | None = None, combined: Combined | None = None,
         candidate_dir: Path | None = None, build_wall_s: float | None = None,
         build_gate_wall_s: float | None = None, built_view: str | None = None,
         seed: Any = None) -> dict:
    row = {
        "iter": iteration,
        "candidate": f"iter_{iteration:03d}",
        "parent": parent,
        # **What a lineage started from, said once, where it starts.** A descendant's substrate is
        # read back through its parents rather than copied onto it, so the two can never disagree —
        # and a candidate that builds its own representation has still come from one substrate.
        "seed": seed.substrate if seed is not None else None,
        "theme": (proposal or {}).get("theme"),
        "rebuild": (proposal or {}).get("rebuild"),
        "status": status.value,
        "attempts": attempts,
        "metrics": _metrics(manifest, result, combined, build_wall_s),
        "gate_reason": gate_reason,
        # Beside `metrics` rather than in it: metrics are numbers an objective can be declared over,
        # and this is a count per skill per split. The run summary reads it; `feedback.md` does not,
        # because its projection names the fields that may reach the proposer and this is not one.
        "skills_activated": _activations(result, combined),
        "skills": _skill_transitions(candidate_dir),
        "per_question": str(getattr(result, "val_path", "") or "") or None,
        # The id is what a later candidate attaches to. The directory is ours, at the project root,
        # with every measurement in it; `build_view` is the reading of it that was put in the
        # workspace, and the only one of the two a proposer is ever given.
        "build_id": built,
        "build_dir": built_at,
        "build_view": built_view,
        # The ladder's own timing of the build rung, beside the cost in `metrics` that the build
        # recorded for itself. Kept as a check between two measurements of one interval, and outside
        # `metrics` because it is not an axis anything is selected on.
        "build_gate_wall_s": build_gate_wall_s,
        "shards_missing": list(getattr(result, "shards_missing", []) or []),
        "wall_s": round(time.time() - started, 1),
        "git_commit": manifest.get("code_commit") or manifest.get("git_commit"),
    }
    return row


def _check_baseline_reuse(experiment: dict) -> None:
    """Refuse a frozen baseline for a run that starts from more than one substrate.

    Reuse carries one measured starting system across. The others would go unmeasured and the
    population would be short of them, with nothing recording that it happened — so it is refused
    rather than applied to whichever seed happens to come first.
    """
    seeds = seeds_of(experiment)
    if experiment.get("baseline_from") and len(seeds) > 1:
        raise ValueError(
            f"{experiment.get('id')!r} starts from {len(seeds)} substrates and names "
            f"`baseline_from`, which carries one measured starting system across. The others would "
            f"go unmeasured and the population would be short of them.")


def _references(experiment: dict) -> dict:
    """Where each substrate's reference is read from, keyed by the substrate it describes.

    Beside the experiment's own skill, under the substrate's name, so a run declaring several has one
    file per substrate and a run declaring one has the same arrangement with one entry in it.
    """
    directory = Path(experiment["_dir"])
    shared = Path(directory).parent / "common"
    found = {}
    for seed in seeds_of(experiment):
        # The experiment's own first, so one can say something its substrate's general account does
        # not; the shared one otherwise, so a substrate is described once for every run that uses it.
        for candidate in (directory / f"REFERENCE.{seed.substrate}.md",
                          directory / "REFERENCE.md",
                          shared / f"REFERENCE.{seed.substrate}.md"):
            if candidate.is_file():
                found[seed.substrate] = candidate
                break
    return found


def _baseline_row(experiment: dict, manifest: dict, run_dir: Path, workspace: Workspace,
                  evaluate: Callable[..., Any], sizes: sampling.Sizes,
                  seed: Any, iteration: int = 0) -> dict:
    """Iteration 0 is the seed harness: the plain agent, or the one the experiment names.

    A baseline run is an ordinary run that stops here, which is why this writes the same row shape as
    every other iteration. Re-running "the same" baseline gives a different number each time, so it is
    run once and this row is reused as iteration 0 of later runs — that is what freezing it means.

    `agent.class` is how an arm whose seed is not the plain agent says so. `raw_files` is the one that
    needs it: it has no search tool, so several of the plain agent's rules describe equipment it was
    never handed. Left unnamed, its baseline would measure the corpus tree through a prompt written
    for a search box, and the arm's number would carry that instead of the tree.

    Naming a class also drops `representation`, which is right: `load_agent` passes it only to the
    plain agent, because an agent that names its own representation has chosen one. `evo doctor`
    checks the two agree before a run starts.

    **Evaluated on the whole train split and scored on a batch of it.** The whole split because the
    seed is measured once and reused, so the fuller number is worth what it costs here and costs
    nothing later. A batch because every other row is a batch, and `train_quality` is a column the
    proposer reads down — see `combined.narrowed`. The full-split figures go on the row under their
    own names, as a diagnostic that is never an objective.
    """
    started = time.time()
    out = _results_dir(run_dir, iteration)
    agent = {**(experiment.get("agent") or {}), "class": seed.agent_class}
    named = f" ({seed.agent_class.rpartition(':')[2]})" if seed.agent_class else ""
    theme = {"theme": f"the {seed.substrate} starting system, unchanged{named}"}
    combined = combined_set.build(experiment, None,
                                  out=run_dir / "sets" / f"iter_{iteration:03d}.json")
    batch = _train_batch(experiment, manifest, sizes, iteration)
    if batch is not None:
        _write_batch(Path(run_dir), batch)
    scored = combined_set.narrowed(combined, batch)
    result = evaluate(candidate=seed.agent_class, out=out, questions=combined.path,
                      key=experiment["_key"], judge=experiment["_judge"],
                      build_id=seed.build_id, harness=f"iter_{iteration:03d}",
                      agent=agent, representation=seed.representation,
                      question_timeout_s=manifest["evaluation"]["question_timeout_s"])

    # The batch's rows, not the whole split's: the proposer reads the same amount about iteration 0
    # as about every iteration after it.
    workspace.write_questions(combined_set.train_questions(
        scored, out=run_dir / "sets" / f"iter_{iteration:03d}_train.json"))
    _show_the_proposer(scored, run_dir, iteration,
                       workspace.iteration_dir(iteration, make=True))
    # The seed carries no skills, and iteration 1 inherits from it. Written rather than left absent,
    # so that within a run a missing record always means the same thing.
    skill_set.write_empty(workspace.iteration_dir(iteration, make=True), iteration=iteration)
    row = _row(iteration, None, theme, Status.EVALUATED, 1, started, manifest, result=result,
               combined=scored, candidate_dir=workspace.iteration_dir(iteration),
               build_wall_s=build_cost(seed.build_id), seed=seed)
    if batch is not None:
        row["metrics"].update(_whole_train_split(experiment, result, combined))
    return row


def _whole_train_split(experiment: dict, result: Any,
                       combined: Combined) -> dict[str, float | None]:
    """The seed's train figures over the whole split, named apart from the ones on the batch.

    **A diagnostic and never an objective.** Only iteration 0 carries these, so an objective declared
    over one of them would be missing from every later row, which `evo doctor` and `_comparable` both
    refuse — which is why none of these names is in `METRIC_NAMES`.
    """
    apart = _rows_by_split(getattr(result, "val_path", None) if result else None, combined)
    if apart is None:
        return {}
    scored = combined_set.scores(apart)
    train = experiments.splits_for(experiment, experiments.TRAIN)
    everything = {**scored, **combined_set.macro(scored, train, "train_quality")}
    wanted = tuple(f"{split}_" for split in train)
    return {f"{name}_whole_split": value for name, value in everything.items()
            if name.startswith(wanted) or name == "train_quality"}


def _split_metrics(experiment: dict, result: Any, combined: Combined | None,
                   objectives: list[dict]) -> dict[str, float | None]:
    """How each split scored, and `quality` — the mean of the fixed validation splits.

    These go on the row's `metrics` beside everything else the evaluation produced, for the same
    reason those do: an objective declared later needs no change here, and an old row simply has no
    value for an axis added since. **Declaring one of them as an objective is the only thing that
    makes it one** — the frontier reads what the experiment names and nothing else.

    Quality is the validation splits because the splits carry the protocol: the train batch rotates
    and selecting on it would put the sample's luck into the choice of parent. Every one of them,
    because a run selecting on one alone would be optimising part of its own benchmark.

    Results that cannot be read leave the numbers off the row instead of failing the iteration,
    because the accuracy the objectives use is recorded either way.
    """
    apart = _rows_by_split(getattr(result, "val_path", None) if result else None, combined)
    if apart is None:
        return {}
    scored = combined_set.scores(apart)
    train = experiments.splits_for(experiment, experiments.TRAIN)
    return {**scored,
            **combined_set.macro(
                scored, experiments.splits_for(experiment, experiments.VALIDATION), "quality"),
            # The same measurements taken on the splits the proposer is shown. Validation is what
            # selects, and a validation split of its own is never shown, so without these the
            # proposer would be told what the search optimises and given no reading of its own
            # candidate against it.
            **combined_set.macro(scored, train, "train_quality"),
            **combined_set.train_side(apart, train, _measured_objectives(objectives))}


def _reused_train_side(experiment: dict, manifest: dict,
                       run_dir: Path) -> Callable[[dict], dict]:
    """How a reused iteration 0 is read on this run's train splits, from that row's own results.

    The returned function raises when the row has no results file.
    """
    def measured(row: dict) -> dict:
        combined = combined_set.build(experiment, None, out=run_dir / "sets" / "iter_000.json")
        batch = _train_batch(experiment, manifest, sampling.Sizes.from_experiment(experiment), 0)
        apart = _rows_by_split(row.get("per_question"), combined_set.narrowed(combined, batch))
        if apart is None:
            raise ValueError(f"the reused iteration 0 has no results at {row.get('per_question')}")
        return combined_set.train_side(apart, experiments.splits_for(experiment, experiments.TRAIN),
                                       _measured_objectives(manifest["objectives"]))
    return measured


def _measured_objectives(objectives: list[dict]) -> list[str]:
    """The declared objectives the evaluation measures itself, in the order they are declared."""
    return [str(o["name"]) for o in objectives if o.get("name") in MEASURED]


def _activations(result: Any, combined: Combined | None) -> dict[str, dict[str, int]]:
    """Which skills the agent activated, per split.

    **Per split rather than one total**, because a drawn train batch rotates and a validation split
    does not: a skill activated more often this iteration may only have met more questions it suits.
    The validation count is the one two candidates can be compared on.

    On the row rather than in `val.json`, because a split is something only the loop knows — the
    evaluation is handed one questions file and never learns that it held several.
    """
    apart = _rows_by_split(getattr(result, "val_path", None) if result else None, combined)
    if apart is None:
        return {}
    counts: dict[str, dict[str, int]] = {}
    for split, split_rows in apart.items():
        activated: dict[str, int] = {}
        for row in split_rows:
            for name in row.get("skills_activated") or []:
                activated[name] = activated.get(name, 0) + 1
        if activated:
            counts[split] = dict(sorted(activated.items()))
    return counts


def _rows_by_split(val_path: Any, combined: Combined | None) -> dict[str, list[dict]] | None:
    """One candidate's per-question results, grouped by the split each question came from.

    None means **there is no results file** — a rejected candidate, or one whose evaluation never
    got that far. That is a candidate with no numbers, not an error, and the run goes on without
    them.

    Anything else raises. A file that is there but will not parse, and a scored question belonging
    to no split, are both the answers and the questions having gone out of step — which makes every
    number in that file suspect, and is the case the split map exists to catch. Returning None for
    those would turn the guard into a shrug.
    """
    if combined is None or not val_path:
        return None
    path = Path(val_path)
    if not path.is_file():
        return None
    return combined.split(json.loads(path.read_text()).get("rows") or [])


def _record(run_dir: Path, row: dict, objectives: list[dict]) -> None:
    _comparable(row, objectives)
    append_ledger(run_dir, row)


def _comparable(row: dict, objectives: list[dict]) -> None:
    """Refuse a result that cannot be compared on everything the run selects on.

    **A missing axis is not a bad score on that axis; it is an exemption from it.** `dominates`
    skips an axis where either side has no value, so a candidate with no `quality` is
    ranked on cost alone — and one that is cheap and fast then *dominates* every candidate that
    answered well, taking the whole frontier and becoming the parent of everything after it. If a
    run lost the number entirely, the search would quietly turn into pure cost minimisation and
    nothing would raise.

    So an evaluated candidate carries every declared objective or the run stops. What it cannot be
    is a candidate that competes in a shorter contest than the rest.

    Rejected rows are exempt: they have no metrics at all, and `scored` keeps them off the frontier
    for that reason rather than this one.
    """
    if row.get("status") != Status.EVALUATED.value:
        return

    metrics = row.get("metrics") or {}
    missing = [str(objective["name"]) for objective in objectives
               if objective.get("name") and metrics.get(objective["name"]) is None]
    if not missing:
        return
    raise InfrastructureFailure(
        f"{row.get('candidate')} was evaluated but has no value for {', '.join(missing)}, which "
        f"this run selects on. An axis a candidate has no value for drops out of every comparison "
        f"it is in, so this row would be ranked on the remaining axes alone and could take the "
        f"frontier from candidates measured on all of them. The evaluation is on disk; fix what did "
        f"not produce the number and resume.")


def _update_frontier(run_dir: Path, objectives: list[dict]) -> None:
    """Recompute after every row, and write it where anything can read it.

    **The frontier is never stored on a ledger row.** A `frontier: False` field waiting for a later
    write is a field that says `False` forever if the write is missed, and then `evo results` marks
    nothing and every candidate reads as dominated to whatever selects on it.

    Storing it is the mistake, not the missing write. A row on the frontier at iteration 3 may be
    dominated by iteration 8, so any stored answer is stale the moment a later candidate lands — and
    fixing it by rewriting earlier rows would break "appended, never rewritten", which is what makes a
    killed run's ledger readable. Both readers recompute from the rows instead.

    The frontier is a *validation* ranking, so nothing that reads this may call it a winner.
    """
    ledger = read_ledger(run_dir)
    front = frontier.pareto(ledger, objectives)
    (Path(run_dir) / FRONTIER).write_text(json.dumps({
        "frontier_on_val": front,
        "objectives": objectives,
        "axis_movement": frontier.axis_movement(ledger, objectives),
    }, indent=1) + "\n")


# ── helpers ───────────────────────────────────────────────────────────────────

#: Stripped from the copy of `gates.json` the proposer can read. **The same rule as the build
#: manifest**: timing is an experiment axis, not background information.
#:
#: `wall_s` is on every rung, stamped by `timed()`. On the build rung that number *is* the build
#: time, so it goes with `index_time_s`.
GATE_TIMING = ("wall_s", "index_time_s")


def _write_gates(workspace: Workspace, iteration: int, attempts: list[dict]) -> None:
    """Every rung of every attempt, twice: in full beside the run, and without timing inside it.

    The ledger keeps one reason — the one that stopped the last attempt. This keeps the rest: which
    rungs passed, how long each took, and what the earlier attempts failed on. That is the data behind
    "how often does the proposer need repairing, and on what".

    **Two copies, because the reasons and the timings have different audiences.** The proposer needs
    every gate's reason — that is what it repairs against. It must not be handed how long its own
    build took, for the same reason the build manifest is stripped.

    It never raises. A log that cannot be written must not be what fails an iteration.
    """
    record = {
        "passed": bool(attempts and attempts[-1].get("passed")),
        "attempts": len(attempts),
        "history": attempts,
    }
    try:
        # Ours, outside the workspace, with the timings the ladder's ordering is argued from.
        full = workspace.root.parent / "gates" / f"iter_{iteration:03d}.json"
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(json.dumps(record, indent=1, default=str) + "\n")
    except Exception:                                          # noqa: BLE001, S110
        pass
    try:
        directory = workspace.iteration_dir(iteration, make=True)
        (directory / "gates.json").write_text(
            json.dumps(_untimed(record), indent=1, default=str) + "\n")
    except Exception:                                          # noqa: BLE001, S110
        pass


def _untimed(record: dict) -> dict:
    """The same record with every timing removed, at any depth."""
    if isinstance(record, dict):
        return {k: _untimed(v) for k, v in record.items() if k not in GATE_TIMING}
    if isinstance(record, list):
        return [_untimed(v) for v in record]
    return record


def _candidate_dir(workspace: Workspace, candidate: str | None) -> Path | None:
    """One candidate's directory, by its id. None when there is no candidate — a run's first one.

    By id rather than by iteration number, because a parent is named and not counted: it is chosen
    from a frontier and is regularly not the iteration before.
    """
    if not candidate:
        return None
    return workspace.root / "candidates" / candidate


def _source_of(workspace: Workspace, candidate: str | None) -> Path | None:
    directory = _candidate_dir(workspace, candidate)
    if directory is None:
        return None
    path = directory / "candidate.py"
    return path if path.is_file() else None


def require_proposer() -> None:
    """The proposer's CLI, `claude` on PATH, before a run writes anything.

    Checked here rather than left to the first iteration because the failure is total and immediate:
    without the CLI every attempt of every iteration produces nothing, and the run's whole record would
    be identical rejections that say nothing about the experiment.
    """
    if shutil.which("claude") is None:
        raise RuntimeError(
            "the `claude` CLI is not on PATH. The proposer runs it as a subprocess, so it has to be "
            "installed and logged in on the machine the loop runs from. Run with iterations=0 for a "
            "baseline, or pass propose= explicitly.")
