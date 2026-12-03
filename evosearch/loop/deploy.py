"""System Porting: what an Evolution run developed, ported by a coding agent onto a baseline build of
another corpus. The Deploy stage.

    deploy.yaml                  the source run and candidate, the baseline build, the settings
    manifest.json                the same, resolved, beside the run
    workspace/                   the baseline as iter_000, its build's excerpt, the target corpus's
                                 descriptions, and the source run's history under references/
    deployment agent             writes iter_001: the baseline with the source's functionality
    skills, node-free gates      as for any candidate
    build                        iter_001's own on the target corpus when it rebuilds, the baseline
                                 build when it does not
    smoke                        hidden questions, run against that build
      anything failed → its operational reason in feedback.md, and the agent writes iter_001 again
    deployment.json              the finalized system: its file, its skills, its build, its runtime,
                                 and its diff against the source candidate

and later, separately, `evaluate_deployment`, which loads exactly that and starts no agent and no build.

**Everything it executes is Evolution's.** The coordinator drives a `DeployDriver` through the same
cycle as a run's `Driver`; the proposer, the skills, the gates, the build runner, the smoke gate and
the evaluation are the loop's own functions, and `rebuild` means what it means there, with the
baseline build as the parent's. What is new is which iteration exists — one — and what the agent is
told.

**The deployment agent reads the source run as it happened**, from that run's workspace: every
candidate with its proposal, skills, gates, build excerpt and evaluation rows, and the feedback the
run's own proposer read. Nothing outside the workspace comes across, so whatever the run was scored
on afterwards stays behind.

**It never sees a held-out question.** The sets `deploy.yaml` names as held out are looked for in the
whole workspace before the agent starts. The smoke questions live in `deploy.yaml` and the manifest
beside the workspace, and their answers and trajectories stay in `smoke/`. A smoke failure reaches the
agent as the exception the run raised, under the gate name `runtime`; a smoke pass reaches it as
nothing but a pass. A pass means the path the question exercised completed. It is not graded and no
tool is required of it.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable

from evosearch import experiment as experiments
from evosearch.corpus import CorpusSpec, in_project
from evosearch.experiment import Seed, judge_config
from evosearch.ingest import identity
from evosearch.loop import skills as skill_set
from evosearch.loop.build_profile import classify
from evosearch.loop.deploy_smoke import run_smoke
from evosearch.loop.evaluate import evaluate as evaluate_candidate
from evosearch.loop.feedback import write_repair_note
from evosearch.loop.gates import IMPORT_TIMEOUT_S, build_gates, node_free_gates
from evosearch.loop.outcome import GateResult, Gates, failed, passed
from evosearch.loop.propose import ProposerUnavailable, propose as propose_candidate
from evosearch.loop.rebuild import make_build_runner
from evosearch.loop.run import (Iteration, MANIFEST, _head, _references, _write_gates,
                                read_ledger, require_proposer, seed_of)
from evosearch.loop.workspace import (PROJECT, REFERENCES, Workspace, copy_history,
                                      corpus_descriptions)
from evosearch.representations.base import BUILD_ROOT

__all__ = ["load_spec", "prepare", "porting_task", "DeployDriver", "evaluate_deployment",
           "DEPLOY_RUNS", "SPEC", "RECORD", "RUNTIME", "PORTED_HISTORY", "DIFF"]

#: Where deployments are, one directory per `deploy_id`, apart from the runs they port.
DEPLOY_RUNS = Path("runs") / "deploy"

SPEC = "deploy.yaml"
RECORD = "deployment.json"
SMOKE_DIR = "smoke"
EVALUATIONS = "evaluations"

#: The one iteration a deployment has: the deployment agent's version. `iter_000` is the baseline.
ITERATION = 1

#: What of the source run's workspace is copied for the deployment agent: everything its own
#: proposer read about the run — the instruction, the feedback, the questions it was searched on,
#: every candidate with its evaluation, and the excerpt of the build it started from. Not the
#: library, which the deployment's workspace holds at the runtime commit. **Named rather than
#: excluded**, so nothing comes across by being added to a workspace later.
PORTED_HISTORY = ("SKILL.md", "feedback.md", "benchmarks", "candidates", "corpus_examples")

#: The deployed file against the source candidate's, beside the record.
DIFF = "port.diff"

#: The gate name a smoke result is recorded and reported under. A deployment agent is told what
#: failed to run, not that a question was asked.
RUNTIME = "runtime"

#: Required request fields. Optional corpus access is validated separately.
REQUIRED = {"instruction": None,
            "source_system": ("run", "candidate"),
            "target": ("baseline_build",),
            "held_out_sets": None,
            "deployment_agent": ("model", "effort", "timeout_s", "repair_attempts"),
            "evaluation": ("question_timeout_s",),
            "smoke_questions": None, "build": ("shards",)}


# ── the request ───────────────────────────────────────────────────────────────

def load_spec(path: Path | str, runs: Path | None = None, project: Path | None = None) -> dict:
    """`deploy.yaml`, every field checked and every path resolved. Raises on anything missing or
    inconsistent, so a deployment that cannot start never uses up its id.

    The deployment's id is the name of the folder the file is in. `instruction` is relative to the
    file's directory, as an experiment's `loop.skill` is; the source run is under `runs`, the
    project's `runs/` unless given; and the held-out sets are read from `project`. The target is
    what the baseline build recorded: see `baseline_target`.
    """
    import yaml

    path = Path(path)
    spec = yaml.safe_load(path.read_text()) or {}
    spec["deploy_id"] = path.resolve().parent.name
    for name, fields in REQUIRED.items():
        if name not in spec:
            raise ValueError(f"{path} says nothing of `{name}`")
        missing = [field for field in fields or () if field not in spec[name]]
        if missing:
            raise ValueError(f"{path}: `{name}` says nothing of {', '.join(missing)}")
    access = spec["deployment_agent"].get("corpus_access", "none")
    if access not in ("none", "target"):
        raise ValueError(f"{path}: `deployment_agent.corpus_access` must be 'none' or 'target'")
    from evosearch.harness.deadline import validate_timeout

    spec["evaluation"] = {
        "question_timeout_s": validate_timeout(spec["evaluation"]["question_timeout_s"])}
    for name in ("smoke_questions", "held_out_sets"):
        listed = spec[name]
        if not isinstance(listed, list) or not listed or \
                not all(isinstance(item, str) and item.strip() for item in listed):
            raise ValueError(f"{path}: `{name}` must be a list of one or more strings")

    instruction = path.parent / spec["instruction"]
    if not instruction.is_file():
        raise FileNotFoundError(f"{path} names instruction {spec['instruction']}, and there is no "
                                f"{instruction}")

    source = spec["source_system"]
    source_run = (runs or PROJECT / "runs") / source["run"]
    if not (source_run / MANIFEST).is_file():
        raise FileNotFoundError(f"{path} names source run {source['run']}, and {source_run} has no "
                                f"{MANIFEST}")
    manifest = json.loads((source_run / MANIFEST).read_text())
    ledger = read_ledger(source_run)
    rows = [row for row in ledger if row.get("candidate") == source["candidate"]]
    if not rows:
        raise ValueError(f"{source['run']} has no candidate {source['candidate']}")
    if rows[0].get("seed"):
        raise ValueError(f"{source['candidate']} is {source['run']}'s starting system, which is what "
                         f"a baseline build already is; name a candidate the run evolved")
    if rows[0].get("status") != "evaluated":
        raise ValueError(f"{source['run']}'s {source['candidate']} is {rows[0].get('status')!r} "
                         f"rather than evaluated, so there is no system to port")
    candidate = source_run / "workspace" / "candidates" / source["candidate"] / "candidate.py"
    if not candidate.is_file():
        raise FileNotFoundError(f"{source['run']} has no {candidate}")
    seed = seed_of(manifest, ledger, source["candidate"])
    target = baseline_target(spec["target"]["baseline_build"], seed, project=project)
    if access == "target" and target["scope"] != "all":
        raise ValueError(f"{path}: target corpus access requires scope=all")
    corpus_descriptions(target["corpus_root"])
    held_out = {name: experiments.resolve_split(project or PROJECT, "held_out", name, path)
                for name in spec["held_out_sets"]}

    return {**spec, "_path": path, "_instruction": instruction, "_source_run": source_run,
            "_source_manifest": manifest, "_source_candidate": candidate, "_seed": seed,
            "_target": target, "_held_out": held_out}


def baseline_target(reference: str, seed: Seed, project: Path | None = None) -> dict:
    """The target a port runs on, as the baseline build `reference` recorded it: the build, and its
    corpus root, fingerprint, video mode, sport and scope.

    Raises unless the baseline is a finished build with no recorded problem, of the source run's
    starting representation over the same video mode and scope, on another corpus, which is
    as it was when the baseline was built. The target sport may differ from the source sport.
    """
    built = BUILD_ROOT / reference / "build_manifest.json"
    if not built.is_file():
        raise FileNotFoundError(f"the baseline build {reference} has no {built.name}, so it is not a "
                                f"finished build")
    problems = json.loads(built.read_text()).get("problems")
    if problems:
        raise ValueError(f"the baseline build {reference} records problems: {problems}")
    baseline = identity.load_execution(BUILD_ROOT, reference)
    source = identity.load_execution(BUILD_ROOT, seed.build_id)
    root = project or PROJECT
    baseline = replace(baseline, corpus_root=str((root / baseline.corpus_root).resolve()))
    source_root = (root / source.corpus_root).resolve()
    differs = [name for name in ("representation", "video_mode", "scope")
               if getattr(baseline, name) != getattr(source, name)]
    if differs:
        raise ValueError(f"the baseline build {reference} and the source run's starting build "
                         f"{seed.build_id} differ in {', '.join(differs)}")
    if Path(baseline.corpus_root) == source_root:
        raise ValueError(f"the baseline build {reference} is on {baseline.corpus_root}, the corpus "
                         f"the source run evolved on, so there is nothing to port to")
    if current_fingerprint(baseline) != baseline.corpus_fingerprint:
        raise ValueError(f"the corpus at {baseline.corpus_root} has changed since the baseline build "
                         f"{reference} was made from it")
    return {"baseline_build": reference,
            **{name: getattr(baseline, name)
               for name in ("corpus_root", "corpus_fingerprint", "video_mode", "sport", "scope")}}


def current_fingerprint(execution: identity.Execution) -> str:
    """The fingerprint of the corpus `execution` was built from, as that corpus is now."""
    return CorpusSpec(execution.sport, execution.video_mode, in_project(execution.corpus_root),
                      scope=None if execution.scope == "all" else execution.scope).fingerprint()


# ── the workspace ─────────────────────────────────────────────────────────────

def prepare(spec: dict, run_dir: Path | str, project: Path | None = None,
            propose: Callable[..., bool] | None = None,
            gate_arguments: Callable[..., dict] | None = None,
            smoke_runner: Callable[..., dict] | None = None) -> "DeployDriver":
    """Start a deployment in `run_dir`: its manifest and its workspace. Returns its driver.
    `evo deploy run` puts it at `runs/deploy/<deploy_id>`.

    Refuses a `run_dir` that exists. A deployment is not resumed: one that stopped is started again
    under a new id, so a directory holds one deployment's record.

    Raises when a held-out question appears anywhere in the laid-out workspace, before the agent is
    started. The directory is left as it is, so what leaked can be read.
    """
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists; a deployment is started under a new id")
    # Before anything is written: `claude` missing from PATH is a setup mistake, not a deployment
    # that failed.
    if propose is None:
        require_proposer()
    commit = _head(project)

    seed = spec["_seed"]
    source = spec["source_system"]
    target = spec["_target"]
    # The research agent runs with the source run's settings, its model included.
    agent = dict(spec["_source_manifest"]["agent"])
    manifest = {
        "deploy_id": spec["deploy_id"],
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "runtime_commit": commit,
        "source_system": {**source, "substrate": seed.substrate,
                          "representation": seed.representation, "class": seed.agent_class,
                          "starting_build": seed.build_id,
                          "candidate_sha256": _sha256(spec["_source_candidate"])},
        "target": target,
        "held_out_sets": {name: dict(split.sha256) for name, split in spec["_held_out"].items()},
        "agent": agent,
        # The source run's grader, so the deployment is judged as the system was.
        "judge": {key: value for key, value in spec["_source_manifest"]["judge"].items()
                  if key in ("model", "temperature", "seed", "max_output_tokens", "timeout_s")},
        "evaluation": spec["evaluation"],
        "deployment_agent": spec["deployment_agent"],
        "smoke_questions": spec["smoke_questions"],
        "build": spec["build"],
    }
    if spec["deployment_agent"].get("corpus_access", "none") == "target":
        manifest["deployment_corpus_root"] = target["corpus_root"]
    run_dir.mkdir(parents=True)
    shutil.copy2(spec["_path"], run_dir / SPEC)
    (run_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")

    workspace = Workspace.create(
        run_dir, commit=commit, skill=spec["_instruction"], questions=None, project=project,
        build=BUILD_ROOT / target["baseline_build"], representation=[seed.representation],
        reference_paths=_references({"_dir": spec["_path"].parent, "seeds": [_entry_of(seed)]}),
        corpora={"target_corpus": target["corpus_root"]},
        source_corpus=(Path(manifest["deployment_corpus_root"])
                       if "deployment_corpus_root" in manifest else None))
    copy_history(spec["_source_run"], workspace.root / REFERENCES / source["run"], PORTED_HISTORY)
    copy_baseline(spec["_source_run"], workspace)

    leaked = workspace.leaks(held_out_strings(spec["_held_out"].values()))
    if leaked:
        raise ValueError(f"held-out questions appear in {workspace.root}, so the deployment agent is "
                         f"not started: {leaked}")
    return DeployDriver(manifest, run_dir, workspace, propose=propose, gate_arguments=gate_arguments,
                       smoke_runner=smoke_runner)


def copy_baseline(source_run: Path, workspace: Workspace) -> Path:
    """The baseline as `iter_000`: the source run's starting system, whose skill record is its
    `iter_000`'s.

    **A starting system has no file.** It is a class in the library, which the workspace already
    holds, so its `iter_000` is its skill record alone, as it is in the run it started — and the brief
    names its class.
    """
    record = Path(source_run) / "workspace" / "candidates" / "iter_000" / skill_set.SKILLS_FILE
    if not record.is_file():
        raise FileNotFoundError(f"{Path(source_run).name} has no {record}")
    target = workspace.iteration_dir(0)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(record, target / record.name)
    return target


def held_out_strings(splits: Iterable[experiments.Split]) -> set[str]:
    """What must not appear in a deployment's workspace: every held-out question's id and text.

    Not the answers. Many are a team or a player, which the source run's own evaluation rows name
    for questions of their own, so finding one says nothing about a leak.
    """
    forbidden = set()
    for split in splits:
        for question in json.loads(Path(split.questions).read_text()):
            forbidden |= {question["id"], question["question"]}
    return forbidden


def _entry_of(seed: Seed) -> dict:
    """A seed as a manifest's `seeds` lists it, so `_references` finds its reference."""
    return {"substrate": seed.substrate, "representation": seed.representation,
            "build_id": seed.build_id, "class": seed.agent_class}


# ── what the deployment agent is told ─────────────────────────────────────────

def porting_task(attempt: int, attempts_allowed: int, *, target_corpus: bool = False) -> str:
    """The per-attempt prompt. Everything about how to port is in SKILL.md."""
    lines = [
        ("Transfer the system named in feedback.md to the target corpus. Follow the task "
         "and workspace access rules in SKILL.md. Write candidates/iter_001/candidate.py "
         "and candidates/iter_001/proposal.json.") if target_corpus else
        "Port what the run in references/ developed onto the baseline in candidates/iter_000/. Your "
        "working directory is the workspace; everything you may read is inside it. Write "
        "candidates/iter_001/candidate.py and candidates/iter_001/proposal.json.",
    ]
    if attempt > 1:
        lines += ["", f"This is repair attempt {attempt} of {attempts_allowed}. The previous version "
                      "did not run; the reason is at the end of feedback.md. Fix it and write the two "
                      "files again, same paths."]
    return "\n".join(lines)


def _brief(manifest: dict) -> str:
    """The opening of `feedback.md`: what is being ported, onto what."""
    source, target = manifest["source_system"], manifest["target"]
    baseline = target["baseline_build"].split("/")[0]
    return "\n".join([
        "# Deployment brief", "",
        f"Source: the run {source['run']}, in references/{source['run']}/. Port the functionality "
        f"its candidate {source['candidate']} has, as that candidate's lineage developed it.", "",
        f"Baseline: the run's starting system, in candidates/iter_000/: agent class "
        f"`{source['class'] or 'evosearch.harness.agent:VideoResearchAgent'}` with representation "
        f"`{source['representation']}`, both in the library here; its reference gives the minimal "
        f"candidate for it. Its build on the target corpus is described in "
        f"corpus_examples/{baseline}/, and a version that does not rebuild runs on that build.", "",
        f"Target corpus: {target['sport']}, {target['video_mode']} video, scope {target['scope']}. "
        f"What the research agent is told about it is in target_corpus/descriptions/.", "",
        *(["Read-only target corpus: corpus/.", ""]
          if "deployment_corpus_root" in manifest else [])])


# ── the driver ────────────────────────────────────────────────────────────────

def _porting_arguments(manifest: dict, candidate: Path) -> dict:
    """The candidate's build runner, pinned to the deployment's target corpus."""
    target = manifest["target"]
    experiment = {"id": manifest["deploy_id"],
                  "corpus": {"sport": target["sport"], "scope": target["scope"]},
                  "build": manifest["build"],
                  "_corpus": {"video_mode": target["video_mode"],
                              "corpus_root": target["corpus_root"],
                              "corpus_fingerprint": target["corpus_fingerprint"],
                              "scope": target["scope"]}}
    return {"build_runner": make_build_runner(experiment, manifest, candidate_id=candidate.parent.name,
                                              candidate_path=candidate,
                                              namespace=manifest["deploy_id"])}


class DeployDriver:
    """One deployment, as the steps `Coordinator.cycle` calls.

    `begin`, `propose`, `pending_stages`, `build`, `smoke`, `repair`, `reject`, `grade` and `record` do
    the porting. `measuring_a_seed`, `smoked` and `answer` exist because the cycle asks every driver
    for them: a deployment measures no starting system, and nothing is answered before it is final.

    A step returns whether the version passed; anything it raises stops the coordinator, as for a run.
    """

    def __init__(self, manifest: dict, run_dir: Path, workspace: Workspace,
                 propose: Callable[..., bool] | None = None,
                 gate_arguments: Callable[..., dict] | None = None,
                 smoke_runner: Callable[..., dict] | None = None) -> None:
        self.manifest = manifest
        self.run_dir = Path(run_dir)
        self.workspace = workspace
        self.propose_candidate = propose or propose_candidate
        self.gate_arguments = gate_arguments or _porting_arguments
        self.smoke_runner = smoke_runner or run_smoke
        self.attempts_allowed = manifest["deployment_agent"]["repair_attempts"]
        self.current: Iteration | None = None
        self.finished = False

    @property
    def name(self) -> str:
        return self.run_dir.name

    def done(self) -> bool:
        return self.finished

    def measuring_a_seed(self) -> bool:
        return False

    def begin(self) -> None:
        self.current = Iteration(number=ITERATION, started=time.time())
        (self.workspace.root / "feedback.md").write_text(_brief(self.manifest))

    # ── the deployment agent, and the gates that need no node ─────────────────

    def propose(self) -> bool:
        """Attempt until a version passes the node-free gates. False when the budget is spent."""
        it = self.current
        while it.attempt < self.attempts_allowed:
            it.attempt += 1
            it.results, it.read, it.profile = [], None, None
            read = self._ask_the_agent()
            if read is not None and self._gate_without_the_node(read):
                return True
        return False

    def _ask_the_agent(self) -> dict | None:
        it = self.current
        try:
            produced = self.propose_candidate(
                workspace=self.workspace, iteration=ITERATION, attempt=it.attempt,
                config={**self.manifest["deployment_agent"],
                        "attempts_allowed": self.attempts_allowed},
                task=porting_task(it.attempt, self.attempts_allowed,
                                  target_corpus="deployment_corpus_root" in self.manifest))
        except ProposerUnavailable:
            # The plan's usage limit: not the agent's failure, so no attempt is spent on it.
            raise
        except Exception as failure:                           # noqa: BLE001
            self._close(failed("propose", f"{type(failure).__name__}: {failure}"))
            return None
        if not produced:
            self._close(failed("propose", "the deployment agent produced nothing"))
            return None
        read = self.workspace.read_proposal(ITERATION)
        if read is None:
            self._close(failed("propose", "the deployment agent reported success but wrote no "
                                          "candidate.py"))
        return read

    def _gate_without_the_node(self, read: dict) -> bool:
        """Settle the skills from `iter_000` and run the node-free gates. Then the build profile, from
        the port's own `rebuild`: a port that changes what the baseline's build produces is built on
        the target corpus, and one that does not runs on the baseline build."""
        it = self.current
        it.read = read
        skill_set.materialise(read["candidate"], self.workspace.iteration_dir(0),
                              iteration=ITERATION, parent="iter_000")
        it.arguments = self.gate_arguments(self.manifest, read["candidate"])
        gates = node_free_gates(read["candidate"], proposal=read["proposal"],
                                import_timeout_s=IMPORT_TIMEOUT_S)
        it.results = list(gates["results"])
        if not gates.passed:
            self._close()
            return False
        try:
            it.profile = classify(read["proposal"], read["candidate"])
        except Exception as failure:                           # noqa: BLE001
            self._close(failed("build", f"the build could not be described: "
                                        f"{type(failure).__name__}: {failure}"))
            return False
        self._write_open()
        return True

    # ── the node's steps ──────────────────────────────────────────────────────

    def pending_stages(self) -> list[tuple[str, str | None]]:
        it = self.current
        if it is None or it.profile is None:
            return []
        done = {result.get("stage") for result in it.results
                if result.get("gate") == "build" and result.get("ok")}
        return [(stage, mode) for stage, mode in it.profile.stages() if stage not in done]

    def build(self, stage: str) -> bool:
        """One stage of `iter_001`'s build on the target. The index stage builds the execution its
        deriving stage made."""
        it = self.current
        execution = None
        if stage == "index":
            derived = [result["build_id"] for result in it.results
                       if result.get("gate") == "build" and result.get("stage") == "derive"
                       and result.get("ok")]
            if not derived:
                raise RuntimeError("the index stage was reached with no passed deriving stage")
            execution = derived[-1]
        rungs = build_gates(it.read["candidate"], it.arguments["build_runner"], stage,
                            execution=execution)
        digest = _sha256(it.read["candidate"])
        for rung in rungs:
            rung["candidate_sha256"] = digest
        it.results += rungs
        if not all(rung["ok"] for rung in rungs):
            self._close()
            return False
        if not self.pending_stages():
            self.workspace.show_build(f"iter_{ITERATION:03d}", self._built().built_at)
        self._write_open()
        return True

    def smoked(self) -> bool:
        """Whether a smoke pass is recorded for this file, against this build."""
        it = self.current
        digest, attached = _sha256(it.read["candidate"]), self._attached()
        return any(result.get("gate") == RUNTIME and result.get("ok")
                   and result.get("candidate_sha256") == digest
                   and result.get("build_id") == attached for result in it.results)

    def smoke(self) -> bool:
        """Every smoke question, against the build `iter_001` runs on. Its full results stay in
        `smoke/`; the gates record and the repair note get only the pass, or the failure's reason."""
        it = self.current
        attached = self._attached()
        digest = _sha256(it.read["candidate"])
        for number, question in enumerate(self.manifest["smoke_questions"], start=1):
            out = self.run_dir / SMOKE_DIR / f"attempt_{it.attempt}" / f"q_{number}"
            result = self.smoke_runner(candidate=it.read["candidate"], build_id=attached,
                                       agent=self.manifest["agent"],
                                       question={"id": f"smoke_{number}", "question": question},
                                       out=out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
            if not result["ok"]:
                it.results.append(failed(RUNTIME, result["reason"], candidate_sha256=digest,
                                         build_id=attached))
                self._close()
                return False
        it.results.append(passed(RUNTIME, candidate_sha256=digest, build_id=attached))
        self._write_open()
        return True

    def repair(self) -> bool:
        """One more attempt after a failure at the build or the smoke questions."""
        return self.propose()

    # ── ending ────────────────────────────────────────────────────────────────

    def reject(self) -> dict:
        """The record of a deployment whose repair budget is spent."""
        it = self.current
        stopped = Gates(it.attempts[-1]).stopped if it.attempts else None
        return {"deploy_id": self.manifest["deploy_id"], "status": "failed",
                "reason": (stopped or {}).get("reason", "no reason was recorded"),
                "attempts": it.attempt}

    def answer(self) -> None:
        """Nothing: a deployment answers its evaluation questions only once it is final, and then
        separately — see `evaluate_deployment`."""

    def grade(self) -> dict:
        """The record of the finalized deployment. Judges nothing."""
        it = self.current
        it.attempts.append(self._entry(Gates(passed=True, results=it.results)))
        _write_gates(self.workspace, ITERATION, it.attempts)
        attached = self._attached()
        execution = identity.load_execution(BUILD_ROOT, attached)
        directory = self.workspace.iteration_dir(ITERATION)
        candidate, skills = directory / "candidate.py", directory / skill_set.SKILLS_FILE
        diff = self._write_diff(candidate)
        record = {
            "deploy_id": self.manifest["deploy_id"], "status": "finalized",
            "runtime_commit": self.manifest["runtime_commit"],
            "source_system": self.manifest["source_system"],
            "target": self.manifest["target"],
            "system": {"candidate": str(candidate.relative_to(self.run_dir)),
                       "candidate_sha256": _sha256(candidate),
                       "effective_skills": str(skills.relative_to(self.run_dir)),
                       "effective_skills_sha256": _sha256(skills),
                       "diff": diff.name, "diff_sha256": _sha256(diff)},
            "build": {"execution": attached, "rebuilt": it.profile.rebuild,
                      **{field: getattr(execution, field) for field in (
                          "video_mode", "corpus_root", "corpus_fingerprint", "sport", "scope")}},
            "agent": self.manifest["agent"], "judge": self.manifest["judge"],
            "evaluation": self.manifest["evaluation"],
            "deployment_agent": self.manifest["deployment_agent"], "attempts": it.attempt,
            "smoke": {"questions": len(self.manifest["smoke_questions"]),
                      "records": f"{SMOKE_DIR}/attempt_{it.attempt}"},
        }
        if "deployment_corpus_root" in self.manifest:
            record["deployment_corpus_root"] = self.manifest["deployment_corpus_root"]
        return record

    def record(self, row: dict) -> None:
        """Write the deployment's record, finalized or failed, and end it."""
        (self.run_dir / RECORD).write_text(json.dumps(row, indent=1) + "\n")
        self.finished = True
        self.current = None

    # ── the gates record ──────────────────────────────────────────────────────

    def _built(self) -> Gates:
        return Gates(passed=False, results=self.current.results)

    def _attached(self) -> str:
        """The build this attempt's version runs on: its own when it rebuilds, the baseline build
        when it does not. Raises for a rebuild whose build has not finished."""
        if not self.current.profile.rebuild:
            return self.manifest["target"]["baseline_build"]
        built = self._built().built
        if built is None:
            raise RuntimeError("a version that rebuilds reached its smoke questions with no build "
                               "of its own")
        return built

    def _write_diff(self, candidate: Path) -> Path:
        """`DIFF` beside the record: the source candidate's file against the deployed one."""
        source = self.manifest["source_system"]
        before = (self.workspace.root / REFERENCES / source["run"] / "candidates" /
                  source["candidate"] / "candidate.py")
        path = self.run_dir / DIFF
        path.write_text("".join(difflib.unified_diff(
            before.read_text().splitlines(keepends=True),
            candidate.read_text().splitlines(keepends=True),
            fromfile=f"{source['run']}/{source['candidate']}/candidate.py",
            tofile=f"{self.manifest['deploy_id']}/iter_{ITERATION:03d}/candidate.py")))
        return path

    def _close(self, failure: GateResult | None = None) -> None:
        """End the open attempt as failed, write it down, and tell the agent why."""
        it = self.current
        if failure is not None:
            it.results.append(failure)
        gates = Gates(passed=False, results=it.results)
        it.attempts.append(self._entry(gates))
        _write_gates(self.workspace, ITERATION, it.attempts)
        write_repair_note(self.workspace.root / "feedback.md", gates, it.attempt,
                          self.attempts_allowed)

    def _write_open(self) -> None:
        it = self.current
        _write_gates(self.workspace, ITERATION,
                     [*it.attempts, {**self._entry(Gates(passed=False, results=it.results)),
                                     "open": True}])

    def _entry(self, gates: Gates) -> dict:
        it = self.current
        digest = ({"candidate_sha256": _sha256(it.read["candidate"])}
                  if it.read is not None and Path(it.read["candidate"]).is_file() else {})
        return {"attempt": it.attempt, **gates, **digest}


def _sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ── evaluating a finalized deployment ─────────────────────────────────────────

def evaluate_deployment(run_dir: Path | str, set_name: str, eval_name: str,
                        project: Path | None = None,
                        evaluate: Callable[..., Any] | None = None) -> Any:
    """Evaluate the finalized system in `run_dir` on one question set, into
    `evaluations/<eval_name>/`.

    **Exactly what the deployment recorded, or nothing.** The checkout must be clean and at its runtime
    commit, since that is the library the file runs against; the file and its skills must be the ones
    it finalized; and the build attached is its recorded execution. No agent is started and nothing is
    built. Like `evo test`, it expects the node in eval mode.
    """
    project = project or PROJECT
    run_dir = Path(run_dir)
    record = json.loads((run_dir / RECORD).read_text())
    deploy_id = record["deploy_id"]
    if record["status"] != "finalized":
        raise ValueError(f"{deploy_id} is {record['status']}, so there is no system to evaluate")
    commit = _head(project)
    if commit != record["runtime_commit"]:
        raise RuntimeError(f"the checkout is at {commit} and {deploy_id} was finalized at "
                           f"{record['runtime_commit']}. Check that commit out to evaluate it.")
    system = record["system"]
    for name in ("candidate", "effective_skills"):
        if _sha256(run_dir / system[name]) != system[f"{name}_sha256"]:
            raise ValueError(f"{system[name]} is not the file {deploy_id} finalized")
    out = run_dir / EVALUATIONS / eval_name
    if out.exists():
        raise FileExistsError(f"{out} already exists; an evaluation is written under a new name")

    split = experiments.resolve_split(project, "eval", set_name, run_dir / RECORD)
    out.mkdir(parents=True)
    (out / "request.json").write_text(json.dumps(
        {"deploy_id": deploy_id, "set": set_name, "set_sha256": dict(split.sha256),
         "eval_name": eval_name, "commit": commit, "build": record["build"]["execution"],
         "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1) + "\n")
    # The source run's judge settings; its messages name the sport of the corpus the system was
    # deployed onto.
    judge = judge_config({"judge": record["judge"], "_corpus": {"sport": record["target"]["sport"]}})
    result = (evaluate or evaluate_candidate)(
        candidate=run_dir / system["candidate"], out=out / "eval", questions=split.questions,
        key=split.key, judge=judge, build_id=record["build"]["execution"],
        harness=f"{deploy_id}/{eval_name}", agent=record["agent"], held_out=True,
        question_timeout_s=record["evaluation"]["question_timeout_s"])
    (out / "result.json").write_text(json.dumps(
        {"metrics": dict(result.metrics), "val_path": str(result.val_path)}, indent=1) + "\n")
    return result
