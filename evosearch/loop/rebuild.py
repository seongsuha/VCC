"""Running a candidate's own build, so the build gate has something to call.

`gate_build` takes a `build_runner`, and this is the runner: it runs one stage of the candidate's own
build when its proposal declares `rebuild: true`.

It drives the same four steps the command line does, in the same order, because the order is not
optional:

    prepare     create the execution's indices once; an index owned by anything else raises
    derive      sources and derive over the whole corpus, written to one slice per shard
    shards      N processes, each embedding and indexing its own slice
    merge       add the shard manifests up, verify the sum, measure what is stored

`run` is a parameter with a default for the same reason `submit` is in `evaluate.py`: the real one
shells out, and a test passes one that records what it was asked to do.

**Every build runs on the shared node.** The script is launched as a step inside the node's
allocation, so the deriving pass, the shards and the merge all run there and nothing runs in the
caller's process. Which mode the node is in is the coordinator's business; a build is told only which
of its stages to run — see `scripts/build.sh`.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Callable

from evosearch.ingest import manifest as manifest_module
from evosearch.loop.outcome import InfrastructureFailure

__all__ = ["make_build_runner", "run_build", "representation_of", "index_collision",
           "outside_namespace", "build_namespace", "owned_indices"]

PROJECT = Path(__file__).resolve().parent.parent.parent

#: The status `scripts/build.sh` exits with when the build never started for a reason of ours.
NOT_STARTED = 75


class StepFailed(RuntimeError):
    """A build step exited non-zero. `returncode` is its status."""

    def __init__(self, message: str, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


#: How much of a failed step's error output travels with the failure. It reaches `gates.json` and the
#: proposer's feedback file, where a reason has to be readable rather than merely present, and a
#: traceback fits several times over.
STDERR_TAIL = 2000


def _shell(command: list[str], environment: dict[str, str] | None = None) -> None:
    """One step of a build, or the whole thing fails.

    Stdout is left on the parent's rather than captured: a build is hours, and a step that is only
    visible once it has finished is a step nobody can tell is stuck.

    **Stderr is captured and travels with the failure.** It is where the reason is, it arrives at the
    end rather than throughout, and the parent's own output may be going somewhere nobody can read
    until the run is over — so a reason left there is a reason the proposer never gets.
    """
    done = subprocess.run(command, env={**os.environ, **(environment or {})}, check=False,
                          stderr=subprocess.PIPE, text=True)
    if done.returncode != 0:
        reason = (done.stderr or "").strip()[-STDERR_TAIL:]
        raise StepFailed(f"build step failed ({done.returncode}): {' '.join(command)}"
                         + (f"\n\n{reason}" if reason else "\n\nit wrote nothing to stderr"),
                         done.returncode)


def _on_the_node(job_id: str) -> Callable[[list[str], dict[str, str] | None], None]:
    """`_shell`, once the node's allocation is confirmed running; `InfrastructureFailure` if not."""
    def run(command: list[str], environment: dict[str, str] | None = None) -> None:
        done = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%T"], capture_output=True,
                              text=True)
        if done.returncode != 0 or done.stdout.strip() != "RUNNING":
            raise InfrastructureFailure(
                f"a build cannot start: the node's job {job_id} is not running "
                f"({(done.stdout or done.stderr).strip() or 'not listed'})")
        _shell(command, environment)
    return run


def build_namespace(run_id: str, candidate_id: str) -> str:
    """The namespace one candidate's indices live under: the run, then the candidate.

    **Both parts, so an index's name says whose it is.** Every execution's indices are kept apart by
    the hash in their ids; the namespace is what a reader goes by. Without the candidate, every
    rebuilding candidate of one run labels its indices with whatever its class is called, and two
    that never renamed themselves would be told apart by their hashes alone.

    A candidate is one to an iteration and an iteration happens once in a run, so this is unique by
    construction rather than by a check. `index_collision` stays as the check anyway, for the
    declaration this rule did not anticipate.
    """
    return "__".join(part for part in (run_id, candidate_id) if part)


def outside_namespace(representation: Any, namespace: str) -> str | None:
    """Is this candidate declaring an index that is not in its own namespace?

    Every index a build writes has to carry the namespace it was given, which is what makes a
    candidate unable to touch anything but its own — the seed's index, a sibling's, another run's, or
    something on the same server that belongs to another project entirely. None of those is protected
    by knowing what exists, because what exists is a moving target; this is a property of the name.

    Skipped for a build with no namespace, which is a representation built on its own — the arms and
    the baseline, made by hand and named for themselves.
    """
    if not namespace:
        return None
    outside = sorted(spec.name for spec in representation.indices()
                     if not spec.name.startswith(f"{namespace}__"))
    if not outside:
        return None
    return (f"this candidate declares {', '.join(outside)}, which is outside its own namespace "
            f"{namespace!r}. Every index a candidate builds is named for the candidate, so that no "
            f"two builds can write to one index — an index named any other way is one something else "
            f"may already own. Let `index()` compose the name rather than returning one of your own.")


def index_collision(representation: Any, protect: list[str]) -> str | None:
    """Would this candidate write into an index that is not its own?

    A build inside a run cannot reach another's indices by accident, because its namespace is in
    every name `index()` composes. This catches the declaration that did not come from `index()` at
    all, and a build with no namespace, where the name is the whole of what keeps two apart.

    The build itself would refuse such an index when it came to create it, since the index records
    a different owner. Asked here first so the candidate is told before a build is started.
    """
    declared = {spec.name for spec in representation.indices()}
    clash = sorted(declared & set(protect))
    if not clash:
        return None
    return (f"this candidate declares {', '.join(clash)}, which another build already owns. An "
            f"index name is composed by `index()` from the build's own namespace and execution and "
            f"is not a name to choose; let it compose the name rather than returning one of your "
            f"own.")


def representation_of(candidate: Any) -> Any:
    """The thing that builds an index, given what the gate found in a candidate file.

    A candidate is an *agent* class and names its representation as a class attribute. Accepting a
    representation directly as well, because that is what a test hands in and what a caller with one
    already would.
    """
    found = getattr(candidate, "representation", None) or candidate
    return found() if isinstance(found, type) else found


#: The stages a build can be asked for. See `scripts/build.sh`.
STAGES = ("derive", "index", "all")


def run_build(candidate: Any, *, stage: str, execution: Any, shards: int = 1,
              es_url: str | None = None, protect: list[str] | None = None,
              candidate_path: Path | str | None = None,
              run: Callable[[list[str], dict[str, str] | None], None] | None = None) -> dict:
    """Run one stage of a build execution, or all of it, and report what came out.

    One call to `scripts/build.sh`, which is the same script a person runs, as a step inside the
    node's allocation. Four subprocesses here instead would be a second copy of an order that
    matters.

    `execution` is the `ingest.identity.Execution` being built; every stage of one build is given
    the same one, and the script reads everything it is pinned to from its record.

    The report is the shape `gate_build` reads: `ok`, `problems`, `build_id` — the execution's
    reference — `index_time_s`, `out` so the gate can check that the build wrote down what it cost,
    and `stage`. The deriving stage of a build that writes an index leaves no manifest yet, so its
    report says only whether the stage finished; the index stage's report is the build's.

    Raises `ValueError` for an unknown stage, and `InfrastructureFailure` when no node is held or the
    environment names no conda installation: neither is the candidate's to repair.
    """
    from evosearch import node
    from evosearch.representations.base import BUILD_ROOT

    if stage not in STAGES:
        raise ValueError(f"{stage!r} is not a build stage; the stages are {', '.join(STAGES)}")
    representation = representation_of(candidate)
    ref, out = execution.reference, execution.directory(BUILD_ROOT)
    try:
        representation.bind_execution(execution)
    except ValueError as unsupported:
        return {"ok": False, "problems": [str(unsupported)], "build_id": ref, "out": str(out)}

    # In this order because they answer different questions. The first is a property of the name
    # and holds whatever else has been built; the second knows what exists, and is the net under it.
    for problem in (outside_namespace(representation, execution.namespace),
                    index_collision(representation, protect or [])):
        if problem:
            return {"ok": False, "problems": [problem], "build_id": ref, "out": str(out)}

    try:
        held = node.allocation()
        cpus = node.settings()["BUILD_CPUS"]
    except (FileNotFoundError, ValueError, KeyError) as missing:
        raise InfrastructureFailure(f"a build cannot start: {missing}") from missing
    conda = {name: os.environ.get(name, "") for name in ("CONDA_PROFILE", "CONDA_ENV")}
    if not all(conda.values()):
        raise InfrastructureFailure("a build cannot start: CONDA_PROFILE and CONDA_ENV must both be "
                                    "set, because the build runs in its own step on the node")
    run = run or _on_the_node(held["NODE_JOB_ID"])
    # No GPU for the build's own step: its embedding shards ask for one each, and a step that names
    # none is given all of the job's.
    command = ["srun", f"--jobid={held['NODE_JOB_ID']}", "--overlap", "--nodes=1", "--ntasks=1",
               f"--cpus-per-task={cpus}", "--gres=none", f"--job-name=build_{execution.build_id}",
               str(PROJECT / "scripts" / "build.sh")]
    # By file, not by name, when there is one. A candidate's representation is not in the registry
    # and cannot be, so naming it would resolve to nothing.
    command += (["--candidate", str(candidate_path)] if candidate_path else [representation.name])
    command += ["--execution", ref, "--stage", stage, "--shards", str(shards)]

    # A failing build that still wrote a manifest is diagnosed by the manifest — a field never
    # populated, a declared type that never appeared — and that reading is better than the exception.
    # A build that fell over before writing one has no such account, and then the exception is the
    # only one there is.
    environment = {"PROJECT_ROOT": str(PROJECT), **conda,
                   **({"EVO_ES_URL": es_url} if es_url else {})}
    try:
        run(command, environment)
    except InfrastructureFailure:
        raise
    except StepFailed as failure:
        if failure.returncode == NOT_STARTED:
            raise InfrastructureFailure(f"the build never started: {failure}") from failure
        report = _report(out, ref, failure)
        report.update(ok=False, stage=stage)
        return report
    except Exception as failure:                                     # noqa: BLE001
        report = _report(out, ref, failure)
        report.update(ok=False, stage=stage)
        return report
    if stage == "derive" and representation.indices():
        return {"ok": True, "problems": [], "build_id": ref, "out": str(out), "stage": stage}
    return {**_report(out, ref), "stage": stage}


def _report(out: Path, build_id: str, failure: Exception | None = None) -> dict:
    """What the merged manifest says, in the shape the gate reads.

    A build that produced no manifest is a failure here rather than an empty report: the gate checks
    `ok`, and a missing file that arrives as `ok: True` is a build nobody ran passing the rung.

    **`failure` is what the build raised, and with no manifest it is the whole of the diagnosis.**
    It carries the failing step's captured stderr, which `_shell` goes to the trouble of keeping for
    exactly this moment. Saying only that a file is absent describes the shape of the failure and
    none of its cause, and a proposer told that can only guess at what its code did wrong — which
    may be nothing.
    """
    # The build wrote on the node, and this host's client can still hold the folder's entries from
    # before it did; listing the folder makes it fetch them again, so a build that finishes within
    # that cache's lifetime is not reported as having written nothing.
    if Path(out).is_dir():
        os.listdir(out)
    path = Path(out) / manifest_module.MANIFEST_FILE
    if not path.is_file():
        missing = f"the build wrote no {manifest_module.MANIFEST_FILE} in {out}"
        # The cause first: what reaches the proposer is truncated, and the absence is the part it
        # can infer from the presence of a reason.
        reason = f"{type(failure).__name__}: {failure}\n\n{missing}" if failure else missing
        return {"ok": False, "build_id": build_id, "out": str(out), "problems": [reason]}

    import json

    report = json.loads(path.read_text())
    # `build_id` is the execution's reference, which is what attaches. The manifest's own
    # `build_id` is the build's name alone, with the execution in `build_exec_id` beside it.
    return {"ok": not report.get("problems"), "problems": report.get("problems") or [],
            "build_id": build_id, "out": str(out),
            "index_time_s": report.get("index_time_s"),
            "records": report.get("records") or {}}


def make_build_runner(experiment: dict, manifest: dict, candidate_id: str = "",
                      candidate_path: Path | str | None = None, namespace: str = "",
                      run: Callable[..., None] | None = None
                      ) -> Callable[..., dict] | None:
    """The callable the build gate runs a stage with, or None when this experiment cannot rebuild.

    None for an experiment that declares no corpus: its candidates only change the agent, and the
    loop refuses a proposal there that asks for a rebuild.

    **The runner creates a new build execution for `derive` and `all`, and is handed it back for
    `index`** — the reference the deriving stage reported, as `execution`. A repaired candidate
    that builds again gets a new execution, so nothing it left half-written is ever reused. Every
    execution is pinned to the run's corpus, `experiment["_corpus"]`: the video mode and root its
    seeds were built from. A corpus whose fingerprint has changed since then is refused, since a
    candidate built from it would not be built from what its seeds were.

    **`namespace` is the run, and what the indices are named for is the run and the candidate.**
    A candidate names its own representation and picks its own iteration number, and neither is
    unique on its own: two runs reaching the same iteration want one build, and two candidates of
    one run that both kept their class's name want one set of indices. The build carries the run,
    the candidate and the scope; the indices carry the run and the candidate — see
    `build_namespace`.
    """
    corpus = (experiment.get("corpus") or {})
    sport = corpus.get("sport")
    if not sport:
        return None

    build = experiment.get("build") or {}
    pinned = experiment["_corpus"]
    scope = corpus.get("scope") or "all"
    if scope != pinned["scope"]:
        raise ValueError(f"{experiment.get('id')!r} rebuilds over scope {scope!r}, and its seeds "
                         f"were built over {pinned['scope']!r}")
    this_build = "__".join(part for part in (namespace, candidate_id, scope) if part)
    # The build is named for the run, the candidate and the scope; the indices are named for the
    # run and the candidate. The scope is already a part of every index name on its own.
    indices_under = build_namespace(namespace, candidate_id)

    def runner(candidate: Any, stage: str, execution: str | None = None) -> dict:
        from evosearch.corpus import CorpusSpec
        from evosearch.ingest import identity
        from evosearch.representations.base import BUILD_ROOT

        if stage == "index":
            if execution is None:
                raise ValueError("the index stage builds the execution its deriving stage created, "
                                 "and was given none")
            pinned_execution = identity.load_execution(BUILD_ROOT, execution)
        else:
            if execution is not None:
                raise ValueError(f"the {stage} stage creates its own execution, and was given "
                                 f"{execution}")
            spec = CorpusSpec(sport, pinned["video_mode"], Path(pinned["corpus_root"]),
                              scope=None if scope == "all" else scope)
            fingerprint = spec.fingerprint()
            if fingerprint != pinned["corpus_fingerprint"]:
                raise InfrastructureFailure(
                    f"the corpus at {spec.root} has changed since this run's seeds were built from "
                    f"it, so a candidate built from it now would not be comparable with them")
            pinned_execution = identity.new_execution(
                BUILD_ROOT, this_build, representation=representation_of(candidate).name,
                sport=sport, scope=scope, namespace=indices_under,
                video_mode=pinned["video_mode"], corpus_root=pinned["corpus_root"],
                corpus_fingerprint=fingerprint, evidence_execution="")
        return run_build(
            candidate, stage=stage, execution=pinned_execution, shards=build.get("shards", 1),
            es_url=build.get("es_url"),
            protect=owned_indices(except_build=pinned_execution.reference),
            candidate_path=candidate_path, run=run)

    return runner


def owned_indices(except_build: str | None = None) -> list[str]:
    """Every index some existing build execution already claims.

    Read from each execution's own manifest rather than recomputed from the naming rule, so a
    representation that names its indices some other way is still protected. `except_build` is a
    reference, `<build_id>/<build_exec_id>`, whose own indices are left out.

    A candidate's own indices carry its namespace and its execution, and cannot collide with another
    candidate's, so what this guards is everything outside that: the build the run attaches to, and
    any build whose representation named its indices for itself.
    """
    import json

    from evosearch.representations.base import BUILD_ROOT

    names: list[str] = []
    if not BUILD_ROOT.is_dir():
        return names
    for path in sorted(BUILD_ROOT.glob(f"*/*/{manifest_module.MANIFEST_FILE}")):
        if except_build and f"{path.parent.parent.name}/{path.parent.name}" == except_build:
            continue
        declared = (json.loads(path.read_text()).get("declared") or {}).get("indices") or []
        names += [spec["name"] for spec in declared]
    return sorted(set(names))
