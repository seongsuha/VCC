"""Several runs on one shared GPU node, in one cycle, under one coordinator.

The node is in one mode at a time, so the runs move through the same phases together:

    ADMIT     fill up to K active slots from the runs still pending
    PROPOSE   every active run proposes and runs its node-free gates, concurrently
    BUILD     every pending build, one at a time, grouped by the mode it needs: model, embed, none
    SWITCH    the node back to eval
    SMOKE     every candidate without a valid pass asks its smoke question, concurrently; any that
              fail repair, rebuild through BUILD and smoke again, while the passed ones wait
    EVALUATE  every candidate that passed, concurrently: its worker array answers every question
              and nothing is graded; a run that finishes early waits
    JUDGE     once every run has its answers, each run's judge grades them, one request at a time
              within a run and up to K runs at once, with no worker array running
    FEEDBACK  once every run is judged, each run writes its row — evaluated or rejected; then back
              to ADMIT

The node stays in eval mode from SWITCH to the end of the cycle: the judge runs on the node's agent
server.

**A run alone is a group of one**, through the same cycle — `run_alone` is what `evo run` uses.

**One failure is part of the experiment.** A candidate that spends its repair budget at a gate has
its iteration recorded as rejected at FEEDBACK: it counts against the run's budget, is never
evaluated or judged, and the run proposes again next cycle. Anything else that raises stops the
coordinator with its traceback. The cause is fixed and the group is started again.

**The run directories are the state of every run.** `state.json` holds only what no run directory
can say: which runs are pending, active or finished. A coordinator that stops is started again and
re-forms the cycle from the run directories: a written candidate is gated rather than proposed
again, a build or smoke pass recorded for that same file is kept, and answers already on disk are
only judged.

**No run's state is shared with another's.** Each run is a `Driver` with its own experiment,
manifest, workspace and open iteration. The coordinator sees only which step each is at.

    evo run-group <group>              start, or continue after an interruption
    evo run-group <group> --status     membership, the node's mode, each run's step, the last timings
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from evosearch import node

__all__ = ["GroupConfig", "RunSpec", "NodeControl", "ShellNode", "Timing",
           "Coordinator", "load_config", "run_alone", "run_group", "status", "default_node",
           "PENDING", "ACTIVE", "FINISHED"]

PROJECT = Path(__file__).resolve().parent.parent
CONFIGS = PROJECT / "configs" / "run_groups"
RUNS = PROJECT / "runs"
STATE = "state.json"
TIMING = "timing.jsonl"
LOCK = "lock"

PENDING, ACTIVE, FINISHED = "pending", "active", "finished"

#: The keys a group configuration has, every one required.
CONFIG_KEYS = ("id", "max_concurrent_evaluations", "runs")
RUN_KEYS = ("name", "experiment")


# ── configuration ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RunSpec:
    """One run of a group: its name in the group, and the experiment it runs."""

    name: str
    experiment: str


@dataclass(frozen=True)
class GroupConfig:
    """A group: N runs, at most K of them evaluating at once, and the digest of the file."""

    id: str
    max_concurrent_evaluations: int
    runs: tuple[RunSpec, ...]
    digest: str


def load_config(group: str, project: Path | None = None) -> GroupConfig:
    """`configs/run_groups/<group>.yaml`, checked. Raises `ValueError` saying what is wrong.

    Every key is required, because a default would be a second rule chosen by every omission. K is
    checked against the node's measured capacity, which is itself required.
    """
    import yaml

    root = Path(project) if project else PROJECT
    path = root / "configs" / "run_groups" / f"{group}.yaml"
    if not path.is_file():
        raise ValueError(f"no run group at {path}")
    text = path.read_text()
    loaded = yaml.safe_load(text) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} is not a mapping")

    missing = [key for key in CONFIG_KEYS if key not in loaded]
    unknown = sorted(set(loaded) - set(CONFIG_KEYS))
    if missing or unknown:
        raise ValueError(f"{path}: " + "; ".join(
            part for part in (f"missing {', '.join(missing)}" if missing else "",
                              f"unknown {', '.join(unknown)}" if unknown else "") if part))
    if loaded["id"] != group:
        raise ValueError(f"{path} names its id {loaded['id']!r}; a group's id is its file's name")

    k = loaded["max_concurrent_evaluations"]
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"max_concurrent_evaluations is {k!r}, not a count of at least 1")
    capacity = node.capacity()
    if k > capacity:
        raise ValueError(f"max_concurrent_evaluations is {k}, above the node's measured capacity "
                         f"of {capacity} (configs/gpus.yaml single_node.capacity)")

    entries = loaded["runs"]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: runs must be a non-empty list")
    runs: list[RunSpec] = []
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != set(RUN_KEYS):
            raise ValueError(f"{path}: run {position} must have exactly {', '.join(RUN_KEYS)}")
        runs.append(RunSpec(name=str(entry["name"]), experiment=str(entry["experiment"])))
    names = [spec.name for spec in runs]
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise ValueError(f"{path}: run names repeat: {', '.join(duplicated)}")
    for spec in runs:
        directory = root / "experiments" / spec.experiment
        if not (directory / "experiment.yaml").is_file():
            raise ValueError(f"run {spec.name!r} names experiment {spec.experiment!r}, which does "
                             f"not exist")

    return GroupConfig(id=group, max_concurrent_evaluations=k, runs=tuple(runs),
                       digest=hashlib.sha256(text.encode()).hexdigest())


# ── the node ──────────────────────────────────────────────────────────────────

class NodeControl(Protocol):
    """What the coordinator asks of the node: its mode, and a new mode."""

    def mode(self) -> str: ...

    def enter(self, mode: str) -> bool: ...


class ShellNode:
    """The real node, through `scripts/node_mode.sh`. Every failure raises `RuntimeError`."""

    def __init__(self, project: Path | None = None) -> None:
        self.script = (Path(project) if project else PROJECT) / "scripts" / "node_mode.sh"
        missing = [name for name in ("CONDA_PROFILE", "CONDA_ENV") if not os.environ.get(name)]
        if missing:
            raise RuntimeError(f"{', '.join(missing)} must be set to switch the node's mode")

    def _run(self, command: str) -> str:
        done = subprocess.run([str(self.script), command], capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"node_mode.sh {command} failed: "
                               f"{(done.stderr or done.stdout).strip()[-2000:]}")
        print(done.stdout.rstrip())
        return done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""

    def mode(self) -> str:
        """The mode the running steps say the node is in."""
        return self._run("status")

    def enter(self, mode: str) -> bool:
        """Put the node in `mode`, through down. Returns whether anything changed.

        Embedding shards need no service, so `embed` is the node down.
        """
        wanted = node.DOWN if mode == node.EMBED else mode
        current = self.mode()
        if current == wanted:
            return False
        if current != node.DOWN:
            self._run(node.DOWN)
        if wanted != node.DOWN:
            self._run(wanted)
        reached = self.mode()
        if reached != wanted:
            raise RuntimeError(f"the node was put in {wanted} and reports {reached}")
        return True


def default_node() -> NodeControl:
    """The node a coordinator switches when none is given: the real one."""
    return ShellNode()


# ── timing ────────────────────────────────────────────────────────────────────

class Timing:
    """Phase spans, switches, builds and evaluations, one JSON line each. Never part of a metric."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **fields: Any) -> None:
        with self.path.open("a") as handle:
            handle.write(json.dumps({"at": round(time.time(), 1), "kind": kind, **fields},
                                    default=str) + "\n")


# ── the cycle ─────────────────────────────────────────────────────────────────

class Coordinator:
    """The cycle, over whichever runs are active. Builds one at a time; everything else per run.

    A candidate that spends its repair budget is the one failure the cycle handles: its run's
    rejected row is written at FEEDBACK. Anything a run's step raises is raised, once every run's
    step in that phase has returned.
    """

    #: The order a BUILD round enters modes in. None is a build that needs no mode.
    BUILD_ORDER = (node.MODEL, node.EMBED, None)

    def __init__(self, node_control: NodeControl, timing: Timing) -> None:
        self.node = node_control
        self.timing = timing
        self.rejected: list[tuple[Any, dict]] = []
        self.number = 0

    def cycle(self, active: list) -> None:
        """One cycle over `active`, ending with every run's row written."""
        self.number += 1
        self.rejected = []
        names = [driver.name for driver in active]
        self.timing.event("cycle", cycle=self.number, runs=names)

        with self._phase("propose", names):
            proposed = self._each(active, lambda d: (d.begin(),
                                                     d.measuring_a_seed() or d.propose())[1])
        waiting = [d for d in active if proposed[d]]
        self._reject([d for d in active if not proposed[d]])

        while True:
            self._build(waiting)
            with self._phase("switch", [d.name for d in waiting]):
                self._enter(node.EVAL)
            unsmoked = [d for d in waiting if not d.smoked()]
            if not unsmoked:
                break
            with self._phase("smoke", [d.name for d in unsmoked]):
                smoked = self._each(unsmoked, lambda d: d.smoke())
            failed = [d for d in unsmoked if not smoked[d]]
            if not failed:
                continue
            # The ones that passed wait unchanged while these repair.
            with self._phase("repair", [d.name for d in failed]):
                repaired = self._each(failed, lambda d: d.repair())
            self._reject([d for d in failed if not repaired[d]])
            waiting = [d for d in waiting if d not in failed or repaired[d]]

        with self._phase("evaluate", [d.name for d in waiting]):
            self._each(waiting, self._timed("evaluation", lambda d: d.answer(), waiting))
        with self._phase("judge", [d.name for d in waiting]):
            graded = self._each(waiting, self._timed("judging", lambda d: d.grade(), waiting))

        rows = [*self.rejected, *((d, graded[d]) for d in waiting)]
        with self._phase("feedback", [d.name for d, _ in rows]):
            for d, row in rows:
                d.record(row)

    # ── the build phase ───────────────────────────────────────────────────────

    def _build(self, waiting: list) -> None:
        """Every pending build stage, one at a time, in rounds; each round enters a mode once.

        A build that fails repairs once the round is over, and its new request is built in the next
        round. A candidate that spends its budget leaves `waiting` with its iteration rejected.
        """
        while any(d.pending_stages() for d in waiting):
            failed = []
            with self._phase("build", [d.name for d in waiting if d.pending_stages()]):
                for mode in self.BUILD_ORDER:
                    for d in list(waiting):
                        stages = d.pending_stages()
                        if d in failed or not stages or stages[0][1] != mode:
                            continue
                        stage = stages[0][0]
                        if mode is not None:
                            self._enter(mode)
                        began = time.time()
                        passed = d.build(stage)
                        self.timing.event("build", cycle=self.number, run=d.name,
                                          iteration=d.current.number, stage=stage, mode=mode,
                                          **d.current.profile.record(),
                                          wall_s=round(time.time() - began, 1), passed=passed)
                        if not passed:
                            failed.append(d)
            if not failed:
                continue
            with self._phase("repair", [d.name for d in failed]):
                repaired = self._each(failed, lambda d: d.repair())
            self._reject([d for d in failed if not repaired[d]])
            waiting[:] = [d for d in waiting if d not in failed or repaired[d]]

    # ── timing ────────────────────────────────────────────────────────────────

    def _timed(self, kind: str, step: Callable[[Any], Any], phase: list) -> Callable[[Any], Any]:
        """`step` for one run, logged with its duration and the runs in the same phase."""
        def timed(d: Any) -> Any:
            began = time.time()
            iteration = d.current.number
            result = step(d)
            self.timing.event(kind, cycle=self.number, run=d.name, iteration=iteration,
                              wall_s=round(time.time() - began, 1),
                              overlapping=[other.name for other in phase if other is not d])
            return result
        return timed

    # ── steps ─────────────────────────────────────────────────────────────────

    def _reject(self, drivers: list) -> None:
        """Hold each run's rejected row for FEEDBACK."""
        for d in drivers:
            self.rejected.append((d, d.reject()))
            self.timing.event("rejected", cycle=self.number, run=d.name,
                              iteration=d.current.number)

    def _each(self, drivers: list, call: Callable[[Any], Any]) -> dict:
        """One step for every run at once, each in its own thread. Returns each run's result.

        Raises the first exception a run's step raised, once every thread has returned.
        """
        if not drivers:
            return {}
        with ThreadPoolExecutor(max_workers=len(drivers)) as pool:
            futures = {d: pool.submit(call, d) for d in drivers}
        return {d: future.result() for d, future in futures.items()}

    def _enter(self, mode: str) -> None:
        began = time.time()
        if self.node.enter(mode):
            self.timing.event("switch", cycle=self.number, to=mode,
                              wall_s=round(time.time() - began, 1))

    def _phase(self, name: str, runs: list[str]) -> "_Span":
        return _Span(self.timing, self.number, name, runs)


class _Span:
    """A phase's start and end in the timing log."""

    def __init__(self, timing: Timing, cycle: int, name: str, runs: list[str]) -> None:
        self.timing, self.cycle, self.name, self.runs = timing, cycle, name, runs

    def __enter__(self) -> None:
        self.began = time.time()

    def __exit__(self, *_: Any) -> None:
        self.timing.event("phase", cycle=self.cycle, phase=self.name, runs=self.runs,
                          wall_s=round(time.time() - self.began, 1))


# ── a run alone ───────────────────────────────────────────────────────────────

def run_alone(driver: Any, node_control: NodeControl | None = None) -> None:
    """Drive one run to the end through the cycle."""
    coordinator = Coordinator(node_control or default_node(),
                              Timing(Path(driver.run_dir) / TIMING))
    while not driver.done():
        coordinator.cycle([driver])


# ── a group ───────────────────────────────────────────────────────────────────

def _write_state(group_dir: Path, state: dict) -> None:
    """Replace `state.json` in one step, so a crash leaves the old file or the new one."""
    temporary = group_dir / f"{STATE}.tmp"
    temporary.write_text(json.dumps(state, indent=1) + "\n")
    os.replace(temporary, group_dir / STATE)


def _lock(group_dir: Path) -> Any:
    """Hold the group's lock for this process's life. Raises when another coordinator holds it."""
    handle = (group_dir / LOCK).open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as held:
        raise RuntimeError(f"another coordinator is running group {group_dir.name}") from held
    return handle


def run_group(group: str, project: Path | None = None,
              node_control: NodeControl | None = None,
              open_run: Callable[[RunSpec, Path, str], Any] | None = None) -> dict:
    """Start a group, or continue one after an interruption. Returns its final state.

    Refuses to continue under a different commit or a changed configuration: a group is one design,
    like a run. `open_run(spec, run_dir, run_id)` makes a run's driver, or returns None for one that
    has finished; the default starts or reopens an ordinary run.
    """
    from evosearch.loop.run import _head

    config = load_config(group, project)
    group_dir = (Path(project) / "runs" if project else RUNS) / group
    group_dir.mkdir(parents=True, exist_ok=True)
    held_lock = _lock(group_dir)
    commit = _head(project)
    open_run = open_run or _open_run

    path = group_dir / STATE
    if path.is_file():
        state = json.loads(path.read_text())
        if state["commit"] != commit or state["config_sha256"] != config.digest:
            raise RuntimeError(
                f"group {group} began under commit {state['commit'][:12]} and configuration "
                f"{state['config_sha256'][:12]}, and this is {commit[:12]} and "
                f"{config.digest[:12]}. A group is one design; start a new group instead.")
    else:
        state = {"id": group, "commit": commit, "config_sha256": config.digest, "cycle": 0,
                 "runs": {spec.name: {"status": PENDING} for spec in config.runs}}
    _write_state(group_dir, state)

    coordinator = Coordinator(node_control or default_node(), Timing(group_dir / TIMING))
    coordinator.number = state["cycle"]
    specs = {spec.name: spec for spec in config.runs}
    drivers: dict[str, Any] = {}
    try:
        while True:
            # ADMIT, at a cycle boundary only.
            for name, entry in state["runs"].items():
                if entry["status"] == ACTIVE and name not in drivers:
                    drivers[name] = _admit(open_run, specs[name], group_dir, group, state)
            for spec in config.runs:
                active = [n for n, e in state["runs"].items() if e["status"] == ACTIVE]
                if len(active) >= config.max_concurrent_evaluations:
                    break
                if state["runs"][spec.name]["status"] == PENDING:
                    state["runs"][spec.name]["status"] = ACTIVE
                    drivers[spec.name] = _admit(open_run, spec, group_dir, group, state)
            _write_state(group_dir, state)
            active = [drivers[n] for n, e in state["runs"].items()
                      if e["status"] == ACTIVE and drivers.get(n) is not None]
            if not active:
                return state

            coordinator.cycle(active)
            state["cycle"] = coordinator.number
            for d in active:
                if d.done():
                    state["runs"][d.name] = {"status": FINISHED}
                    drivers.pop(d.name)
            _write_state(group_dir, state)
    finally:
        held_lock.close()


def _admit(open_run: Callable[[RunSpec, Path, str], Any], spec: RunSpec, group_dir: Path,
           group: str, state: dict) -> Any:
    """A run's driver, or None with the run marked finished when it has nothing left to do."""
    driver = open_run(spec, group_dir / spec.name, f"{group}__{spec.name}")
    if driver is None:
        state["runs"][spec.name] = {"status": FINISHED}
    return driver


def _open_run(spec: RunSpec, run_dir: Path, run_id: str) -> Any:
    """Start an ordinary run in `run_dir`, or reopen it when its manifest is already there."""
    from evosearch import experiment as experiments
    from evosearch.loop import run as loop

    loaded = experiments.load(spec.experiment)
    if (run_dir / loop.MANIFEST).is_file():
        return loop.reopen(run_dir, loaded)
    if run_dir.exists():
        raise RuntimeError(f"{run_dir} exists without a manifest, so it is no run this group "
                           f"started and cannot be continued")
    return loop.prepare(loaded, run_dir, run_id=run_id)


# ── status ────────────────────────────────────────────────────────────────────

def status(group: str, project: Path | None = None, node_control: NodeControl | None = None,
           last: int = 10) -> str:
    """The group's membership, the node's mode, each run's last row and open step, and timings."""
    group_dir = (Path(project) / "runs" if project else RUNS) / group
    path = group_dir / STATE
    if not path.is_file():
        return f"group {group} has not started"
    state = json.loads(path.read_text())
    mode = (node_control or default_node()).mode()
    lines = [f"group {group}   cycle {state['cycle']}   node {mode}"]
    for name, entry in state["runs"].items():
        lines.append(f"  {name:24} {entry['status']:9} {_where(group_dir / name)}")
    timing = group_dir / TIMING
    if timing.is_file():
        lines.append("  last timings:")
        lines += [f"    {line}" for line in timing.read_text().splitlines()[-last:]]
    return "\n".join(lines)


def _where(run_dir: Path) -> str:
    """The last recorded iteration and the open attempt's last rung, read from the run directory."""
    from evosearch.loop.run import read_ledger

    rows = read_ledger(run_dir)
    said = f"last row iter {rows[-1]['iter']} {rows[-1]['status']}" if rows else "no rows"
    gates = sorted((run_dir / "gates").glob("iter_*.json")) if (run_dir / "gates").is_dir() else []
    if gates:
        history = json.loads(gates[-1].read_text()).get("history") or []
        if history and history[-1].get("open"):
            rung = (history[-1].get("results") or [{}])[-1]
            said += (f"; {gates[-1].stem} attempt {history[-1]['attempt']} at "
                     f"{rung.get('gate')}{' ' + rung['stage'] if rung.get('stage') else ''}")
    return said
