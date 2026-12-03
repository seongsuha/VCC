"""An external solver: a solver model the shared node does not serve, in its own Slurm allocation.

The shared node serves the model that answers and grades by default, the reader and the build
models, and the evaluation workers run on it. A solver model it does not serve runs here instead;
an experiment that names that model reaches it through `services.solver_url`. This module owns only
that solver's configuration, allocation state and named service step. Its endpoint is resolved
without querying Slurm; lifecycle operations verify allocation ownership before acting.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

import httpx
import yaml

PROJECT = Path(__file__).absolute().parent.parent
ROLE = "external_solver"
JOB_NAME = "evo_external_solver"
STEP_NAME = "svc_solver"


def _fields(value: Any, required: set[str], optional: set[str] = frozenset()) -> None:
    if not isinstance(value, dict):
        raise ValueError("solver configuration sections must be mappings")
    missing, unknown = required - value.keys(), value.keys() - required - optional
    if missing or unknown:
        raise ValueError(f"solver configuration: missing {sorted(missing)}, unknown {sorted(unknown)}")


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class Profile:
    """The allocation resources, serving options and lifecycle time bounds."""

    allocation: dict[str, Any]
    service: dict[str, Any]
    ready_s: int
    wait_s: int
    probe_s: int
    excluded_hosts: tuple[str, ...]

    def command(self) -> list[str]:
        """The vLLM argument vector; device visibility belongs to Slurm."""
        s = self.service
        args = ["vllm", "serve", s["model"], "--host", "0.0.0.0", "--port", str(s["port"]),
                "--tensor-parallel-size", str(s["tensor_parallel"]),
                "--max-model-len", str(s["max_model_len"]), "--dtype", s["dtype"],
                "--enable-auto-tool-choice", "--tool-call-parser", s["tool_call_parser"],
                "--reasoning-parser", s["reasoning_parser"]]
        if s["prefix_caching"]:
            args.append("--enable-prefix-caching")
        if s["language_model_only"]:
            args.append("--language-model-only")
        if s.get("revision"):
            args += ["--revision", s["revision"]]
        return args


def config(project: Path = PROJECT) -> Profile | None:
    """The enabled external solver profile, or None when the role is not enabled."""
    loaded = yaml.safe_load((project / "configs/gpus.yaml").read_text())
    block = loaded.get(ROLE)
    if block is None:
        return None
    if not isinstance(block, dict) or not isinstance(block.get("enabled"), bool):
        raise ValueError("external_solver.enabled must be a boolean")
    if not block["enabled"]:
        return None
    _fields(block, {"enabled", "allocation", "service", "ready_s", "wait_s", "probe_s"})
    a, s = block["allocation"], block["service"]
    _fields(a, {"partition", "gpus", "cpus", "mem", "time_limit"})
    _fields(s, {"model", "gpus", "tensor_parallel", "port", "max_model_len", "dtype", "cpus",
                "tool_call_parser", "reasoning_parser", "prefix_caching", "language_model_only"},
            {"environment", "revision"})
    for value in (a["gpus"], a["cpus"], s["tensor_parallel"], s["port"], s["max_model_len"],
                  s["cpus"], block["ready_s"], block["wait_s"], block["probe_s"]):
        if not _positive(value):
            raise ValueError("solver resource counts, port and time bounds must be positive integers")
    if (s["gpus"] != list(range(a["gpus"])) or s["tensor_parallel"] != a["gpus"]
            or s["cpus"] > a["cpus"] or s["port"] > 65535):
        raise ValueError("solver devices, tensor parallelism, CPU count or port disagree")
    for value in (a["partition"], a["mem"], a["time_limit"], s["model"], s["dtype"],
                  s["tool_call_parser"], s["reasoning_parser"]):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("solver resource and model names must be non-empty strings")
    if not all(isinstance(s[k], bool) for k in ("prefix_caching", "language_model_only")):
        raise ValueError("solver feature switches must be booleans")
    env = s.get("environment", {})
    if (not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                           for k, v in env.items())):
        raise ValueError("solver environment must map names to strings")
    reserved = {"CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "PROJECT_ROOT", "TMPDIR", "VLLM_RPC_BASE_PATH"}
    if reserved & env.keys():
        raise ValueError("solver environment cannot override allocation or scratch bindings")
    if "revision" in s and (not isinstance(s["revision"], str) or not s["revision"].strip()):
        raise ValueError("solver revision must be a non-empty string")
    excluded = loaded.get("cluster", {}).get("never_use", [])
    if not isinstance(excluded, list) or not all(isinstance(x, str) for x in excluded):
        raise ValueError("cluster.never_use must be a list of hostnames")
    return Profile(a, s, block["ready_s"], block["wait_s"], block["probe_s"], tuple(excluded))


def _state_path(project: Path) -> Path:
    return project / "scratch/external_solver.env"


def allocation(project: Path = PROJECT) -> dict[str, str]:
    """The role's recorded allocation; raises for missing or foreign state."""
    values = dict(line.split("=", 1) for line in _state_path(project).read_text().splitlines()
                  if line and not line.startswith("#"))
    if (values.get("SOLVER_ROLE") != ROLE
            or Path(values.get("SOLVER_PROJECT", "")).resolve() != project.resolve()
            or not values.get("SOLVER_JOB_ID", "").isdigit()
            or "SOLVER_HOST" not in values):
        raise ValueError("solver allocation state is malformed or belongs to another worktree")
    return values


def endpoint(project: Path = PROJECT) -> str:
    """The configured solver URL; raises if the role or its host is unavailable."""
    profile = config(project)
    if profile is None:
        raise ValueError("external solver is not enabled")
    state = allocation(project)
    if not state["SOLVER_HOST"]:
        raise RuntimeError("solver allocation has not started on a host")
    return f"http://{state['SOLVER_HOST']}:{profile.service['port']}/v1"


@contextmanager
def _locked(project: Path):
    path = project / "scratch/solver_control.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _write_state(project: Path, job: str, host: str) -> None:
    path = _state_path(project)
    temporary = path.with_suffix(".pending")
    temporary.write_text(f"SOLVER_ROLE={ROLE}\nSOLVER_PROJECT={project}\n"
                         f"SOLVER_JOB_ID={job}\nSOLVER_HOST={host}\n")
    temporary.replace(path)


def clear_state(project: Path, job: str) -> None:
    """Remove allocation state only when it still belongs to this job."""
    with _locked(project):
        if _state_path(project).exists() and allocation(project)["SOLVER_JOB_ID"] == job:
            _state_path(project).unlink()


def _run(args: list[str]) -> str:
    done = subprocess.run(args, capture_output=True, text=True, timeout=30)
    if done.returncode:
        raise RuntimeError(f"{args[0]} failed: {(done.stderr or done.stdout).strip()}")
    return done.stdout.strip()


def _job_id(value: str) -> str:
    if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", value):
        raise ValueError("expected a Slurm job ID")
    return value


class Manager:
    """Lifecycle operations scoped to one solver allocation and worktree."""

    def __init__(self, project: Path = PROJECT) -> None:
        self.project = Path(project)
        self.profile = config(self.project)
        if self.profile is None:
            raise ValueError("external solver is not enabled")

    def _job(self, job: str) -> dict[str, str]:
        output = _run(["scontrol", "show", "job", "-o", _job_id(job)])
        fields = dict(re.findall(r"(\w+)=([^\s]+)", output))
        if (fields.get("JobId") != job or fields.get("JobName") != JOB_NAME
                or fields.get("UserId", "").split("(")[-1].rstrip(")") != str(os.getuid())
                or Path(fields.get("WorkDir", "")).resolve() != self.project.resolve()):
            raise RuntimeError("Slurm job is not this worktree's solver allocation")
        return fields

    def _wait_until_running(self) -> None:
        """Return once the recorded allocation runs on a host. Raises if it ends instead."""
        while True:
            state, job = self._recorded_job()
            if job.get("JobState") == "RUNNING" and state["SOLVER_HOST"]:
                return
            if job.get("JobState") not in ("PENDING", "CONFIGURING", "RUNNING"):
                raise RuntimeError(f"the solver allocation is {job.get('JobState')}, not running")
            time.sleep(self.profile.probe_s)

    def _recorded_job(self) -> tuple[dict[str, str], dict[str, str]]:
        state = allocation(self.project)
        job = self._job(state["SOLVER_JOB_ID"])
        if (job.get("JobState") == "RUNNING" and state["SOLVER_HOST"]
                and state["SOLVER_HOST"] != job.get("NodeList")):
            raise RuntimeError("solver host does not match its Slurm allocation")
        return state, job

    def _steps(self, job: str) -> list[str]:
        output = _run(["squeue", "-s", "-h", "-j", job, "-o", "%i %j"])
        steps = [line.split()[0] for line in output.splitlines()
                 if len(line.split()) == 2 and line.split()[1] == STEP_NAME]
        if len(steps) > 1 or any(not re.fullmatch(rf"{re.escape(job)}\.[0-9]+", s) for s in steps):
            raise RuntimeError("solver allocation has unexpected service steps")
        return steps

    def _models(self) -> set[str]:
        response = httpx.get(endpoint(self.project) + "/models", timeout=self.profile.probe_s)
        response.raise_for_status()
        return {entry["id"] for entry in response.json()["data"]}

    def status(self) -> dict[str, Any]:
        """The allocation and service state, checking only the owned job."""
        if not _state_path(self.project).exists():
            return {"mode": "unallocated"}
        state, job = self._recorded_job()
        if job.get("JobState") != "RUNNING":
            return {"mode": job["JobState"].lower(), "job_id": state["SOLVER_JOB_ID"]}
        if not state["SOLVER_HOST"]:
            return {"mode": "starting", "job_id": state["SOLVER_JOB_ID"]}
        steps = self._steps(state["SOLVER_JOB_ID"])
        if not steps:
            return {"mode": "down", "job_id": state["SOLVER_JOB_ID"], "host": state["SOLVER_HOST"]}
        if self.profile.service["model"] not in self._models():
            raise RuntimeError("solver endpoint does not serve the configured model")
        return {"mode": "ready", "job_id": state["SOLVER_JOB_ID"], "host": state["SOLVER_HOST"],
                "endpoint": endpoint(self.project), "model": self.profile.service["model"]}

    def allocate(self, host: str | None = None) -> str:
        """Submit a held allocation and record its ID before the batch starts."""
        if host in self.profile.excluded_hosts:
            raise ValueError("the requested solver host is excluded by the GPU configuration")
        with _locked(self.project):
            if _state_path(self.project).exists():
                raise RuntimeError("a solver allocation is already recorded")
            a = self.profile.allocation
            logs = self.project / "scratch/slurm_logs"
            logs.mkdir(parents=True, exist_ok=True)
            args = ["sbatch", "--parsable", "--nodes=1", f"--job-name={JOB_NAME}",
                    f"--partition={a['partition']}", f"--gpus={a['gpus']}",
                    f"--cpus-per-task={a['cpus']}", f"--mem={a['mem']}",
                    f"--time={a['time_limit']}", f"--chdir={self.project}",
                    f"--output={logs}/external_solver_%j.out", f"--error={logs}/external_solver_%j.err",
                    f"--export=ALL,PROJECT_ROOT={self.project}"]
            if self.profile.excluded_hosts:
                args.append("--exclude=" + ",".join(self.profile.excluded_hosts))
            if host:
                args.append(f"--nodelist={host}")
            script = self.project / "slurm/external_solver_node.slurm"
            job = _job_id(_run(args + [str(script)]).split(";")[0])
            _write_state(self.project, job, "")
            return job

    def hold(self) -> None:
        """Record the granted host and retain the allocation until it is cancelled."""
        job = _job_id(os.environ["SLURM_JOB_ID"])
        fields = self._job(job)
        if fields.get("JobState") != "RUNNING" or fields.get("NumNodes") != "1":
            raise RuntimeError("solver hold requires its running single-node allocation")
        a = self.profile.allocation
        if (os.environ.get("SLURM_GPUS") != str(a["gpus"])
                or os.environ.get("SLURM_CPUS_PER_TASK") != str(a["cpus"])):
            raise RuntimeError("solver allocation resources disagree with the profile")
        with _locked(self.project):
            if _state_path(self.project).exists() and allocation(self.project)["SOLVER_JOB_ID"] != job:
                raise RuntimeError("another solver allocation owns the state file")
            _write_state(self.project, job, fields["NodeList"])
        stopped = Event()
        for name in (signal.SIGTERM, signal.SIGINT):
            signal.signal(name, lambda *_: stopped.set())
        try:
            print(f"solver allocation held: {job} on {fields['NodeList']}", flush=True)
            stopped.wait()
        finally:
            clear_state(self.project, job)

    def start(self, host: str | None = None) -> dict[str, Any]:
        """Start the solver step and wait for its configured model to answer.

        With no allocation held, one is requested first, on `host` when given, and this waits for
        as long as Slurm keeps it queued. Raises for `host` when an allocation is already held.
        """
        if not _state_path(self.project).exists():
            self.allocate(host)
        elif host is not None:
            raise RuntimeError("an allocation is already held; a host applies only to a new one")
        self._wait_until_running()
        with _locked(self.project):
            state, job = self._recorded_job()
            if job.get("JobState") != "RUNNING" or not state["SOLVER_HOST"]:
                raise RuntimeError("solver allocation is not running on a host")
            if self._steps(state["SOLVER_JOB_ID"]):
                raise RuntimeError("solver service is already running")
            try:
                connection = socket.create_connection((state["SOLVER_HOST"], self.profile.service["port"]),
                                                      timeout=self.profile.probe_s)
            except ConnectionRefusedError:
                pass
            else:
                connection.close()
                raise RuntimeError("solver port is already occupied; no service was started")
            logs = self.project / "scratch/service_logs"
            logs.mkdir(parents=True, exist_ok=True)
            args = ["srun", f"--jobid={state['SOLVER_JOB_ID']}", "--overlap", "--nodes=1", "--ntasks=1",
                    f"--gpus={self.profile.allocation['gpus']}",
                    f"--cpus-per-task={self.profile.service['cpus']}", f"--job-name={STEP_NAME}",
                    "bash", str(self.project / "scripts/external_solver.sh"), "serve"]
            with (logs / f"svc_solver_{state['SOLVER_JOB_ID']}.log").open("ab") as log:
                process = subprocess.Popen(args, cwd=self.project, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + self.profile.ready_s
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("solver step exited before readiness; inspect its service log")
                if self._steps(state["SOLVER_JOB_ID"]):
                    try:
                        models = self._models()
                    except httpx.HTTPError:
                        models = set()
                    if models:
                        if self.profile.service["model"] not in models:
                            raise RuntimeError("solver endpoint serves a different model")
                        return self.status()
                time.sleep(2)
            raise RuntimeError("solver service did not become ready within the configured timeout")

    def serve(self) -> None:
        """Replace this allocation step with vLLM, preserving its granted devices."""
        state = allocation(self.project)
        if os.environ.get("SLURM_JOB_ID") != state["SOLVER_JOB_ID"]:
            raise RuntimeError("serve must run inside the recorded solver allocation")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if len(visible) != len(self.profile.service["gpus"]) or not all(visible):
            raise RuntimeError("Slurm did not expose the configured number of solver GPUs")
        scratch = self.project / "tmp" / state["SOLVER_JOB_ID"]
        scratch.mkdir(parents=True, exist_ok=True)
        # A shallow absolute path supports Unix IPC and compilers that change directory.
        configured = {name: value.format(project=self.project)
                      for name, value in self.profile.service.get("environment", {}).items()}
        environment = {**os.environ, **configured,
                       "TMPDIR": str(scratch), "VLLM_RPC_BASE_PATH": "."}
        os.environ.update(environment)
        os.chdir(scratch)
        args = self.profile.command()
        os.execvpe(args[0], args, environment)

    def stop(self) -> None:
        """Stop only the solver service, keeping its allocation held."""
        with _locked(self.project):
            state, _job = self._recorded_job()
            for step in self._steps(state["SOLVER_JOB_ID"]):
                _run(["scancel", "--signal=KILL", step])
            deadline = time.monotonic() + self.profile.wait_s
            while self._steps(state["SOLVER_JOB_ID"]):
                if time.monotonic() >= deadline:
                    raise RuntimeError("solver step has not stopped; allocation remains held")
                time.sleep(2)
            scratch = self.project / "tmp" / state["SOLVER_JOB_ID"]
            if scratch.exists():
                shutil.rmtree(scratch)

    def release(self) -> None:
        """Cancel the owned allocation once its solver service has stopped."""
        with _locked(self.project):
            state, _job = self._recorded_job()
            if self._steps(state["SOLVER_JOB_ID"]):
                raise RuntimeError("stop the solver service before releasing its allocation")
            _run(["scancel", state["SOLVER_JOB_ID"]])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start, check, stop or release the external solver")
    # `hold` and `serve` are the steps Slurm runs inside the allocation, not commands for a person.
    parser.add_argument("action", choices=("start", "status", "stop", "release", "hold", "serve"))
    parser.add_argument("--node", help="with start, pin a new allocation to this host")
    args = parser.parse_args(argv)
    project = PROJECT
    if args.node and args.action != "start":
        parser.error("--node applies only to start")
    if args.action == "status" and config(project) is None:
        print(json.dumps({"mode": "disabled"}))
        return 0
    manager = Manager(project)
    result = manager.start(args.node) if args.action == "start" else getattr(manager, args.action)()
    if result is not None:
        print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
