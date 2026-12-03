"""Run a deployment's hidden smoke question inside the held compute allocation.

The driver owns gate decisions and repairs. This module transports a smoke request and its
result; the worker uses the same agent loader and smoke gate as the driver would.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from evosearch import node, services
from evosearch.eval.runner import load_agent
from evosearch.loop.evaluate import agent_settings
from evosearch.loop.gates import gate_smoke
from evosearch.loop.outcome import InfrastructureFailure

PROJECT = Path(__file__).resolve().parents[2]


def run_smoke(*, candidate: Path, build_id: str, agent: dict, question: dict,
              out: Path) -> dict:
    """Return the remote smoke verdict, or raise if the worker cannot report one."""
    try:
        held = node.allocation()
        gpus = node.embedder_gpus()
        if not gpus:
            raise ValueError("no query embedder GPU is configured")
    except (OSError, ValueError, KeyError) as error:
        raise InfrastructureFailure(f"cannot launch deploy smoke: {error}") from error

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    request = out / "request.json"
    request.write_text(json.dumps({
        "candidate": str(Path(candidate).resolve()), "build_id": build_id,
        "agent": agent, "question": question, "out": str(out),
        "node": held["NODE_HOST"], "job_id": held["NODE_JOB_ID"],
    }, indent=1) + "\n")
    environment = {**os.environ, "PROJECT_ROOT": str(PROJECT), "PYTHONPATH": str(PROJECT),
                   "TMPDIR": str(PROJECT / "tmp"), "EMBEDDING_GPUS": str(gpus[0]),
                   "PYTHONUNBUFFERED": "1"}
    (PROJECT / "tmp").mkdir(exist_ok=True)
    command = ["srun", f"--jobid={held['NODE_JOB_ID']}", "--overlap", "--nodes=1", "--ntasks=1",
               "--cpus-per-task=4", "--gres=none", f"--nodelist={held['NODE_HOST']}",
               f"--chdir={PROJECT}", "--job-name=deploy_smoke", sys.executable,
               "-m", "evosearch.loop.deploy_smoke", "--request", str(request)]
    try:
        with (out / "worker.log").open("w") as log:
            subprocess.run(command, env=environment, cwd=PROJECT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise InfrastructureFailure(f"deploy smoke worker failed; see {out / 'worker.log'}") \
            from error
    return read_response(out / "response.json")


def read_response(path: Path) -> dict:
    """Read a worker's gate result, preserving infrastructure failures across the process boundary."""
    try:
        response = json.loads(path.read_text())
        if response["status"] == "infrastructure":
            raise InfrastructureFailure(response["reason"])
        result = response["result"]
        if response["status"] != "gate" or result["gate"] != "smoke" or \
                type(result["ok"]) is not bool or not isinstance(result["reason"], str):
            raise ValueError("invalid smoke verdict")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise InfrastructureFailure(f"no valid deploy smoke response at {path}: {error}") from error
    return result


def execute(request: dict) -> dict:
    """Run the smoke gate on the requested allocation and record the worker environment."""
    host = socket.gethostname()
    out = Path(request["out"])
    (out / "execution.json").write_text(json.dumps({
        "host": host, "job_id": os.environ["SLURM_JOB_ID"],
        "step_id": os.environ.get("SLURM_STEP_ID"), "python": sys.executable,
        "project": str(PROJECT), "embedder_gpus": os.environ.get("EMBEDDING_GPUS"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }, indent=1) + "\n")
    return gate_smoke(
        lambda: load_agent(request["candidate"], request["build_id"],
                           **agent_settings(request["agent"])),
        request["question"], out=out)


def main() -> None:
    """Execute one serialized request; leave an explicit response for the driver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    services.export()
    try:
        response = {"status": "gate", "result": execute(request)}
    except InfrastructureFailure as error:
        response = {"status": "infrastructure", "reason": str(error)}
    (Path(request["out"]) / "response.json").write_text(json.dumps(response, indent=1) + "\n")


if __name__ == "__main__":
    main()
