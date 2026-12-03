"""The shared GPU node: its configuration, its allocation, and the services each mode runs.

One allocation holds the node, and which services run on it is its mode. This module says what each
mode starts and where the services answer. It starts nothing: `scripts/node_mode.sh` runs the
commands composed here as named steps inside the allocation, and the names of those steps are the
only record of which mode the node is in.

    eval     svc_agent, svc_tool          the agent and judge, and the tool model
    model    build_llm0 … build_llmN      the build-time model servers
    embed    nothing                      a build's embedding shards take the GPUs
    down     nothing

Two files, with different owners. `configs/gpus.yaml` is tracked and says what the node runs.
`scratch/node.env` is written by `slurm/node.slurm` while the allocation is held, and says which job
and which host it is. The endpoints are composed from the two, so no tracked file changes when a
node is allocated or a mode is switched.

    python -m evosearch.node launch eval      the services a mode starts, one per line
    python -m evosearch.node mode STEP…       the mode these running step names are in
    python -m evosearch.node settings         the bounds and core counts, as shell lines
"""

from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["EVAL", "MODEL", "EMBED", "DOWN", "MODES", "NODE_ENV", "Service", "config",
           "allocation", "services", "service_steps", "mode_of", "endpoints", "capacity",
           "embedder_gpus", "agent_model", "settings", "vllm_environment"]

PROJECT = Path(__file__).resolve().parent.parent
GPUS_YAML = PROJECT / "configs" / "gpus.yaml"

#: Written by `slurm/node.slurm` while the allocation is held, removed when it is released.
NODE_ENV = PROJECT / "scratch" / "node.env"

EVAL = "eval"
MODEL = "model"
EMBED = "embed"
DOWN = "down"
MODES = (EVAL, MODEL, EMBED, DOWN)


def vllm_environment(block: dict) -> dict[str, str]:
    """The environment every vLLM server is started with: `single_node.vllm_environment` in
    `configs/gpus.yaml`."""
    return {str(key): str(value) for key, value in (block["vllm_environment"] or {}).items()}


@dataclass(frozen=True)
class Service:
    """One server a mode starts: the step it runs as, the devices and cores it takes, and its command.

    `node_local_tmp` gives the service a private TMPDIR of its own. The launcher places it under the
    worktree's directory for the held allocation and has vLLM use relative socket paths there.
    """

    step: str
    gpus: tuple[int, ...]
    cpus: int
    port: int
    command: tuple[str, ...]
    environment: dict[str, str] = field(default_factory=dict)
    node_local_tmp: bool = False

    def line(self) -> str:
        """The service as one tab-separated line: step, gpus, cpus, port, tmp, command."""
        return "\t".join([self.step, ",".join(map(str, self.gpus)), str(self.cpus), str(self.port),
                          "local" if self.node_local_tmp else "inherit",
                          shlex.join([f"{k}={v}" for k, v in self.environment.items()]
                                     + ["vllm", "serve", *self.command])])


def config() -> dict:
    """The `single_node` block of `configs/gpus.yaml`. Raises `KeyError` when there is none."""
    import yaml

    loaded = yaml.safe_load(GPUS_YAML.read_text())
    if "single_node" not in loaded:
        raise KeyError(f"{GPUS_YAML} has no single_node block")
    return loaded["single_node"]


def allocation() -> dict[str, str]:
    """The held allocation, from `scratch/node.env`. Raises `FileNotFoundError` when none is held."""
    if not NODE_ENV.is_file():
        raise FileNotFoundError(
            f"no node is held: {NODE_ENV} is absent. Start one with scripts/start_node.sh")
    values = {}
    for line in NODE_ENV.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            values[key.strip()] = value.strip()
    for key in ("NODE_JOB_ID", "NODE_HOST"):
        if not values.get(key):
            raise ValueError(f"{NODE_ENV} has no {key}")
    return values


def services(mode: str) -> list[Service]:
    """The services `mode` starts, in the order they are started. Raises `ValueError` for no mode."""
    if mode not in MODES:
        raise ValueError(f"{mode!r} is not a node mode; the modes are {', '.join(MODES)}")
    block = config()
    environment = vllm_environment(block)
    if mode == EVAL:
        agent, tool = block[EVAL]["agent"], block[EVAL]["tool_model"]
        return [
            Service(step="svc_agent", gpus=tuple(agent["gpus"]), cpus=agent["cpus"],
                    port=agent["port"], node_local_tmp=True, environment=dict(environment),
                    command=(agent["model"], "--host", "0.0.0.0", "--port", str(agent["port"]),
                             "--tensor-parallel-size", str(agent["tensor_parallel"]),
                             "--max-model-len", str(agent["max_model_len"]),
                             "--enable-prefix-caching", "--enable-auto-tool-choice",
                             "--tool-call-parser", agent["tool_call_parser"],
                             "--reasoning-parser", agent["reasoning_parser"])),
            Service(step="svc_tool", gpus=tuple(tool["gpus"]), cpus=tool["cpus"],
                    port=tool["port"], node_local_tmp=True, environment=dict(environment),
                    command=(tool["model"], "--host", "0.0.0.0", "--port", str(tool["port"]),
                             "--max-model-len", str(tool["max_model_len"]),
                             "--reasoning-parser", tool["reasoning_parser"])),
        ]
    if mode == MODEL:
        server = block[MODEL]["build_llm"]
        tp = server["tensor_parallel"]
        return [Service(step=f"build_llm{copy}", gpus=tuple(range(copy * tp, (copy + 1) * tp)),
                        cpus=server["cpus"], port=server["port"] + copy,
                        environment=dict(environment),
                        command=(server["model"], "--host", "0.0.0.0",
                                 "--port", str(server["port"] + copy),
                                 "--tensor-parallel-size", str(tp),
                                 "--max-model-len", str(server["max_model_len"]),
                                 "--enable-prefix-caching",
                                 "--reasoning-parser", server["reasoning_parser"]))
                for copy in range(server["copies"])]
    return []


def service_steps() -> set[str]:
    """Every step name a mode can start."""
    return {service.step for mode in MODES for service in services(mode)}


def mode_of(steps: set[str]) -> str:
    """The mode a set of running step names is in. Raises `ValueError` when it matches none.

    Steps that are not services — a build's derive or its shards — say nothing about the mode and are
    left out. A partial set of one mode's services is no mode at all: a server died, or a switch was
    interrupted, and the node has to be taken down before it is used.
    """
    running = steps & service_steps()
    if not running:
        return DOWN
    for mode in (EVAL, MODEL):
        if running == {service.step for service in services(mode)}:
            return mode
    raise ValueError(f"the running service steps {', '.join(sorted(running))} are no mode's "
                     f"complete set")


def endpoints(host: str) -> dict[str, str]:
    """The service endpoints on `host`, under the names every client reads. The judge's endpoint is
    the agent's."""
    block = config()
    agent = f"http://{host}:{block[EVAL]['agent']['port']}/v1"
    server = block[MODEL]["build_llm"]
    return {
        "VCC_AGENT_API_BASE": agent,
        "VCC_JUDGE_API_BASE": agent,
        "VCC_TOOL_API_BASE": f"http://{host}:{block[EVAL]['tool_model']['port']}/v1",
        "VCC_BUILD_API_BASE": ",".join(f"http://{host}:{server['port'] + copy}/v1"
                                       for copy in range(server["copies"])),
        "SERVICES_NODE": host,
    }


def capacity() -> int:
    """How many runs may evaluate at once on the node. Raises when the capacity is not written."""
    block = config()
    if "capacity" not in block or "max_concurrent_evaluations" not in (block["capacity"] or {}):
        raise KeyError(f"{GPUS_YAML} single_node has no capacity.max_concurrent_evaluations")
    value = block["capacity"]["max_concurrent_evaluations"]
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"capacity.max_concurrent_evaluations is {value!r}, not a positive count")
    return value


def embedder_gpus() -> list[int]:
    """The devices the evaluation workers' query embedder takes, in eval mode."""
    return [g for g in config()[EVAL]["embedder"]["gpus"] if isinstance(g, int)]


def agent_model() -> str:
    """The model name the agent's server is started with."""
    return config()[EVAL]["agent"]["model"]


def settings() -> dict[str, int]:
    """The bounds and core counts the shell scripts read, under the names they read them by."""
    block = config()
    release = block["release"]
    return {"READY_S": block["ready_s"], "FREE_MIB": release["free_mib"],
            "WAIT_S": release["wait_s"], "PROBE_S": release["probe_s"],
            "BUILD_CPUS": block["build"]["cpus"], "SHARD_CPUS": block["embed"]["cpus_per_shard"]}


def main(argv: list[str]) -> int:
    """The command line `scripts/node_mode.sh` reads. Returns the exit status."""
    if argv[:1] == ["launch"] and len(argv) == 2:
        for service in services(argv[1]):
            print(service.line())
        return 0
    if argv[:1] == ["mode"]:
        try:
            print(mode_of(set(argv[1:])))
        except ValueError as refusal:
            print(refusal, file=sys.stderr)
            return 1
        return 0
    if argv == ["settings"]:
        for name, value in settings().items():
            print(f"{name}={int(value)}")
        return 0
    print("usage: python -m evosearch.node launch MODE | mode STEP… | settings", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
