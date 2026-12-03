"""Where the services are.

Two sources, so no hostname is ever typed into code or passed by hand. `services.env` is tracked and
holds what never moves, such as Elasticsearch. The model services live on the shared node, and their
endpoints are composed by `evosearch.node` from the allocation `slurm/node.slurm` writes down — so
allocating a node or switching its mode never changes a tracked file. A solver model the node does
not serve is an external solver, on an allocation of its own that `evosearch.external_solver` writes
down the same way; `solver_url` picks between the two by the model's name.

**Never localhost.** Services live on whichever node SLURM gave them, and the loop and its workers
run elsewhere. `localhost:9200` only works if the caller happens to share a machine with the
service, which on a SLURM cluster is the one case that is never true in a real run.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["es_url", "agent_url", "solver_url", "judge_url", "build_url", "build_model", "node", "load",
           "export", "secret_names"]

PROJECT = Path(__file__).resolve().parent.parent
SERVICES_ENV = PROJECT / "services.env"

#: Credentials, such as `OPENAI_API_KEY`. **Its own file because `services.env` is in git** and this
#: must never be: it is listed in `.gitignore`, and a release strips it rather than shipping it.
SECRETS_ENV = PROJECT / "secrets.env"

def _read_env(path: Path) -> dict[str, str]:
    """`KEY=value` lines, skipping blanks and comments. Nothing when the file is not there."""
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip()
    return values


def secret_names() -> tuple[str, ...]:
    """The names `secrets.env` declares, for whoever must keep them away from a child process."""
    return tuple(_read_env(SECRETS_ENV))


def load() -> dict[str, str]:
    """Everything `services.env` declares, and the node's endpoints while a node is held.

    Environment variables win, so a run can override.
    """
    from evosearch import node

    values = _read_env(SERVICES_ENV)
    if node.NODE_ENV.is_file():
        held = node.allocation()
        values.update(node.endpoints(held["NODE_HOST"]))
        values["SERVICES_JOB_ID"] = held["NODE_JOB_ID"]
    values.update({k: v for k, v in os.environ.items() if k.startswith("VCC_")})
    return values


def export() -> dict[str, str]:
    """Put the endpoints, and the models they serve, into the process environment.

    For code that cannot import this module. `tools/` is inside the proposer's read surface and
    `services.py` is not, so a tool that needs an endpoint reads it from the environment and
    something outside the surface puts it there. Called by every entry point.

    The credentials in `secrets.env` go in the same way, so a hosted model's key reaches the client
    and the SLURM workers it submits without being exported by hand. An empty value is left out
    rather than set, so an unfilled line reads as no key rather than as a blank one.

    Existing values are not overwritten: a caller that set one deliberately keeps it.
    """
    from evosearch import node

    values = {k: v for k, v in _read_env(SECRETS_ENV).items() if v}
    values.update(load())
    served = node.config()[node.EVAL]
    values.setdefault("VCC_TOOL_MODEL", served["tool_model"]["model"])
    for key, value in values.items():
        os.environ.setdefault(key, value)
    return values


def _get(name: str, fallback: str) -> str:
    return load().get(name) or fallback


def node() -> str:
    """The node the models are being served from, or "" if no node is held.

    The evaluation workers are pure HTTP clients against those models, so this is where they belong:
    on the same machine as the service they spend their whole life talking to, rather than wherever
    SLURM happens to have room.
    """
    return _get("SERVICES_NODE", "")


def es_url() -> str:
    url = _get("VCC_ES_URL", "")
    if not url:
        raise RuntimeError("no Elasticsearch address: set VCC_ES_URL in services.env")
    return url


def agent_url() -> str:
    url = _get("VCC_AGENT_API_BASE", "")
    if not url:
        raise RuntimeError(
            "no agent endpoint: no node is held. Start one, then put it in eval mode:\n"
            "  scripts/start_node.sh\n  scripts/node_mode.sh eval")
    return url


def solver_url(model: str) -> str:
    """The endpoint serving `model`: the held node's agent service, or the external solver.

    Raises for a model neither serves, rather than sending its requests to a server that has not
    loaded it.
    """
    from evosearch import external_solver
    from evosearch import node as held_node

    local = held_node.agent_model()
    if model == local:
        return agent_url()
    profile = external_solver.config()
    if profile is not None and profile.service["model"] == model:
        return external_solver.endpoint()
    solver = f" and the external solver serves {profile.service['model']!r}" if profile else ""
    raise ValueError(f"no service serves {model!r}: the node serves {local!r}{solver}")


def solver_window(model: str) -> int:
    """The context window `model` is served with, from the same service `solver_url` picks."""
    from evosearch import external_solver
    from evosearch import node as held_node

    if model == held_node.agent_model():
        return int(held_node.config()[held_node.EVAL]["agent"]["max_model_len"])
    profile = external_solver.config()
    if profile is not None and profile.service["model"] == model:
        return int(profile.service["max_model_len"])
    raise ValueError(f"no service serves {model!r}")


def build_url() -> str:
    """Where a build's model servers are. Raises when `VCC_BUILD_API_BASE` is not set.

    **Never the agent's endpoint.** A representation whose `derive()` calls a model runs for hours at
    a concurrency chosen to saturate a server, and the build-model servers are up only while the node
    is in its model mode. A build sent to the evaluation server would be measured against a different
    model under a different load.
    """
    url = _get("VCC_BUILD_API_BASE", "")
    if not url:
        raise RuntimeError(
            "no build model endpoint: no node is held, and a build whose representation declares "
            "build_calls_model needs one. Start one with scripts/start_node.sh")
    return url


def build_model(api_base: str) -> str:
    """The model name every build endpoint in `api_base` serves.

    Raises when an endpoint does not answer or two endpoints serve different models, because a
    build's answers are only meaningful for the one model that gave them.
    """
    import httpx

    served = set()
    for endpoint in (part.strip() for part in api_base.split(",") if part.strip()):
        listed = httpx.get(f"{endpoint.rstrip('/')}/models", timeout=10).json()["data"]
        served.add(listed[0]["id"])
    if len(served) != 1:
        raise RuntimeError(f"the build endpoints {api_base} serve {sorted(served) or 'nothing'}, "
                           f"not one model.")
    return served.pop()


def judge_url() -> str:
    """Where the grader is: the node's agent server, which serves the judge model too.

    A run is judged only after every run in its cycle has its answers, so no worker array shares the
    server while it grades.
    """
    return _get("VCC_JUDGE_API_BASE", "") or agent_url()
