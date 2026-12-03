"""Shared fixtures. The tests need neither the corpus nor a model, a node or a cluster.

**The suite is offline.** `no_network` refuses every network connection, so a test that would reach
a service fails rather than calling it. The node, the worker array and the smoke question are
replaced by stand-ins for every test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from evosearch.corpus import CorpusSpec

PROJECT = Path(__file__).resolve().parent.parent

#: Where a hand-built experiment dictionary points `_dir`, and the skill named relative to it.
FIXTURE_DIR = PROJECT / "experiments" / "common"
FIXTURE_SKILL = "SKILL.md"

#: The host every test's held node is on. No test may read the real allocation, which may be live.
TEST_NODE_HOST = "testnode"

#: A Qwen loop's window and reply, as `agent_settings` hands them over.
QWEN_SETTINGS = {"context_window": 262_144, "max_tokens": 10_000}

#: What a test's gate arguments carry for the smoke question. The agent is never built: the
#: `smoke_without_a_model` fixture stands in for the gate that would ask it.
SMOKE = {"agent_factory": lambda attached=None: None,
         "smoke_question": {"id": "smoke", "question": "Which two teams played?"}}


class Offline(RuntimeError):
    """Raised by anything a test reaches that would leave this process."""


@pytest.fixture(autouse=True, scope="session")
def no_network():
    """No test opens a network connection."""
    import socket

    def local_only(original):
        def connect(self, address):
            if self.family != socket.AF_UNIX:
                raise Offline(f"a test opened a network connection to {address}; the suite is "
                              f"offline")
            return original(self, address)
        return connect

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", local_only(socket.socket.connect))
        patch.setattr(socket.socket, "connect_ex", local_only(socket.socket.connect_ex))
        yield


@pytest.fixture(autouse=True)
def smoke_without_a_model(monkeypatch):
    """No test reaches a served model through the loop's smoke question; it passes as one would."""
    from evosearch.loop import run as loop
    from evosearch.loop.outcome import passed

    monkeypatch.setattr(loop, "gate_smoke", lambda factory, question, out: passed("smoke"))


@pytest.fixture(autouse=True)
def served_window(monkeypatch):
    """Every test's solver is served with the Qwen window, whatever the model is called."""
    from evosearch import services

    monkeypatch.setattr(services, "solver_window", lambda model: QWEN_SETTINGS["context_window"])


@pytest.fixture(autouse=True)
def answers_without_a_cluster(monkeypatch):
    """No test submits a worker array through the loop. The loop's `answer` step does nothing, and
    each test's own `evaluate` stands in for the answers and the grading."""
    from evosearch.loop import run as loop

    monkeypatch.setattr(loop, "answer_candidate", lambda **kwargs: None)


class FakeNode:
    """The shared node's modes, without a node: what it was asked to enter, and when."""

    def __init__(self, mode: str = "down") -> None:
        self.current = mode
        self.entered: list[str] = []

    def mode(self) -> str:
        return self.current

    def enter(self, mode: str) -> bool:
        wanted = "down" if mode == "embed" else mode
        if wanted == self.current:
            return False
        self.current = wanted
        self.entered.append(mode)
        return True


@pytest.fixture(autouse=True)
def fake_node(monkeypatch):
    """No test switches the real node: every coordinator a test makes gets this one."""
    from evosearch import run_group

    node = FakeNode()
    monkeypatch.setattr(run_group, "default_node", lambda: node)
    return node


@pytest.fixture(autouse=True)
def held_node(tmp_path_factory, monkeypatch):
    """A node allocation that exists only for the test, in place of `scratch/node.env`."""
    from evosearch import node

    path = tmp_path_factory.mktemp("node") / "node.env"
    path.write_text(f"NODE_JOB_ID=1\nNODE_HOST={TEST_NODE_HOST}\n")
    monkeypatch.setattr(node, "NODE_ENV", path)
    return path


#: The build execution a hand-made experiment's seed is pinned to.
SEED_EXEC = "20261005T000000_00000000"

#: The corpus a hand-made experiment's seeds were built from, as `experiment.load` records it.
SEED_ROOT = PROJECT / "tests" / "fixtures" / "seed_corpus"
SEED_CORPUS = {"sport": "basketball", "video_mode": "oracle", "corpus_root": str(SEED_ROOT),
               "corpus_fingerprint": CorpusSpec("basketball", "oracle", SEED_ROOT).fingerprint(),
               "scope": "all"}


def recorded_build(builds: Path, build_id: str, build_exec_id: str = SEED_EXEC,
                   **manifest) -> str:
    """A finished Oracle build execution under `builds`, as far as an experiment reads one.
    Returns its reference."""
    import json

    directory = Path(builds) / build_id / build_exec_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "build_manifest.json").write_text(json.dumps({
        "build_id": build_id, "build_exec_id": build_exec_id, **SEED_CORPUS, **manifest}))
    return f"{build_id}/{build_exec_id}"
