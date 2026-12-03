"""Porting a compiled corpus to an unseen corpus, from the port template, with no model, node or
cluster.

The deployment agent is a scripted writer and the research agent a stand-in. What is checked is the
connection: the template loads, the ported version runs on the target corpus's baseline build, and
the deployment ends with a record.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from evosearch import run_group
from evosearch.corpus import descriptions_root
from evosearch.ingest import identity
from evosearch.loop import deploy, skills as skill_set
from evosearch.loop.gates import gate_smoke
from evosearch.loop.workspace import PROJECT
from tests import question_sets
from tests.conftest import FakeNode

EVOLVED = '''
from evosearch.harness.agent import VideoResearchAgent
from evosearch.representations.flat_es import FlatES


class Candidate(VideoResearchAgent):
    representation = FlatES

# the change the run developed
'''

SOURCE_AGENT = {"max_turns": 7, "temperature": 0.6, "top_p": 0.95, "seed": 42, "max_tokens": 10000}


@pytest.fixture
def builds(tmp_path, monkeypatch):
    """Where the builds are, in place of `builds/`. Each corpus is taken to be as it was built."""
    root = tmp_path / "builds"
    monkeypatch.setattr(deploy, "BUILD_ROOT", root)
    monkeypatch.setattr(deploy, "current_fingerprint", lambda execution:
                        execution.corpus_fingerprint)
    return root


def corpus(root: Path, says: str) -> str:
    """A corpus root with a description saying `says`."""
    root.mkdir(parents=True)
    descriptions_root(root).mkdir()
    (descriptions_root(root) / "flat_es.txt").write_text(f"{says} description\n")
    return str(root)


def build(builds: Path, corpus_root: str, fingerprint: str) -> str:
    """A finished build of `corpus_root`. Returns its reference."""
    made = identity.new_execution(
        builds, "flat_es__all", representation="flat_es", sport="basketball", scope="all",
        namespace="", video_mode="oracle", corpus_root=corpus_root,
        corpus_fingerprint=fingerprint, evidence_execution="")
    (builds / made.reference / "build_manifest.json").write_text(json.dumps(
        {"representation": "flat_es", "problems": []}))
    return made.reference


def source_run(runs: Path, starting_build: str) -> None:
    """A finished compile run from `starting_build`, whose `iter_001` evolved one change."""
    run = runs / "evo_source"
    workspace = run / "workspace"
    candidate = workspace / "candidates" / "iter_001"
    candidate.mkdir(parents=True)
    skill_set.write_empty(workspace / "candidates" / "iter_000", 0)
    (candidate / "candidate.py").write_text(EVOLVED)
    (candidate / "proposal.json").write_text(json.dumps({"theme": "a change", "rebuild": False}))
    skill_set.write_empty(candidate, 1)
    (workspace / "SKILL.md").write_text("the compile instruction\n")
    (workspace / "feedback.md").write_text("what the run's proposer was told\n")
    (workspace / "benchmarks").mkdir()
    (workspace / "benchmarks" / "questions.json").write_text("[]")
    (workspace / "corpus_examples" / "flat_es__all").mkdir(parents=True)
    (workspace / "corpus_examples" / "flat_es__all" / "build_manifest.json").write_text("{}")
    (run / "manifest.json").write_text(json.dumps({
        "seeds": [{"substrate": "flat_es", "representation": "flat_es",
                   "build_id": starting_build, "class": None}],
        "agent": SOURCE_AGENT,
        "judge": {"model": "a-judge", "temperature": 0.0, "seed": 42, "max_output_tokens": 4096,
                  "sport": "basketball"}}))
    (run / "ledger.jsonl").write_text(
        json.dumps({"iter": 0, "candidate": "iter_000", "parent": None, "seed": "flat_es",
                    "status": "evaluated"}) + "\n"
        + json.dumps({"iter": 1, "candidate": "iter_001", "parent": "iter_000",
                      "status": "evaluated"}) + "\n")


def port_spec(tmp_path: Path, baseline: str) -> Path:
    """The port template, filled in to port `evo_source`'s iter_001 onto `baseline`."""
    spec = yaml.safe_load((PROJECT / "experiments/templates/port.yaml").read_text())
    spec["source_system"] = {"run": "evo_source", "candidate": "iter_001"}
    spec["target"] = {"baseline_build": baseline}
    spec["held_out_sets"] = ["dp_held_out"]
    shutil.copytree(PROJECT / "experiments/common", tmp_path / "experiments/common")
    directory = tmp_path / "experiments" / "basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc"
    directory.mkdir(parents=True)
    (directory / "deploy.yaml").write_text(yaml.safe_dump(spec))
    return directory / "deploy.yaml"


def deployment_agent(workspace, iteration, attempt, config=None, task=None):
    """Writes the evolved version, unchanged, as the port."""
    directory = workspace.iteration_dir(iteration, make=True)
    (directory / "candidate.py").write_text(EVOLVED)
    (directory / "proposal.json").write_text(json.dumps({"theme": "ported", "rebuild": False}))
    return True


class Agent:
    """The research agent the smoke question runs."""

    def predict(self, question):
        return "Pelicans and Raptors", {
            "turns_used": 2, "tools_called": ["search_documents"], "exhausted": False,
            "infrastructure": False, "error": None,
            "trajectory": [{"role": "user", "content": question["question"]},
                           {"role": "assistant", "content": "Pelicans and Raptors"}]}


def test_a_compiled_version_is_ported_onto_the_target_build(tmp_path, builds, monkeypatch):
    starting = build(builds, corpus(tmp_path / "four_seasons", "source"), "a" * 64)
    baseline = build(builds, corpus(tmp_path / "five_seasons", "target"), "b" * 64)
    source_run(tmp_path / "runs", starting)
    question_sets.write_split(tmp_path / "project", "dp_held_out", start=501, n=2)
    loaded = []

    def smoke_runner(*, candidate, build_id, agent, question, out):
        loaded.append((str(candidate), build_id))
        return gate_smoke(lambda: Agent(), question, out=out)

    monkeypatch.setattr(deploy, "run_smoke", smoke_runner)
    spec = deploy.load_spec(port_spec(tmp_path, baseline), runs=tmp_path / "runs",
                            project=tmp_path / "project")
    driver = deploy.prepare(spec, tmp_path / "runs" / "deploy" / spec["deploy_id"],
                            propose=deployment_agent)
    run_group.run_alone(driver, FakeNode())

    record = json.loads((driver.run_dir / deploy.RECORD).read_text())
    ported = driver.run_dir / "workspace" / "candidates" / "iter_001" / "candidate.py"
    assert record["deploy_id"] == "basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc"
    assert record["status"] == "finalized"
    assert record["build"]["execution"] == baseline and record["build"]["rebuilt"] is False
    assert loaded == [(str(ported), baseline)]
