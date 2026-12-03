"""Question sets for tests that drive the loop: a project small enough to read.

Writes splits into a project under `tmp_path`, in the layout the loader reads, and builds experiments
from them with an explicit `roles:` block. Every test that needs question sets of its own takes them
from here, so where a set and its answers live is written down once.

The fixture `no_live_model` is autouse, so a test module that imports it runs every test without a
live model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evosearch import experiment as experiments
from evosearch.experiment import Split
from evosearch.loop import run as loop
from tests.conftest import SMOKE, FIXTURE_DIR, FIXTURE_SKILL, SEED_CORPUS

GOOD = '''
from evosearch.harness.agent import VideoResearchAgent
from evosearch.representations.flat_es import FlatES


class Candidate(VideoResearchAgent):
    representation = FlatES
'''

#: Questions in a split `write_split` writes when it is not told otherwise.
SPLIT_SIZE = 8

ACCURACY = [{"name": "accuracy", "direction": "max"}]

SMOKE_QUESTION = "Which two teams played in the game with game_id 176417?"


# ── a whole project ───────────────────────────────────────────────────────────

@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Two disjoint splits of eight questions each: one to train on and one to validate on."""
    write_split(tmp_path, "lt_base_train", start=1)
    write_split(tmp_path, "lt_base_val", start=101)
    return tmp_path


def write_split(project: Path, name: str, start: int, n: int = SPLIT_SIZE) -> None:
    """A question set of `n` questions, ids numbered from `start`. See `write_set`."""
    write_set(project, name, [f"q_{start + k:04d}" for k in range(n)])


def write_set(project: Path, name: str, ids: list[str]) -> None:
    """A question set and its answers, over these ids.

    Each question's text and answer carry its own id, so anything that leaks can be traced to the
    split it came from rather than only counted.
    """
    files = experiments.set_files(project, name)
    files["questions"].parent.mkdir(parents=True, exist_ok=True)
    files["answers"].parent.mkdir(parents=True, exist_ok=True)
    files["questions"].write_text(
        json.dumps([{"id": qid, "question": f"who did the thing in {qid}?"} for qid in ids]))
    files["answers"].write_text(
        json.dumps([{"id": qid, "expected_answer": f"the answer to {qid}"} for qid in ids]))


def split(project: Path, name: str) -> Split:
    """A split `write_split` wrote, resolved by the loader itself."""
    return experiments.resolve_split(project, name, name, Path(f"{name}.yaml"))


def experiment(project: Path, iterations: int = 2, objectives: list[dict] | None = None,
               train_size: int = 0, roles: dict | None = None,
               splits: dict[str, str] | None = None, baseline_from: str | None = None,
               experiment_id: str = "exp_local", repair_attempts: int = 2, **extra) -> dict:
    """An experiment over the project's splits, resolved as a loaded file would be.

    `splits` maps split names to set names and defaults to `base_train` and `base_val`. `roles`
    defaults to training on `base_train`, drawing `train_size` of it an iteration, and validating
    on `base_val`; passing both `roles` and a `train_size` raises, since only one of them can say
    how many questions are drawn. `extra` adds or replaces top-level fields, such as `seeds`.
    """
    if roles is not None and train_size:
        raise ValueError("pass the train size inside `roles`, or `train_size` alone")
    splits = splits or {"base_train": "lt_base_train", "base_val": "lt_base_val"}
    design = {
        "id": experiment_id, "representation": "flat_es", "build_id": "flat_es__smoke20",
        "splits": dict(splits),
        "roles": roles if roles is not None else {"train": {"base_train": train_size},
                                                   "validation": ["base_val"]},
        "objectives": objectives if objectives is not None else ACCURACY,
        "agent": {"model": "test-model", "temperature": 0.6, "top_p": 0.95, "seed": 42,
                  "max_tokens": 10000},
        "evaluation": {"question_timeout_s": 10800},
        "loop": {"iterations": iterations, "repair_attempts": repair_attempts,
                 "skill": FIXTURE_SKILL, "smoke_question": SMOKE_QUESTION},
        "_dir": FIXTURE_DIR, "_judge": None, "_corpus": SEED_CORPUS,
        **extra,
    }
    if baseline_from:
        design["baseline_from"] = baseline_from
    for name, set_name in splits.items():
        design[f"_{name}"] = split(project, set_name)
    experiments.resolve_roles(design, design["splits"], Path(f"{experiment_id}.yaml"))
    experiments._check_disjoint(design, Path(f"{experiment_id}.yaml"))
    first_train = experiments.splits_for(design, experiments.TRAIN)[0]
    design["_questions"] = design[f"_{first_train}"].questions
    design["_key"] = experiments._merged_key(design)
    return design


# ── a scripted evaluation that writes a real val.json ─────────────────────────

class Result:
    """What a real evaluation returns, minus the hours.

    Carries every number a real summary carries for the axes an experiment may select on, and not
    only the one a given test reads: a double that produced fewer would pass where the real thing is
    refused for being incomparable on a declared objective.
    """

    def __init__(self, val_path: Path, accuracy: float, n: int):
        self.val_path = val_path
        self.metrics = {"accuracy": accuracy,
                        "turns_mean": 12.0, "tokens_mean": 41000, "tool_tokens_mean": 900,
                        "wall_s": 2400.0, "question_wall_s_mean": 83.3,
                        "question_wall_s_median": 61.0, "query_batch_wall_s": 830.0,
                        "query_batch_cost": 28.8}
        self.shards_missing = []
        self.n_total = n


def evaluator(project: Path, pattern: list[bool | None] | None = None):
    """A scripted evaluation that writes real per-question results.

    `pattern` says, call by call, how the candidate does: True answers every question, False none,
    and None — what a call past the end of the pattern gets — every other question in id order.
    Raises on a question the project holds in no split, which is a combined file built from
    something other than the experiment's sets.
    """
    pattern = list(pattern or [])
    calls: list[dict] = []

    def evaluate(out, questions, **kwargs):
        verdict = pattern.pop(0) if pattern else None
        present = sorted(str(q["id"]) for q in json.loads(Path(questions).read_text()))
        unknown = sorted(set(present) - _project_ids(project))
        assert not unknown, f"the combined file holds questions in no split: {unknown}"

        rows = [{"id": qid, "answer": "x",
                 "score": {"judge_status": "clean",
                           "correct": verdict if verdict is not None else n % 2 == 0}}
                for n, qid in enumerate(present)]

        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        val = out / "val.json"
        val.write_text(json.dumps({"rows": rows, "n_total": len(rows)}))

        calls.append({"questions": Path(questions), "n": len(rows)})
        correct = sum(1 for r in rows if r["score"]["correct"])
        return Result(val, accuracy=round(correct / len(rows), 4), n=len(rows))

    evaluate.calls = calls
    return evaluate


def _project_ids(project: Path) -> set[str]:
    """Every question id in every set the project holds."""
    return {str(q["id"]) for path in (project / experiments.SETS).glob("*/questions.json")
            for q in json.loads(path.read_text())}


# ── a scripted proposer ───────────────────────────────────────────────────────

def scripted(parents=None, copy_parent=False, sources=None):
    """A proposer that writes the same working candidate every time.

    `parents` is what it names as its parent, attempt by attempt, for the policy that asks it to
    choose; `copy_parent` makes it start from that candidate's file the way the prompt asks, so a
    test can tell a candidate that descends from its parent from one that merely names it.
    `sources` are candidate bodies to write in turn instead of `GOOD`.
    """
    named = list(parents or [])
    bodies = list(sources or [])

    def propose(workspace, iteration, attempt, config=None):
        directory = workspace.iteration_dir(iteration, make=True)
        proposal = {"theme": "a change", "rebuild": False}
        body = bodies.pop(0) if bodies else None
        if named:
            proposal["parent"] = choice = named.pop(0)
            source = workspace.iteration_dir(int(choice.rpartition("_")[2])) / "candidate.py"
            if copy_parent and source.is_file():
                (directory / "candidate.py").write_text(source.read_text())
                (directory / "proposal.json").write_text(json.dumps(proposal))
                return True
        (directory / "candidate.py").write_text(body or GOOD)
        (directory / "proposal.json").write_text(json.dumps(proposal))
        return True

    return propose


# ── no live model ─────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def no_live_model(monkeypatch):
    """The gates run against the experiment's build with the smoke settings, not a served model."""
    monkeypatch.setattr(loop, "_gate_arguments",
                        lambda experiment, manifest, candidate, seed=None, inherited=None: {
                            "build": experiment.get("_build"),
                            "import_timeout_s": 300, **SMOKE})
