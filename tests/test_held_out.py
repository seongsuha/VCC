"""Choosing a finished run's compiled version: every kept version is scored on the validation set,
and the most accurate is scored on the test set, whose answers are never written out."""

from __future__ import annotations

import json
from pathlib import Path

from evosearch import experiment as experiments
from evosearch.eval import report
from evosearch.eval.judge import JudgeConfig
from evosearch.loop import held_out
from tests.question_sets import split, write_split

#: Two axes, so every evolved version is kept: each is more accurate or cheaper than the others.
OBJECTIVES = [{"name": "accuracy", "direction": "max"}, {"name": "tokens_mean", "direction": "min"}]


def experiment(project: Path) -> dict:
    """Trained and kept on one split, chosen on a second, and tested on a third."""
    design = {
        "id": "exp_held_out", "representation": "flat_es", "build_id": "flat_es__smoke20",
        "evaluation": {"question_timeout_s": 10800}, "objectives": OBJECTIVES,
        "_train": split(project, "ht_train"), "_validation": split(project, "ht_validation"),
        "_test": split(project, "ht_test"),
        "_roles": {"train": {"train": 0}, "validation": ["train"], "test": ["test"]},
        "_judge": JudgeConfig(model="m", sport="basketball"),
    }
    design["_questions"] = design["_train"].questions
    design["_key"] = experiments._merged_key(design)
    return design


def run_dir(tmp_path: Path, design: dict) -> Path:
    """A finished run, as far as `evo select` reads one: a manifest, a ledger, and the candidates."""
    names = experiments.declared(design)
    directory = tmp_path / "run"
    for candidate in ("iter_001", "iter_002", "iter_003"):
        (directory / "workspace" / "candidates" / candidate).mkdir(parents=True)
        (directory / "workspace" / "candidates" / candidate / "candidate.py").write_text("# a candidate")
    (directory / "manifest.json").write_text(json.dumps({
        "run_id": "run", "experiment": "exp_held_out", "build_id": "flat_es__smoke20",
        "representation": "flat_es", "agent": {"seed": 42},
        "evaluation": {"question_timeout_s": 10800},
        "splits": {name: design[f"_{name}"].name for name in names},
        "split_sha256": {name: design[f"_{name}"].sha256 for name in names},
        "roles": {role: list(experiments.splits_for(design, role)) for role in experiments.ROLES},
        "objectives": OBJECTIVES, "git_commit": "a" * 40}))
    # The starting system is beaten on both axes; the three evolved versions are all kept.
    rows = [{"iter": 0, "candidate": "iter_000", "parent": None, "status": "evaluated",
             "metrics": {"accuracy": 0.5, "tokens_mean": 400}, "build_id": None},
            {"iter": 1, "candidate": "iter_001", "parent": "iter_000", "status": "evaluated",
             "metrics": {"accuracy": 0.8, "tokens_mean": 300}, "build_id": None},
            {"iter": 2, "candidate": "iter_002", "parent": "iter_000", "status": "evaluated",
             "metrics": {"accuracy": 0.7, "tokens_mean": 200}, "build_id": None},
            {"iter": 3, "candidate": "iter_003", "parent": "iter_000", "status": "evaluated",
             "metrics": {"accuracy": 0.6, "tokens_mean": 100}, "build_id": None}]
    (directory / "ledger.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return directory


def evaluator(measured: dict[str, tuple[bool, int]]):
    """A scripted evaluation: each candidate answers every question right or every one wrong, and
    spends the tokens per question it is given."""
    def evaluate(out, questions, key, **kwargs):
        right, tokens = measured[kwargs["harness"].rpartition("/")[2]]
        asked = json.loads(Path(questions).read_text())
        rows = [{"id": str(q["id"]), "answer": "x",
                 "score": {"judge_status": "clean", "correct": right}} for q in asked]
        Path(out).mkdir(parents=True, exist_ok=True)
        summary = report.summarise(rows, n_total=len(rows), harness=kwargs.get("harness"),
                                   key=None if kwargs.get("held_out") else key)
        val = report.write_val(Path(out), summary)

        class Result:
            val_path = val
            metrics = {"accuracy": 1.0 if right else 0.0, "tokens_mean": tokens, "turns_mean": 10}
            shards_missing: list[int] = []
            n_total = n_answered = len(rows)
        return Result()
    return evaluate


def test_the_most_accurate_on_validation_is_chosen_then_the_most_efficient(tmp_path):
    """iter_001 is the cheapest but wrong; iter_002 and iter_003 are equally accurate, and iter_003
    spends fewer tokens."""
    write_split(tmp_path, "ht_train", start=1, n=4)
    write_split(tmp_path, "ht_validation", start=101, n=4)
    write_split(tmp_path, "ht_test", start=201, n=4)
    design = experiment(tmp_path)
    directory = run_dir(tmp_path, design)

    chosen, metrics = held_out.select(directory, design, evaluate=evaluator(
        {"iter_001": (False, 100), "iter_002": (True, 300), "iter_003": (True, 200)}))

    assert sorted(metrics) == ["iter_001", "iter_002", "iter_003"]
    assert chosen == "iter_003"
    assert sorted(p.name for p in (directory / "test").iterdir()) == ["iter_003"]
    written = json.loads((directory / "test" / "iter_003" / "val.json").read_text())
    assert sorted(row["id"] for row in written["rows"]) == sorted(design["_test"].key)
    assert not any(answer in json.dumps(written) for answer in design["_test"].key.values())
