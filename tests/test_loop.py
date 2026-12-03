"""One iteration of the compile loop, with a scripted proposer and a scripted evaluation."""

from __future__ import annotations

import json

from evosearch.loop import run as loop
from tests.question_sets import (evaluator, experiment, no_live_model, project,  # noqa: F401
                                 scripted)


def test_one_iteration_proposes_evaluates_and_records(project, tmp_path):  # noqa: F811
    run_dir = tmp_path / "run"
    loop.run(experiment(project, iterations=1), run_dir, propose=scripted(),
             evaluate=evaluator(project))

    rows = loop.read_ledger(run_dir)
    assert [(row["candidate"], row["parent"], row["status"]) for row in rows] == \
        [("iter_000", None, "evaluated"), ("iter_001", "iter_000", "evaluated")]
    assert (run_dir / "workspace" / "candidates" / "iter_001" / "candidate.py").is_file()
    frontier = json.loads((run_dir / "frontier.json").read_text())
    assert frontier["objectives"] == [{"name": "accuracy", "direction": "max"}]
