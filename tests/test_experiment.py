"""The compile template is a whole experiment once its build reference is filled in."""

from __future__ import annotations

import shutil

import yaml

from evosearch import experiment as experiments
from evosearch.loop.workspace import PROJECT
from tests.conftest import recorded_build
from tests.question_sets import write_split


def test_the_compile_template_loads(tmp_path):
    template = yaml.safe_load((PROJECT / "experiments/templates/compile.yaml").read_text())
    template["build_id"] = recorded_build(tmp_path / "builds", "raw_files__all")
    for start, name in enumerate(template["splits"].values()):
        write_split(tmp_path, name, start=100 * start + 1)
    name = "basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc"
    directory = tmp_path / "experiments" / name
    directory.mkdir(parents=True)
    (directory / "experiment.yaml").write_text(yaml.safe_dump(template))
    (tmp_path / "experiments/common").mkdir()
    shutil.copy(PROJECT / "experiments/common/SKILL.md", tmp_path / "experiments/common")

    loaded = experiments.load(name, project=tmp_path)

    assert loaded["id"] == name
    assert loaded["_build"] == [tmp_path / "builds" / template["build_id"]]
    # Versions are kept on the training questions; the validation and test sets stay out of the run.
    assert experiments.splits_for(loaded, experiments.TRAIN) == ("train",)
    assert experiments.splits_for(loaded, experiments.VALIDATION) == ("train",)
    assert set(loaded["_key"]) == set(loaded["_train"].key)
