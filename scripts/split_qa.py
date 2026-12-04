#!/usr/bin/env python3
"""Write each question set's answers from the QA files downloaded from Hugging Face.

A QA file, `benchmarks/qa/<set>.json`, holds each question of a set with its answer. A run reads the
questions from `benchmarks/sets/<set>/questions.json`, which is in the repository, and the answers
from `benchmarks/answers/<set>.json`, which is kept out of git and out of every workspace. This
writes the second from the first, after checking that the QA file's questions are the repository's.

    python scripts/split_qa.py
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
QA = PROJECT / "benchmarks" / "qa"
SETS = PROJECT / "benchmarks" / "sets"
ANSWERS = PROJECT / "benchmarks" / "answers"


def write_json(path: Path, rows: list[dict]) -> None:
    """Write `rows` in the layout of the repository's question files."""
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    sets = sorted(path.name for path in SETS.iterdir() if (path / "questions.json").is_file())
    missing = [name for name in sets if not (QA / f"{name}.json").is_file()]
    if missing:
        raise SystemExit(f"no QA file in {QA} for {', '.join(missing)}. Download them first, as the "
                         f"README shows.")
    ANSWERS.mkdir(exist_ok=True)
    for name in sets:
        qa = json.loads((QA / f"{name}.json").read_text())
        questions = json.loads((SETS / name / "questions.json").read_text())
        if [{"id": row["id"], "question": row["question"]} for row in qa] != questions:
            raise SystemExit(f"{QA / f'{name}.json'} does not hold the questions of "
                             f"{SETS / name / 'questions.json'}")
        write_json(ANSWERS / f"{name}.json",
                   [{"id": row["id"], "expected_answer": row["expected_answer"]} for row in qa])
        print(f"{name}: {len(qa)} answers")


if __name__ == "__main__":
    main()
