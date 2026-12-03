"""Rows in, `val.json` out. The only place the answer key is read.

Three rules govern what a result may say.

**Accuracy is over every question asked**: `n_correct / n_total`. A judge reply with no readable
verdict is graded wrong; its row keeps the status `judge_parse_error`, and `val.json` counts them, so
it stays distinguishable from a wrong answer the judge actually gave.

**The proposer sees the answers and the judge's reasoning**, for the train and validation splits
only. The reported number comes from the test splits, whose answers never enter a workspace.
`val.json` carries `expected_answer` and the judge's `reason` beside each verdict, because a
proposer that can only see *wrong* cannot tell a near miss from a total miss:

    truth: Jordan Avery     answered: Sam Collins       a ranking or scoping bug
    truth: Jordan Avery     answered: the Lakers won    retrieval found nothing

Those need different fixes, and they are the same row when only the verdict is visible.

**No capability grouping, anywhere.** Working out what a set of failures has in common is the
proposer's job; "47 questions of this kind are at 0%" is a ready-made target. So results are never
grouped by kind of question.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from evosearch.eval.judge import CLEAN, PARSE_ERROR, JudgeConfig, Score, grade

__all__ = ["load_key", "score_rows", "summarise", "question_wall_s", "merge_shards",
           "write_val", "QUESTION_TIMEOUT", "SOLVER_API_ERROR"]

VAL_FILE = "val.json"
QUESTION_TIMEOUT = "question_timeout"
SOLVER_API_ERROR = "solver_api_error"


def load_key(path: Path | str) -> dict[str, str]:
    """`{question_id: expected_answer}`, from an answer file of `[{"id", "expected_answer"}]`.

    Read here and nowhere else. Every other module in this stage is reachable from a workspace, and
    this one is not — that is the whole of the leakage barrier, and it is a fact about the import
    graph rather than a policy anyone has to remember.

    Raises on any other shape, an entry missing either field, an empty answer, and an id given
    twice: each is a question that would be graded against something other than its answer.
    """
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list):
        raise ValueError(f"{path} should hold a list of {{id, expected_answer}}, "
                         f"got {type(raw).__name__}")
    key: dict[str, str] = {}
    for n, entry in enumerate(raw):
        if not isinstance(entry, dict) or "id" not in entry or "expected_answer" not in entry:
            raise ValueError(f"{path}: entry {n} is not an {{id, expected_answer}} pair")
        question_id, answer = str(entry["id"]), entry["expected_answer"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"{path}: {question_id} has no answer")
        if question_id in key:
            raise ValueError(f"{path}: {question_id} is given twice")
        key[question_id] = answer
    return key


def score_rows(rows: list[dict], key: dict[str, str], config: JudgeConfig,
               client: Any = None) -> list[dict]:
    """Every row graded: returns new rows, each with a `score`.

    Failed solver requests and question timeouts are scored wrong without calling the judge.
    Raises `KeyError` for a question with no key entry.
    """
    scored = []
    for row in rows:
        expected = key[str(row["id"])]
        if row.get("infrastructure"):
            score = Score(correct=False, score=0.0, judge_status=SOLVER_API_ERROR,
                          reason=row.get("error") or "solver request failed")
        elif row.get("timed_out"):
            score = Score(correct=False, score=0.0, judge_status=QUESTION_TIMEOUT,
                          reason=row.get("error") or "question timed out")
        else:
            score = grade(row.get("predicted_answer") or "", expected,
                          row.get("question") or "", config, client=client)
        scored.append({**row, "score": score.as_dict()})
    return scored


def summarise(rows: list[dict], n_total: int | None = None, harness: str | None = None,
              shards_missing: list[int] | None = None,
              key: dict[str, str] | None = None,
              query_batch_wall_s: float | None = None) -> dict:
    """`val.json`: the totals, the counts that explain them, and every row.

    Pass `key` for a run over train or validation questions and each row gains its
    `expected_answer`, so a wrong answer can be read as a near miss or a total miss. The judge's
    `reason` is already on the row and stays there.

    Omit `key` for a run over the held-out test set. Its answers are the one thing that must never
    become visible, and the way to keep that true is to not pass them here.

    `query_batch_wall_s` is how long the batch took across the workers, which only a caller that
    knows where they wrote can measure. It arrives here so that it and the questions it is divided
    by are written down together.

    Contains no capability grouping — see the module docstring.
    """
    statuses = Counter(r["score"]["judge_status"] for r in rows)
    correct = sum(1 for r in rows if r["score"]["correct"])
    asked = n_total if n_total is not None else len(rows)

    return {
        "harness": harness,
        "n_total": asked,
        "n_correct": correct,
        "accuracy": round(correct / asked, 4) if asked else 0.0,
        "judge": {CLEAN: statuses.get(CLEAN, 0), PARSE_ERROR: statuses.get(PARSE_ERROR, 0)},
        "timed_out": statuses.get(QUESTION_TIMEOUT, 0),
        "solver_api_error": statuses.get(SOLVER_API_ERROR, 0),
        "exhausted": sum(1 for r in rows if r.get("exhausted")),
        "turns_mean": round(sum(r.get("turns_used", 0) for r in rows) / len(rows), 2) if rows else 0,
        # Part of `turns_mean`, not carved out of it: an activation spends a turn like anything else
        # and the objective should feel it. Reported separately so a candidate that spent four turns
        # loading procedures and six researching is not read as one that researched for ten.
        "skill_turns_mean": round(sum(r.get("skill_turns") or 0 for r in rows) / len(rows), 2)
        if rows else 0,
        "skills_activated": dict(Counter(name for r in rows
                                         for name in (r.get("skills_activated") or []))),
        # Per question rather than total, so it means the same thing over eight questions and 288.
        # Prompt tokens are most of it, so this is mostly "how much did the agent read" — which is
        # what a candidate controls, and unlike wall time it does not move with what else is on the
        # node.
        "tokens_mean": round(sum((r.get("tokens") or {}).get("total_tokens", 0)
                                 for r in rows) / len(rows)) if rows else 0,
        # The reading tools' own model, kept apart from the line above and **None when no row
        # measured it**. A zero would claim a run that never counted this had free readers, which is
        # false in the direction that flatters it.
        **_tool_tokens_mean(rows),
        "wall_s": round(sum(r.get("wall_s", 0) or 0 for r in rows), 1),
        # **What one question costs, two ways, and they are not a rescaling of each other.** The
        # distribution has a long tail — a question that exhausts its turn budget can take many times
        # the typical one — so the mean counts that tail and the median describes the ordinary
        # question. A candidate can move one without moving the other, which is the whole reason both
        # are kept.
        #
        # Per question and free of how the work was spread over workers, so neither moves when the
        # shard count or the scheduler does.
        **question_wall_s(rows),
        # The same work seen as a batch under a fixed hardware budget: how long it actually took end
        # to end, and that over the questions in it. Parallelism is inside these rather than divided
        # out, which is what makes them the throughput view and not a property of one question.
        #
        # **Per question asked, not per question graded.** A candidate spent the time answering a
        # question whether or not the grader came back, and a denominator that moved with the grader
        # would let a bad night for it read as a cheaper candidate.
        "query_batch_wall_s": round(query_batch_wall_s, 1)
        if query_batch_wall_s is not None else None,
        "query_batch_cost": round(query_batch_wall_s / asked, 4)
        if query_batch_wall_s is not None and asked else None,
        "shards_missing": sorted(shards_missing or []),
        "rows": [_with_expected(r, key) for r in rows],
    }


def question_wall_s(rows: list[dict]) -> dict[str, float | None]:
    """`question_wall_s_mean` and `question_wall_s_median`, over every question asked.

    Both are None for no rows at all, rather than zero: nothing was measured, and a candidate that
    answered nothing did not answer instantly.

    Public because the same two statistics are taken over the train splits alone, and taking them
    another way would be a second definition of what one question costs.
    """
    walls = [r.get("wall_s") or 0 for r in rows]
    if not walls:
        return {"question_wall_s_mean": None, "question_wall_s_median": None}
    return {"question_wall_s_mean": round(sum(walls) / len(walls), 2),
            "question_wall_s_median": round(median(walls), 2)}


def _tool_tokens_mean(rows: list[dict]) -> dict[str, int | None]:
    """`{"tool_tokens_mean": n}`, or the same key with None when nothing measured it.

    Averaged over every row rather than over the rows that measured it, because a question whose
    tools read nothing genuinely cost nothing — the average is per question asked, like
    `tokens_mean` beside it.

    **None rather than absent, and never zero.** The key is always here because a name may be
    declared as an objective, and an objective missing from the summary drops out of every
    comparison. None rather than zero because a reading path that was never measured and one that
    read nothing are different facts about a candidate, and only the second is an achievement.
    """
    measured = [r for r in rows if r.get("tool_tokens") is not None]
    if not measured:
        return {"tool_tokens_mean": None}
    total = sum((r.get("tool_tokens") or {}).get("total_tokens", 0) for r in rows)
    return {"tool_tokens_mean": round(total / len(rows))}


def _with_expected(row: dict, key: dict[str, str] | None) -> dict:
    if not key:
        return row
    expected = key.get(str(row.get("id")))
    return row if expected is None else {**row, "expected_answer": expected}


def merge_shards(out: Path | str, of: int | None = None) -> tuple[list[dict], list[int]]:
    """Every shard's rows, and the numbers of the shards that wrote nothing.

    The missing list is the point. An array that never launched leaves nothing behind but an absent
    directory, so a shard that produced no file is named here — and the caller stops the run on it
    rather than scoring what is left. This function only reports; `loop/evaluate.py` decides.
    """
    out = Path(out)
    rows: list[dict] = []
    missing: list[int] = []

    single = out / "rows.jsonl"
    if of in (None, 0, 1) and single.is_file():
        return _read_rows(single), []

    for shard in range(of or 0):
        path = out / f"rows.shard{shard}of{of}.jsonl"
        found = _read_rows(path) if path.is_file() else []
        if not found:
            missing.append(shard)
        rows += found

    rows.sort(key=lambda r: r.get("position", 0))
    return rows, missing


def write_val(out: Path | str, summary: dict) -> Path:
    path = Path(out) / VAL_FILE
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return path


def _read_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue                    # a half-written last line: a killed job, not a reason to fail
    return rows
