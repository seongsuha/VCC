"""Run one candidate over a question set. Answers only — no grading here.

Two reasons this does not grade. The obvious one is that grading needs the answer key, and the key
must not be reachable from anywhere a candidate or a proposer runs; keeping it out of this file is
what makes that physical rather than a rule. The less obvious one is that answering is hours of eight
workers and grading is minutes of one process, so they belong on different sides of a shard merge.

**Rows are written as they are produced, not at the end.** A run that dies at question 200 keeps 199
answers, and a partial file is a diagnosis where an absent one is a mystery.

The same function serves both paths. In-process for a smoke test or a small set; as a module for the
SLURM array, where each worker takes every *n*-th question:

    python -m evosearch.eval.runner --shard 3 --of 8 --questions … --out … \
        --model … --question-timeout-s …

Sharding is `index % of == shard` rather than a contiguous slice, so a missing worker leaves its
questions absent everywhere rather than a block missing from the middle — which `report.merge_shards`
then reports as a named gap instead of a short file that looks complete.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from evosearch.harness.deadline import QuestionTimeout, question_deadline
from evosearch.tools.base import IndexDefect

__all__ = ["answer_questions", "load_agent", "load_questions", "shard_of", "main",
           "class_from_file", "resolve_agent_class"]

ROWS_FILE = "rows.jsonl"
TRAJECTORIES = "trajectories"


def load_questions(path: Path | str) -> list[dict]:
    """The question set as given. No answers in it — see `benchmarks/answers/` for those."""
    questions = json.loads(Path(path).read_text())
    if not isinstance(questions, list):
        raise ValueError(f"{path} should hold a list of questions, got {type(questions).__name__}")
    return questions


def shard_of(questions: list[dict], shard: int | None, of: int | None) -> list[tuple[int, dict]]:
    """Every `of`-th question starting at `shard`, keeping each one's position in the full set.

    The position is kept because it is the only stable identifier of *where* a gap is when a shard
    goes missing.
    """
    numbered = list(enumerate(questions))
    if shard is None or of in (None, 0, 1):
        return numbered
    if not 0 <= shard < of:
        raise ValueError(f"shard {shard} is not in range for {of} shards")
    return [(i, q) for i, q in numbered if i % of == shard]


def answer_questions(agent: Any, questions: list[dict], out: Path | str,
                     question_timeout_s: int | None,
                     shard: int | None = None, of: int | None = None,
                     on_row: Callable[[dict], None] | None = None,
                     log: Any = None) -> list[dict]:
    """Answer each question, writing every row and trajectory as it goes.

    Never raises for one question. `predict()` already promises that, and this adds the same promise
    for anything that goes wrong around it — writing a trajectory, say — because the alternative is
    losing every other answer to one bad file handle. The exception is an `IndexDefect`, which is the
    index's rather than the question's, and ends the set.
    """
    out = Path(out)
    (out / TRAJECTORIES).mkdir(parents=True, exist_ok=True)
    rows_path = out / (ROWS_FILE if shard is None else f"rows.shard{shard}of{of}.jsonl")

    # The agent announces everything it does through `on_event`, and this is what listens.
    # Attached here because the run layout is this file's business: `predict()` does not know runs
    # exist.
    if log is None:
        from evosearch.harness.log import HarnessLog

        log = HarnessLog(out, shard=shard)
    agent.log = log

    rows: list[dict] = []
    with rows_path.open("w", encoding="utf-8") as handle:
        for position, question in shard_of(questions, shard, of):
            # Opened before the question and closed by the next one, because everything the loop
            # emits is filed under whichever question is current.
            log.question(str(question.get("id") or f"q_{position:04d}"),
                         question.get("question", ""))
            row = _answer_one(agent, question, position, out, question_timeout_s)
            log.answered(row["predicted_answer"], row["turns_used"], row["exhausted"])
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()                                  # so a killed job leaves what it had
            if on_row:
                try:
                    on_row(row)
                except Exception:                           # noqa: BLE001, S110
                    pass                                    # progress reporting is never fatal
    log.close()
    return rows


def _answer_one(agent: Any, question: dict, position: int, out: Path,
                question_timeout_s: int | None) -> dict:
    question_id = str(question.get("id") or f"q_{position:04d}")
    started = time.time()

    try:
        # Only the id and the question go to the candidate. The question set is allowed to carry more
        # — the proposer reads the answers while writing code — but a candidate is arbitrary Python
        # that could otherwise return whatever field it was handed instead of retrieving anything.
        # Evaluation workers pass the experiment's explicit deadline. The smoke gate deliberately
        # passes None because coordinator smoke calls run in worker threads, where POSIX process
        # signals cannot be installed.
        deadline = question_deadline(question_timeout_s) if question_timeout_s is not None \
            else contextlib.nullcontext()
        with deadline:
            answer, record = agent.predict({"id": question_id,
                                            "question": question.get("question", "")})
    except QuestionTimeout as failure:
        answer, record = "", {
            "turns_used": len({turn["turn"] for turn in failure.trajectory}),
            "tools_called": [turn["tool"] for turn in failure.trajectory
                             if turn.get("role") == "tool"],
            "exhausted": False, "infrastructure": False,
            "timed_out": True,
            "error": f"{type(failure).__name__}: {failure}",
            "tokens": _trajectory_tokens(failure.trajectory),
            "wall_s": round(time.time() - started, 2),
            "trajectory": failure.trajectory,
        }
    except IndexDefect:
        raise
    except Exception as failure:                            # noqa: BLE001
        # The seed's `predict()` catches its own failures, so one that escapes is the candidate's.
        return {"id": question_id, "position": position,
                "question": question.get("question", ""), "predicted_answer": "",
                "turns_used": 0, "tools_called": [], "exhausted": False,
                "infrastructure": False, "error": f"{type(failure).__name__}: {failure}",
                "wall_s": round(time.time() - started, 2), "trajectory": None}

    trajectory_path = _write_trajectory(out, question_id, record)
    return {"id": question_id, "position": position,
            "question": question.get("question", ""),
            "predicted_answer": answer,
            "turns_used": record.get("turns_used", 0),
            "tools_called": record.get("tools_called", []),
            "exhausted": bool(record.get("exhausted")),
            "infrastructure": bool(record.get("infrastructure")),
            "timed_out": bool(record.get("timed_out")),
            "error": record.get("error"),
            "tokens": record.get("tokens", {}),
            # None rather than `{}` when nothing measured it, so `summarise` can report it as
            # unmeasured instead of reporting that the reading tools were free.
            "tool_tokens": record.get("tool_tokens"),
            # Which skills were activated, in order, and the turns that cost. None when `predict()`
            # did not record them, which is a different fact from recording that none were used.
            "skill_turns": record.get("skill_turns"),
            "skills_activated": record.get("skills_activated"),
            "wall_s": record.get("wall_s", round(time.time() - started, 2)),
            "trajectory": trajectory_path}


def _trajectory_tokens(trajectory: list[dict]) -> dict[str, int]:
    """Token totals already recorded before a timeout interrupted the question."""
    totals: dict[str, int] = {}
    for entry in trajectory:
        for name, count in (entry.get("usage") or {}).items():
            if isinstance(count, int):
                totals[name] = totals.get(name, 0) + count
    return totals


def _write_trajectory(out: Path, question_id: str, record: dict) -> str | None:
    """The full record, which is what the proposer reads when diagnosing a question.

    Failing to write one costs a diagnosis, not an answer, so it must not raise.
    """
    relative = f"{TRAJECTORIES}/{_slug(question_id)}.json"
    try:
        (out / relative).write_text(json.dumps(record, ensure_ascii=False, indent=2))
        return relative
    except Exception:                                       # noqa: BLE001
        return None


def _slug(text: str) -> str:
    keep = [c if (c.isalnum() or c in "-_") else "-" for c in str(text)]
    return "".join(keep).strip("-")[:80] or "question"


def main(argv: Iterable[str] | None = None) -> int:
    """The SLURM worker. One process, one shard, no grading."""
    parser = argparse.ArgumentParser(description="answer a question set with one candidate")
    parser.add_argument("--questions", required=True, help="the question set (no answers)")
    parser.add_argument("--out", required=True, help="where rows and trajectories go")
    parser.add_argument("--candidate", help="path to candidate.py, or module:Class")
    parser.add_argument("--build-id", help="which index to attach to")
    parser.add_argument("--model", required=True, help="the solver model, as the experiment names it")
    parser.add_argument("--max-turns", type=int, help="override the agent's turn budget")
    parser.add_argument("--model-family", help="which conversation the model is held in; "
                                               "defaults to the agent's own")
    parser.add_argument("--agent-api-base", help="solver endpoint; defaults to the local service")
    parser.add_argument("--representation", help="which corpus arrangement the *seed* searches. "
                                                 "A candidate names its own and keeps it")
    parser.add_argument("--generate", help="JSON: temperature, top_p, seed, max_tokens, "
                                          "thinking_token_budget")
    parser.add_argument("--question-timeout-s", required=True, type=int,
                        help="wall-clock limit for one question")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--of", type=int)
    args = parser.parse_args(list(argv) if argv is not None else None)

    # The endpoints go into the environment before anything else runs. `tools/` is inside the
    # proposer's read surface and does not import `services`, so it reads them from there.
    from evosearch import services

    services.export()

    agent = load_agent(args.candidate, args.build_id, model=args.model,
                        max_turns=args.max_turns, representation=args.representation,
                        generate=json.loads(args.generate) if args.generate else None,
                        model_family=args.model_family, api_base=args.agent_api_base)
    questions = load_questions(args.questions)
    rows = answer_questions(agent, questions, args.out, args.question_timeout_s,
                            shard=args.shard, of=args.of)
    print(f"answered {len(rows)} question(s) into {args.out}")
    return 0


#: Where a hosted provider's key is read from. Absent, the key sent is `LOCAL_API_KEY`, which is what
#: a locally served model wants: vLLM requires the header and ignores the value.
API_KEY_VARIABLE = "OPENAI_API_KEY"
LOCAL_API_KEY = "EMPTY"


def agent_client(api_base: str | None = None, *, model: str, model_family: str | None = None) -> Any:
    """An OpenAI-compatible client for `api_base`, or for wherever `model` is served."""
    import os

    from openai import OpenAI

    from evosearch import services

    key = os.environ.get(API_KEY_VARIABLE)
    if model_family == "gpt5_responses" and not key:
        raise ValueError(f"{API_KEY_VARIABLE} is required for {model_family}")
    options = {"max_retries": 0} if model_family == "gpt5_responses" else {}
    return OpenAI(base_url=api_base or services.solver_url(model), api_key=key or LOCAL_API_KEY,
                  **options)


def resolve_agent_class(candidate: str | None) -> Any:
    """Resolve a candidate file, module:Class, or the unnamed seed without constructing it."""
    if not candidate:
        from evosearch.harness.agent import VideoResearchAgent

        return VideoResearchAgent

    name, _, class_name = str(candidate).partition(":")
    path = Path(name)
    if path.suffix == ".py" or path.is_file():
        return class_from_file(path, class_name)

    from importlib import import_module

    return getattr(import_module(name), class_name or "VideoResearchAgent")


def load_agent(candidate: str | None, build_id: str | None, model: str,
                client: Any = None, max_turns: int | None = None,
                representation: str | None = None, generate: dict | None = None,
                model_family: str | None = None, api_base: str | None = None) -> Any:
    """A path to a candidate file, or `module:Class`, or the seed agent when nothing is named.

    **The path form is what the loop uses.** `run.py` hands the evaluator a `Path` to
    `candidates/iter_NNN/candidate.py`, which is not an importable module name, so it is loaded from
    the file rather than imported as a dotted module.

    Loading by path also settles what a candidate's imports resolve to. The file is read from wherever
    it sits — inside a run's workspace — but `from evosearch.harness.agent import …` inside it
    resolves against the **installed package**, not the workspace's copy. An edit to the workspace
    copy therefore changes nothing, which is a fact the skill has to state.
    """
    if client is None:
        client = agent_client(api_base, model=model, model_family=model_family)

    agent_class = resolve_agent_class(candidate)

    # **The seed is told which representation to search; a candidate is not.** Choosing one is part
    # of what a candidate does, so passing it in both cases would overwrite that choice. The seed has
    # nothing to choose with — `VideoResearchAgent.representation` is None — so without this it
    # cannot be constructed at all, and every run begins with a baseline.
    chosen = None
    if not candidate and representation:
        from evosearch import representations

        chosen = representations.load(representation)

    return agent_class(build_id=build_id, model=model, client=client, max_turns=max_turns,
                       generate=generate, representation=chosen,
                       skills=_effective_skills(candidate), model_family=model_family)


def _effective_skills(candidate: str | None) -> dict | None:
    """The skills this candidate ended up with, from the record the loop wrote beside it.

    A candidate's own `skills` are what it *declares*; what it has is those applied over its
    parent's, and only the loop can see a lineage. So the answer is read from the file rather than
    from the class, and the gate reads the same file — the two cannot disagree about what ran.

    None where there is no record, which means no lineage rather than a missing one: a path handed
    straight to this function outside a run has no parent, and its declarations are all it has.
    """
    from evosearch.loop.skills import SKILLS_FILE, effective

    if not candidate:
        return None
    directory = Path(str(candidate).partition(":")[0]).parent
    return effective(directory) if (directory / SKILLS_FILE).is_file() else None


def class_from_file(path: Path, class_name: str = "") -> Any:
    """Import one candidate file and return its agent class.

    The module name carries the directory as well as the stem, because `candidate.py` is the same
    filename in every iteration and two loaded in one process would otherwise overwrite each other in
    `sys.modules` — the second would then run as the first, silently, and score it.

    With no class named, the one agent class in the file is found by `gates.find_candidate_class`,
    the function the candidate gates use. One rule in both places on purpose: "exactly one" is what
    the gate checks, so it must be what runs.
    """
    import importlib.util
    import sys

    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"no candidate at {path}")

    from evosearch.loop.gates import module_name as name_for

    module_name = name_for(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module              # so dataclasses and typing resolve
    spec.loader.exec_module(module)

    if class_name:
        return getattr(module, class_name)

    from evosearch.loop.gates import find_candidate_class

    found = find_candidate_class(module)
    if isinstance(found, str):                     # a sentence saying why there is not exactly one
        raise TypeError(f"{path}: {found}")
    return found


if __name__ == "__main__":                                  # pragma: no cover
    raise SystemExit(main())
