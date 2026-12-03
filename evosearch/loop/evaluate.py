"""Run one candidate over the whole question set, on the cluster, and grade what comes back.

Eight workers, because a few hundred questions against a 30-turn agent in one process is about a day.
The workers are HTTP clients against the served models, so this contends for the model service rather
than for the cluster.

    submit an array of 8      each worker takes every 8th question
    wait                      squeue until the array is gone
    merge                     and name any shard that wrote nothing
    count                     every question answered, or this is not a result
    time                      the slowest worker, which is what the batch cost
    judge                     every row, one request at a time, temperature 0
    write val.json            into the iteration's eval/ directory

`answer` is the first five steps and `evaluate` all seven; given answers already on disk, `evaluate`
only merges and grades them. The loop runs the two halves as separate phases.

**Our own failures must never be charged to a candidate**, and everything that could be one raises
rather than becoming a row:

    the submission never happened     sbatch refused, no job id came back, or the environment the
                                      workers need is not there
    a shard wrote nothing             its questions were never asked
    a shard was cut short             every file is there and some are short, which is what SLURM's
                                      own wall-clock limit leaves behind
    a worker left no summary          its time is unmeasured, and a maximum over the rest would say
                                      the batch was quicker than it was

An array that never launches leaves nothing behind but an absent directory, and the gates having
passed makes it look like the work is under way. A cut-short one is worse, because it leaves a number
— one measured over part of the set, which would sit on the frontier beside candidates measured over
all of it.

`submit` is a parameter with a default. The real one shells out to `sbatch`; tests pass one that writes
shard files directly. A test cannot take six hours and occupy eight array slots, and that is the
only reason for the seam — the design does not need it.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from evosearch.eval import report
from evosearch.eval.judge import JudgeConfig
from evosearch.loop.outcome import InfrastructureFailure

__all__ = ["Evaluation", "Answers", "METRIC_NAMES", "MEASURED", "FROM_THE_LOOP", "evaluate", "answer",
           "submit_array", "wait_for", "embedder_gpus", "answers_present", "worker_elapsed",
           "agent_settings", "SHARDS", "POLL_S"]

#: What an experiment's `agent` block may say about generation. Anything else there is for the
#: harness rather than the model call — `max_turns` and `model` travel on their own.
#:
#: **A name missing from here is dropped without a word.** The experiment file still reads as though the
#: setting were in force, and the run is of something else.
GENERATION_SETTINGS = ("temperature", "top_p", "seed", "max_tokens", "thinking_token_budget",
                       "reasoning_effort", "max_output_tokens", "context_window",
                       "parallel_tool_calls")

#: What a Qwen experiment must declare, since the request carries only what is declared.
QWEN_GENERATION = ("temperature", "top_p", "seed", "max_tokens")


def agent_settings(agent: dict[str, Any]) -> dict[str, Any]:
    """What `load_agent` is given from an experiment's `agent` block: its model, turn budget,
    conversation and generation settings. Every worker of an evaluation receives these, and so does
    anything else that builds the agent to stand for it, such as a smoke question."""
    if "api_base" in agent and (not isinstance(agent["api_base"], str)
                                or not agent["api_base"].strip()
                                or agent["api_base"] != agent["api_base"].strip()):
        raise ValueError("agent.api_base must be a non-empty endpoint")
    if agent.get("model_family") == "gpt5_responses":
        if "api_base" not in agent:
            raise ValueError("agent.api_base is required for a hosted GPT solver")
        model = agent.get("model")
        if not isinstance(model, str) or not model.strip() or model != model.strip():
            raise ValueError("agent.model is required for a hosted GPT solver")
    generate = {k: v for k, v in agent.items() if k in GENERATION_SETTINGS}
    if (agent.get("model_family") or "qwen") == "qwen":
        missing = [key for key in QWEN_GENERATION if key not in agent]
        if missing:
            raise ValueError(f"agent.{', agent.'.join(missing)} required for a Qwen solver")
        # A served model's window is the one its server was started with.
        from evosearch import services

        generate["context_window"] = services.solver_window(agent.get("model"))
    return {"model": agent.get("model"), "max_turns": agent.get("max_turns"),
            "model_family": agent.get("model_family"),
            **({"api_base": agent["api_base"]} if "api_base" in agent else {}),
            "generate": generate}


SHARDS = 8
POLL_S = 60

#: The array's own wall-clock limit, as `slurm/evaluate.slurm` declares it. Mirrored here rather than
#: parsed out of the script, which would put a shell-script parse on the path of every evaluation,
#: so a change to the script's `--time` has to be made here too.
ARRAY_TIME_LIMIT_S = 12 * 3600

#: The outer bound before an array is declared stuck, and **longer than the array's own limit on
#: purpose.** SLURM should be what ends a job that is running too long: it leaves the shard files and
#: the trajectories on disk, where they say what the candidate was doing, and giving up first leaves
#: nothing to read.
#:
#: So what this bounds is how long an array may sit *pending*, which SLURM does not bound at all and
#: which costs nothing while it waits.
MAX_WAIT_S = ARRAY_TIME_LIMIT_S + 12 * 3600


def embedder_gpus() -> list[int]:
    """Which devices the workers' query embedder may use, from `configs/gpus.yaml`.

    See the `embedder` block in that file.
    """
    from evosearch import node

    return node.embedder_gpus()


#: What the evaluation measures itself. Every one of these is a key of the summary it writes.
MEASURED = ("accuracy", "n_correct", "turns_mean", "tokens_mean", "tool_tokens_mean", "wall_s",
            "question_wall_s_mean", "question_wall_s_median",
            "query_batch_wall_s", "query_batch_cost")

#: What only the loop can put on a row. The evaluation is handed one questions file and never learns
#: it was several, so a per-split number is not a thing it could produce; and a build cost belongs to
#: the substrate rather than to the questions asked of it.
FROM_THE_LOOP = ("quality", "build_wall_s")

#: The names an experiment may declare as objectives, which `evo doctor` checks a run against before
#: it starts. A row carries every number the summary produced rather than these, so this list decides
#: what may be *optimised*, never what is recorded.
#:
#: **Declaring an objective that is not measured breaks the frontier silently.** `dominates` skips an
#: axis either side lacks, so a name nothing produces drops out of every comparison, and the run
#: optimises the remaining axes while claiming to optimise this one. Refusing early is why this list
#: exists at all.
#:
#: **A name here may still be missing from one candidate's row**, and `tool_tokens_mean` is the case:
#: None rather than zero when nothing measured it, which is what a candidate that replaces or removes
#: the reader produces. That stays as it is on the row, because absent and zero are different facts
#: about a candidate.
#:
#: What it may not be is a *declared objective* with no value. An axis a candidate has no value for
#: drops out of every comparison it takes part in, so such a candidate is not ranked low on that
#: axis — it is ranked on the others, and a cheap one then dominates every candidate that measured
#: all of them. The loop refuses to record an evaluated row that is short of a declared objective.
METRIC_NAMES = MEASURED + FROM_THE_LOOP


@dataclass
class Evaluation:
    """What one candidate scored, and enough about how to tell a bad run from a bad candidate."""

    val_path: Path
    metrics: dict[str, Any]
    shards_missing: list[int]
    n_total: int
    n_answered: int

    @property
    def complete(self) -> bool:
        """Every question answered, and no shard missing."""
        return not self.shards_missing and self.n_answered == self.n_total


@dataclass
class Answers:
    """Every question answered and merged, with how long each worker took. Nothing graded yet."""

    rows: list[dict]
    missing: list[int]
    questions_total: int
    elapsed: dict[int, float]


def evaluate(candidate: Path | str, out: Path | str, questions: Path | str,
             key: dict[str, str], judge: JudgeConfig, build_id: str | None = None,
             harness: str | None = None,
             shards: int = SHARDS, submit: Callable[..., Any] | None = None,
             judge_client: Any = None, agent: dict | None = None,
             representation: str | None = None, held_out: bool = False, *,
             question_timeout_s: int) -> Evaluation:
    """Answer, merge, grade, write. Returns what the ledger needs.

    `held_out` says which set this is, and the only thing it changes is whether each row carries its
    expected answer. On train and validation questions it does: a proposer that can only see *wrong*
    cannot tell a near miss from a total miss, and those need different fixes. On the test splits it
    must not — those answers are measured once and are the one thing that may never become readable.

    The key is needed either way, because grading is what it is for. When `answer` has already put
    every answer on disk, this only merges and grades them.
    """
    answered = answer(candidate, out, questions, build_id=build_id, shards=shards, submit=submit,
                      agent=agent, representation=representation,
                      question_timeout_s=question_timeout_s)
    return _grade(answered, Path(out), key, judge, harness=harness, judge_client=judge_client,
                  held_out=held_out)


def answer(candidate: Path | str | None, out: Path | str, questions: Path | str,
           build_id: str | None, shards: int = SHARDS,
           submit: Callable[..., Any] | None = None, agent: dict | None = None,
           representation: str | None = None, *, question_timeout_s: int) -> Answers:
    """Every question answered by the worker array, merged and checked complete. Grades nothing.

    Raises `InfrastructureFailure` for a shard that wrote nothing, an array cut short, or a worker
    that left no summary: each is ours, and the answers that do exist are kept for a resume.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    submit = submit or submit_array
    questions_total = len(report.json.loads(Path(questions).read_text()))
    if not questions_total:
        raise ValueError("cannot evaluate an empty question set")
    shards = min(shards, questions_total)

    # **Answering again is hours; grading again is minutes.** A run that halted after the shards
    # finished has every answer on disk, so a resume that re-submitted the array would spend the
    # expensive half reproducing what it already has.
    if answers_present(out, shards, questions):
        print(f"  answers already in {out}, so the shards are not resubmitted")
    else:
        handle = submit(candidate=Path(candidate) if candidate else None, out=out,
                        questions=Path(questions), build_id=build_id, shards=shards,
                        agent=agent or {}, representation=representation,
                        question_timeout_s=question_timeout_s)
        wait_for(handle)

    rows, missing = report.merge_shards(out, of=shards)
    if missing:
        raise InfrastructureFailure(
            f"shard {', '.join(str(s) for s in missing)} of {shards} wrote no rows into {out}. "
            f"Their questions were never answered, so there is no result to record. Fix the cause "
            f"and resume — the shards that did finish are kept and will not be re-run.")

    # **An array that was cut short, rather than one that never ran.** Every shard wrote something,
    # so nothing above noticed; a worker opens its file before it answers anything and SLURM's own
    # wall-clock limit kills it part-way through. Scored, this candidate would go onto the frontier
    # measured over part of the set and compete with candidates measured over all of it.
    #
    # Before the judge rather than after, because grading a truncated set spends the grader to
    # produce a number that cannot be used.
    if len(rows) < questions_total:
        raise InfrastructureFailure(
            f"the shards answered {len(rows)} of {questions_total} questions in {out}, and no shard "
            f"is missing outright — so this is an array that was cut short rather than one that "
            f"never ran, most often by SLURM's own wall-clock limit. Fix the cause and resume; the "
            f"array is submitted again from the start, because a worker rewrites its shard file "
            f"rather than adding to it. A set that cannot finish inside the array's time limit will "
            f"arrive back here, and needs that limit raised rather than another attempt.")

    # **A maximum over seven of eight workers understates the batch**, and understating it is the
    # direction that flatters a candidate. A worker that died before its first question wrote no
    # summary, so a missing one is a worker that did not run rather than one that was quick.
    #
    # Before the judge, for the same reason the count above is: this cannot produce a usable number,
    # so grading first would spend the grader to find that out.
    elapsed = worker_elapsed(out, shards)
    silent = [shard for shard in range(shards) if shard not in elapsed]
    if silent:
        raise InfrastructureFailure(
            f"worker {', '.join(str(s) for s in silent)} of {shards} left no summary in {out}, so "
            f"how long the batch took cannot be measured over all of them. The answers are kept; "
            f"fix the cause and resume.")
    return Answers(rows=rows, missing=missing, questions_total=questions_total, elapsed=elapsed)


def _grade(answered: Answers, out: Path, key: dict[str, str], judge: JudgeConfig,
           harness: str | None, judge_client: Any, held_out: bool) -> Evaluation:
    """Grade the answers, summarise and write `val.json`. Returns what the ledger needs."""
    rows, missing, elapsed = answered.rows, answered.missing, answered.elapsed
    questions_total = answered.questions_total
    scored = report.score_rows(rows, key, judge, client=judge_client)
    summary = report.summarise(scored, n_total=questions_total, harness=harness,
                               shards_missing=missing, key=None if held_out else key,
                               query_batch_wall_s=max(elapsed.values()))

    val_path = report.write_val(out, summary)

    return Evaluation(
        val_path=val_path,
        # **Every number the evaluation produced, not a chosen few.** A row that carries a projection
        # is a second copy of the measurements, and a copy made under one list cannot answer a
        # question asked later — an old row simply has no value for an axis added since, and the
        # frontier then compares it on the other axes alone. Recording all of them costs a few keys
        # and means declaring an objective never needs this file changed.
        #
        # Numbers, and a declarable name whose value could not be taken. The summary also carries the
        # judge's counts, the missing-shard list and which candidate it describes — read from
        # `val.json`, and not things to optimise.
        metrics={name: value for name, value in summary.items()
                 if (isinstance(value, (int, float)) and not isinstance(value, bool))
                 or (value is None and name in METRIC_NAMES)},
        shards_missing=missing,
        n_total=summary["n_total"], n_answered=len(rows))


def worker_elapsed(out: Path, shards: int) -> dict[int, float]:
    """How long each worker spent answering, by shard, from the summary it wrote for itself.

    A shard with no summary, or one whose summary cannot be read, is absent rather than zero — the
    caller decides what a missing worker means, and here it means the batch cannot be measured.

    The clock inside each summary starts once the agent is built, its representation attached and
    the query embedder loaded, so what these measure is answering rather than starting up. Taking
    the largest of them is therefore the batch's makespan with the workers' staggered starts left
    out, which is the scheduler's behaviour rather than the candidate's.
    """
    found: dict[int, float] = {}
    for shard in range(shards):
        path = Path(out) / f"summary.shard{shard}.json"
        try:
            elapsed = json.loads(path.read_text())["elapsed_s"]
        except (OSError, ValueError, KeyError):
            continue
        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
            found[shard] = float(elapsed)
    return found


def answers_present(out: Path, shards: int, questions: Path | str) -> bool:
    """Has every question already been answered?

    Counted from the rows rather than from the presence of the files, and that distinction is the
    whole of it. **A worker opens its shard file before it answers anything**, so an array killed
    part-way leaves a file for every shard with some of them short — and a check on existence would
    report the expensive half as done, skip the resubmission, and hand back the same truncated
    result on every resume. The run would then halt on it forever.

    Counting also makes the resume cheap in the ordinary case it exists for: a run that stopped
    after the shards finished has every answer on disk, and only the grading is redone.
    """
    rows, missing = report.merge_shards(Path(out), of=shards)
    if missing:
        return False
    return len(rows) >= len(report.json.loads(Path(questions).read_text()))


# ── the cluster ───────────────────────────────────────────────────────────────

@dataclass
class ArrayJob:
    """A submitted array, and what is needed to wait for it."""

    job_id: str
    shards: int
    out: Path
    poll_s: int = POLL_S
    max_wait_s: int = MAX_WAIT_S


def submit_array(candidate: Path | None, out: Path, questions: Path, build_id: str | None,
                 shards: int = SHARDS, agent: dict | None = None,
                 representation: str | None = None, *, question_timeout_s: int) -> ArrayJob:
    """`sbatch --array=0-7`, and hand back the job id.

    Fails loudly if sbatch is not there or refuses. A submission that quietly did not happen is
    indistinguishable from one that is still queued.
    """
    import os

    project = Path(__file__).resolve().parent.parent.parent
    script = project / "slurm" / "evaluate.slurm"

    # **Where SLURM puts its own output.** Without this it defaults to the directory the run was
    # launched from — the project root — where eight `slurm-<job>_<shard>.out` files would make the
    # tree dirty, so the commit the next run records would no longer describe the tree it ran from.
    #
    # The script writes its own per-shard log beside this one. This catches what happens **before**
    # the script gets going, which the script's own log cannot.
    logs = Path(out) / "worker_logs"
    logs.mkdir(parents=True, exist_ok=True)
    # **The workers run where the models are.** They are pure HTTP clients against the served
    # model, so another node sends every request across the network for no reason. If that node is
    # full the array queues rather than running elsewhere, which is said out loud below so it does
    # not read as a hang.
    from evosearch import services

    where = services.node()
    if not where:
        raise InfrastructureFailure("no node is held, so there is nowhere the models are served")
    print(f"  workers pinned to {where}, where the models are served")

    command = ["sbatch", "--parsable", f"--array=0-{shards - 1}",
               f"--output={logs}/slurm_%A_%a.out", f"--error={logs}/slurm_%A_%a.err",
               f"--nodelist={where}", str(script)]
    settings = agent_settings(agent or {})
    environment = {
        # **What the script asks for on its first line**, and what a normally-launched run does not
        # have in its environment to inherit. Without it every worker exits with
        # `PROJECT_ROOT must be set` before doing anything.
        "PROJECT_ROOT": str(project),
        "CONDA_PROFILE": os.environ.get("CONDA_PROFILE", ""),
        "CONDA_ENV": os.environ.get("CONDA_ENV", ""),
        # Empty means the seed harness — iteration 0 has no candidate file, and the slurm script
        # passes `--candidate` only when this is set.
        "EVO_CANDIDATE": str(candidate) if candidate else "",
        "EVO_OUT": str(out),
        "EVO_QUESTIONS": str(questions), "EVO_SHARDS": str(shards),
        "EVO_BUILD_ID": build_id or "",
        # The solver model the experiment names. Required: the runner has no default.
        "EVO_MODEL": str(settings["model"] or ""),
        "EVO_MAX_TURNS": str(settings["max_turns"] or ""),
        # Which conversation the model is held in. Empty means the agent's own, which is the Qwen
        # one unless a candidate says otherwise.
        "EVO_MODEL_FAMILY": str(settings["model_family"] or ""),
        "EVO_AGENT_API_BASE": str(settings.get("api_base") or ""),
        # Which arrangement of the corpus the *seed* searches. A candidate names its own and keeps
        # it — see `evosearch.eval.runner.load_agent`. Without it the seed has no representation
        # and cannot be built.
        "EVO_REPRESENTATION": str(representation or ""),
        # The model call reads these, so an experiment file saying `seed: 42` only means anything if
        # they arrive here. Which names travel is `GENERATION_SETTINGS`.
        "EVO_GENERATE": json.dumps(settings["generate"]),
        "EVO_QUESTION_TIMEOUT_S": str(question_timeout_s),
        # **Which GPUs the query embedder may use.** Every worker loads bge-m3 in its own process
        # and none of them is granted a GPU, so without this torch takes `cuda:0` — the agent
        # model's first rank — and all eight die out of memory before their first turn.
        #
        # Read here rather than in the worker: `configs/gpus.yaml` is the single place GPU
        # assignment lives, and `ingest/` is inside the proposer's read surface, where the extracted
        # workspace has no `configs/` to read.
        "EMBEDDING_GPUS": ",".join(str(g) for g in embedder_gpus()),
    }

    # **Nothing below is a reading of the candidate.** The command and every variable in it are
    # built here, out of the experiment and the machine, and a candidate contributes only the path
    # to its own file. So all four failures are ours, they raise `InfrastructureFailure`, and the
    # run halts rather than recording a candidate as rejected for a submission that never happened.
    missing = [name for name in ("PROJECT_ROOT", "CONDA_PROFILE", "CONDA_ENV", "EVO_OUT",
                                 "EVO_QUESTIONS", "EVO_QUESTION_TIMEOUT_S")
               if not environment.get(name)]
    if missing:
        raise InfrastructureFailure(
            f"cannot submit an evaluation without {', '.join(missing)} — the script exits on the "
            f"first line without them, on all {shards} workers")
    if not Path(environment["CONDA_PROFILE"]).is_file():
        raise InfrastructureFailure(
            f"no conda profile at {environment['CONDA_PROFILE']}, so every worker would fail to "
            f"activate its environment. Set CONDA_PROFILE.")

    done = subprocess.run(command, capture_output=True, text=True,
                          env={**os.environ, **environment})
    if done.returncode != 0:
        raise InfrastructureFailure(
            f"sbatch refused the evaluation array: {done.stderr.strip() or done.returncode}")
    job_id = done.stdout.strip().split(";")[0]
    if not job_id:
        raise InfrastructureFailure("sbatch returned no job id, so nothing can be waited for")
    return ArrayJob(job_id=job_id, shards=shards, out=out)


def wait_for(handle: Any, sleep: Callable[[float], None] = time.sleep) -> None:
    """Block until the array is gone from the queue.

    Anything without a `job_id` is treated as already finished, which is how a test's fake submitter
    works: it writes its shard files and returns.
    """
    job_id = getattr(handle, "job_id", None)
    if not job_id:
        return

    waited = 0.0
    while _still_queued(job_id):
        if waited > getattr(handle, "max_wait_s", MAX_WAIT_S):
            raise TimeoutError(f"array {job_id} has been in the queue for {waited / 3600:.1f} h")
        interval = getattr(handle, "poll_s", POLL_S)
        sleep(interval)
        waited += interval


def _still_queued(job_id: str) -> bool:
    done = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%i"],
                          capture_output=True, text=True)
    # squeue exits non-zero once a job is gone entirely, which is the ordinary way this ends.
    return done.returncode == 0 and bool(done.stdout.strip())
