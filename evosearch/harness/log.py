"""What the agent says about itself while it is running.

`ReactLoop` emits events through `on_event`, and this is what consumes them. Without a consumer the
only record of a question is the trajectory held in memory.

**The request in particular has to be written down or it cannot be known.** The tools reach the model
through the server's chat template, so the prompt it actually reads is assembled on the server and
exists nowhere in this repository. No amount of reading the code substitutes for the logged payload.

Five files, following `ingest/log.py`'s shape — a readable narrative plus machine-readable counts, in
a predictable place, so "did it work" is answered by looking:

    <run>/harness.log                    the readable account, every question
    <run>/summary.json                   counts, overwritten as it goes
    <run>/request.json                   the system prompt, the tool schemas and generation settings
    <run>/questions/<qid>/asked.json     the question, the model and the turn budget
    <run>/questions/<qid>/turns.jsonl    one line per turn

`request.json` is written once per run rather than per question or per turn — its contents are the
same for every request of a run, and repeating them would make the log mostly schema. Under a shard
array the three per-run files carry the shard in their name, as `harness.shard3.log` does.

Nothing here may raise into the loop. `predict()` promises never to fail a question, and a log that
cannot write must not be what breaks that promise, so every public method swallows its own errors and
counts them.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

__all__ = ["HarnessLog"]


def _slug(text: str) -> str:
    keep = [c if (c.isalnum() or c in "-_") else "-" for c in str(text)]
    return "".join(keep).strip("-")[:80] or "question"


class HarnessLog:
    """The running account of one run's questions.

    The directory is given rather than invented: the run layout belongs to the outer loop, and this
    should not be the thing that decides it.
    """

    def __init__(self, out: Path | str, shard: int | None = None, echo: bool = False) -> None:
        self.out = Path(out)
        self.shard = shard
        self.echo = echo
        self.started = time.time()
        self.counts: Counter = Counter()
        self.write_failures = 0
        self.question_id: str | None = None
        self._turns: TextIO | None = None
        self._handle: TextIO | None = None
        self._safe(lambda: self.out.mkdir(parents=True, exist_ok=True))

    def filename(self, stem: str, suffix: str) -> str:
        """`harness.log` alone, `harness.shard3.log` under an array.

        Eight workers answer one question set, and two of these files are per run rather than per
        question. Written to one name they would interleave and the last close would win, so a run's
        own record of itself would be one eighth of it. Per-question files need no suffix: a question
        id belongs to one shard.
        """
        return f"{stem}.{suffix}" if self.shard is None else f"{stem}.shard{self.shard}.{suffix}"

    # ── never break the run ───────────────────────────────────────────────────

    def _safe(self, action: Any) -> Any:
        """Run something, and count the failure rather than raising it into the loop."""
        try:
            return action()
        except Exception:                                      # noqa: BLE001
            self.write_failures += 1
            return None

    def _line(self, tag: str, message: str) -> None:
        def write():
            if self._handle is None or self._handle.closed:
                self._handle = (self.out / self.filename("harness", "log")).open("a", buffering=1)
            self._handle.write(f"{time.strftime('%H:%M:%S')}  {tag:<7} {message}\n")
            if self.echo:
                print(f"{tag:<7} {message}", flush=True)
        self._safe(write)

    # ── one question ──────────────────────────────────────────────────────────

    def question(self, question_id: str | None, question: str) -> None:
        self.question_id = _slug(question_id or f"q{self.counts['questions'] + 1}")
        self.counts["questions"] += 1
        self._safe(lambda: (self.out / "questions" / self.question_id).mkdir(
            parents=True, exist_ok=True))
        self._turns = self._safe(
            lambda: (self.out / "questions" / self.question_id / "turns.jsonl").open("w",
                                                                                     buffering=1))
        self._line("ASK", f"{self.question_id}  {question[:120]}")

    def request(self, system_prompt: Any, tools: list[dict] | None = None,
                generate: dict | None = None, **facts: Any) -> None:
        """What the model was shown, and what it was allowed to do. **The only place either is visible.**

        The prompt is assembled on the server from the schemas sent with the request, so what the
        model reads exists nowhere in this repository. Reading paths and code cannot substitute for
        the payload; this file is the payload.

        `generate` is here for the same reason. An experiment naming a setting that never reaches the
        request leaves a run that reads correctly in every file it has and measures something else.

        Written once per question, and the shared half once per run: the instructions and the schemas
        are identical across a run, so a copy per question would be megabytes of the same few KB. The
        first request of the run writes the shared file, and later requests leave it as it is.
        """
        shared = {"system_prompt": system_prompt, "tools": tools or [], "generate": generate or {}}
        path = self.out / self.filename("request", "json")
        if not path.exists():
            self._safe(lambda: path.write_text(json.dumps(shared, indent=1, default=str)))

        if self.question_id is None:
            return
        asked = self.out / "questions" / self.question_id / "asked.json"
        self._safe(lambda: asked.parent.mkdir(parents=True, exist_ok=True))
        self._safe(lambda: asked.write_text(json.dumps(facts, indent=1, default=str)))
        self._line("SENT", f"{self.question_id} "
                           f"{len(str(system_prompt or ''))} chars of instructions, "
                           f"{len(tools or [])} tools")

    def turn(self, record: dict) -> None:
        """One line per turn, and the counts that make a run's health answerable.

        Counted separately because they are different problems: a truncated reply is a budget
        problem, a reply with neither call nor answer is a format problem, and an unreachable server
        is neither and must not cost an iteration.
        """
        reason = record.get("finish_reason")
        calls = record.get("tool_calls") or []
        if record.get("role") == "assistant":
            self.counts["turns"] += 1
            self.counts[f"finish:{reason or 'unknown'}"] += 1
            self.counts["calls"] += len(calls)
            for call in calls:
                name = call.get("name") if isinstance(call, dict) else None
                self.counts[f"tool:{name or 'unknown'}"] += 1
            if reason == "length":
                self.counts["truncated"] += 1

        if self._turns is not None:
            self._safe(lambda: self._turns.write(json.dumps(record, default=str) + "\n"))

        if record.get("role") == "assistant":
            calls_text = ", ".join(str(c.get("name")) for c in calls if isinstance(c, dict))
            self._line("TURN", f"{self.question_id} t{record.get('turn')} "
                               f"finish={reason} calls=[{calls_text}]")
            # Flushed every turn, not every question. A full run takes hours, and for most of that
            # the only thing worth asking is how it is going — which a summary written at the end
            # cannot answer. It is a small dict; the writes are free.
            self.summary()

    def tool(self, record: dict) -> None:
        seconds = record.get("seconds")
        took = f"{seconds}s" if seconds is not None else "—"
        self._line("TOOL", f"{self.question_id} {record.get('tool')} "
                           f"{took}  {len(str(record.get('output', '')))} chars")

    def event(self, kind: str, record: dict) -> None:
        """The `on_event` sink. Kinds the loop emits: request, assistant, tool, reminder, api_error, …"""
        if kind == "request":
            self.request(record.get("system_prompt"), record.get("tools"),
                         record.get("generate"),
                         question=record.get("question"), model=record.get("model"),
                         max_turns=record.get("max_turns"))
        elif kind == "assistant":
            self.turn(record)
        elif kind == "tool":
            self.tool(record)
        elif kind == "api_error":
            self.counts["api_errors"] += 1
            self._line("RETRY", f"{self.question_id} attempt {record.get('attempt')}: "
                                f"{str(record.get('error'))[:160]}")
        elif kind == "infrastructure":
            self.counts["infrastructure"] += 1
            self._line("DOWN", f"{self.question_id} the model server could not be reached")
        elif kind == "reminder":
            self.counts["no_action"] += 1
            self._line("NUDGE", f"{self.question_id} neither a call nor an answer")
        else:
            self._line(kind.upper()[:7], f"{self.question_id} {str(record)[:160]}")

    def answered(self, answer: str, turns_used: int, exhausted: bool = False) -> None:
        if exhausted:
            self.counts["exhausted"] += 1
        self.counts["answered"] += 1
        self._line("DONE", f"{self.question_id} {turns_used} turns"
                           + (" BUDGET EXHAUSTED" if exhausted else "")
                           + f"  {answer[:80]!r}")
        self.summary()
        if self._turns is not None:
            self._safe(self._turns.close)
            self._turns = None

    # ── the run ───────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        """Overwritten as it goes, so a run in progress is as answerable as a finished one."""
        report = {
            "elapsed_s": round(time.time() - self.started, 1),
            "questions": self.counts["questions"],
            "answered": self.counts["answered"],
            "turns": self.counts["turns"],
            "tool_calls": self.counts["calls"],
            "finish_reasons": {k[len("finish:"):]: v for k, v in sorted(self.counts.items())
                               if k.startswith("finish:")},
            "tools": {k[len("tool:"):]: v for k, v in sorted(self.counts.items())
                      if k.startswith("tool:")},
            # the numbers this exists for
            "truncated": self.counts["truncated"],
            # Finished without a call and without an answer the loop recognised. If this is not
            # near zero, the answer format is being asked for in a shape the model does not produce.
            #
            # Counted from the `reminder` the loop emits, which fires on exactly that condition, and
            # not from the `final` flag on the assistant record — the loop sets that flag *after*
            # emitting the record, so a counter reading it sees every correct answer as a missing
            # one.
            "no_action": self.counts["no_action"],
            "exhausted": self.counts["exhausted"],
            "infrastructure": self.counts["infrastructure"],
            "api_errors": self.counts["api_errors"],
            "log_write_failures": self.write_failures,
        }
        self._safe(lambda: (self.out / self.filename("summary", "json")).write_text(
            json.dumps(report, indent=1) + "\n"))
        return report

    def close(self) -> None:
        self.summary()
        if self._turns is not None:
            self._safe(self._turns.close)
        if self._handle is not None:
            self._safe(self._handle.close)
