"""What a build spent, and where it went.

A build is `sources → derive → embed → index`, run as two passes. The deriving pass runs
`sources → derive` once over the whole corpus and writes each record to disk as it comes out. Each
indexing pass then reads its slice back from that file as its `sources` and runs `embed → index`.

The obvious way to time the phases is to clock around each one. That does not work, because within
a pass the phases are **fused**:

    stream = metrics.meter("sources", derived.read(out, slice_index))
    stream = metrics.meter("embed", self._embedding(stream))
    for record in stream:
        ...                                   # index

They are lazy and interleaved: one record is read, embedded and written before the second is read,
so there is never a moment when `sources` has finished and `embed` has not started. The deriving
pass is the same, with `derive` in place of `embed`. That is deliberate — a million records each
carrying a 1,024-number vector would cost tens of gigabytes to hold — so holding a phase's whole
output in memory to make it timeable is not available.

**So each phase is measured from the inside.** The time a generator spends in its own `next()` is
*inclusive*: its own work plus everything upstream. Each meter asks the meter above it how much of
that was not its own.

    self  =  my inclusive time  −  what the upstream meter recorded while I was waiting

Exact per record, and correct even when `derive` changes a record's type — which subtracting whole
phases at the end is not. A summary derived from 240 clips has all 240 upstream pulls inside one
`next()` call, and only this subtraction keeps that cost on `sources`.

`index` is not a generator — it is `sink.add(record)` in the loop body — so it is timed directly.

Per phase and per record type within it: `wall_s`, `cpu_s`, `records_out`, `text_chars`, and the
`llm_*` fields. Not measured, because nothing instruments them: bytes read from disk, embedding
tokens, GPU seconds.

**Absent rather than zero.** A field reading 0 because nothing counts it is indistinguishable from
one reading 0 because nothing was spent, and only the second is a measurement. A field joins
`FIELDS` when its source is instrumented.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

__all__ = ["Metrics", "PhaseMeter", "FIELDS", "COST_FIELDS", "PHASES", "METRICS_FILE",
           "STAGE_METRICS_PREFIX", "DERIVE_STAGE", "DERIVING_PHASES"]

#: The pipeline, in order. `sources`, `derive` and `embed` are the generator chain and are measured
#: by subtraction; `index` is the loop body and is timed directly.
PHASES = ("sources", "derive", "embed", "index")

#: What is measured. A representation reaches a model through `self.llm`, so a zero in the `llm_*`
#: fields is one that did not call a model rather than one that could not.
#:
#: Two readings of model time, because with calls in flight together there are two answers and they
#: differ by the concurrency:
#:
#:     llm_wall_s      model seconds bought — every call's own duration, added up
#:     llm_elapsed_s   seconds the phase stood waiting — a **subset** of `wall_s`
#:
#: Sequentially they are equal. With thirty-two calls at once `llm_wall_s` is roughly thirty-two
#: times `llm_elapsed_s`, and reporting only the first gives a phase that spent more time waiting on
#: a model than it existed for. `llm_elapsed_s` is what answers "of derive's four hours, how many
#: were spent waiting"; `llm_wall_s` is what answers "how much model time did that cost".
#:
#: `llm_truncated` is counted apart from `llm_failed` because the two ask for different fixes. A
#: failed call means the server or the network; a truncated one means the reply did not fit in the
#: budget it was given, and the budget is ours. Without it the two are one number and the answer to
#: "why did this build produce forty short summaries" is not in the file.
FIELDS = ("wall_s", "cpu_s", "records_out", "text_chars", "llm_wall_s", "llm_elapsed_s",
          "llm_calls", "llm_tokens_in", "llm_tokens_out", "llm_cost_usd", "llm_failed",
          "llm_truncated")

#: The fields that mean something added across phases. Time and processor time do: a build's cost is
#: the sum of what each phase spent, and so do calls, tokens and money. **Volumes do not** — the same
#: characters pass through sources, derive and embed, and adding them would report the corpus three
#: times over. So a build's totals carry cost only, and `records_indexed` says how much came out the
#: far end.
COST_FIELDS = ("wall_s", "cpu_s", "llm_wall_s", "llm_elapsed_s", "llm_calls", "llm_tokens_in",
               "llm_tokens_out", "llm_cost_usd", "llm_failed", "llm_truncated")

METRICS_FILE = "build_metrics.json"

#: A pass that is not a shard writes `metrics.<stage>.json`. Deliberately not `metrics.shard*`, which
#: the merge globs and parses as an integer.
STAGE_METRICS_PREFIX = "metrics."

#: The one stage there is: `sources → derive`, run once for the whole corpus before any shard starts.
DERIVE_STAGE = "derive"

#: The phases that stage does. A shard does the rest; its `sources` reads its slice back from disk.
DERIVING_PHASES = ("sources", "derive")

#: A row in the grid rather than a record type: the once-per-phase cost of getting started —
#: loading an embedding model, opening the corpus index. Charged separately because otherwise it
#: lands on whichever record type happened to arrive first and says something false about it.
START_UP = "start-up"

#: Everything the build does that is not inside a phase: collecting entity names as records pass,
#: writing the entity file, saving the samples. Under a second in practice, but measured, because a
#: number that is only nearly the whole build is a number that hides things.
FINISHING = "finishing"


def _empty() -> dict[str, float]:
    return {name: 0.0 for name in FIELDS}


class PhaseMeter:
    """One link in the chain, and the record of what passing through it cost.

    Wraps the generator a phase returns. Holds a reference to the meter upstream of it so it can
    subtract the time it spent waiting on that one — see the module docstring.
    """

    def __init__(self, phase: str, upstream: "PhaseMeter | None") -> None:
        self.phase = phase
        self.upstream = upstream
        self.inclusive_wall = 0.0
        self.inclusive_cpu = 0.0
        self.by_doc_type: dict[str, dict[str, float]] = {}

    def wrap(self, records: Iterable[Any]) -> Iterator[Any]:
        stream = iter(records)
        while True:
            before_wall = self.upstream.inclusive_wall if self.upstream else 0.0
            before_cpu = self.upstream.inclusive_cpu if self.upstream else 0.0
            t0, c0 = time.perf_counter(), time.process_time()
            try:
                record = next(stream)
            except StopIteration:
                # The final pull is real work too — a generator does its last flush on the way out.
                self._account(None, time.perf_counter() - t0, time.process_time() - c0,
                              before_wall, before_cpu)
                return
            self._account(record, time.perf_counter() - t0, time.process_time() - c0,
                          before_wall, before_cpu)
            yield record

    def _account(self, record: Any, wall: float, cpu: float,
                 before_wall: float, before_cpu: float) -> None:
        self.inclusive_wall += wall
        self.inclusive_cpu += cpu
        upstream_wall = (self.upstream.inclusive_wall - before_wall) if self.upstream else 0.0
        upstream_cpu = (self.upstream.inclusive_cpu - before_cpu) if self.upstream else 0.0

        # Clamped: the subtraction is exact in intent but two clocks read microseconds apart, and a
        # negative duration in a report is worse than a zero.
        own_wall = max(wall - upstream_wall, 0.0)
        own_cpu = max(cpu - upstream_cpu, 0.0)

        # The final pull yields nothing, so there is no type to charge. It is kept on the phase by
        # charging it to the type of whatever came last.
        doc_type = getattr(record, "doc_type", None) or self._last
        if doc_type is not None:
            self._last = doc_type

        # The first pull is not one record's cost. Everything a phase does once — loading a model,
        # opening the corpus index — happens inside it, and charging that to whichever record type
        # arrived first says something false about that type: minutes of model loading appear as the
        # cost of a press recap. So the first pull's *time* goes to `START_UP` and its *record* is
        # still counted under its own type. Two rows, both true.
        #
        # A phase that never yields a record has no type at all, and all of its work happens in that
        # one pull. `START_UP` is where it belongs and is why nothing here may return early: a stage
        # that writes files rather than producing them would otherwise report having cost nothing.
        timed_as = START_UP if self._first or doc_type is None else doc_type
        self._first = False

        bucket = self.by_doc_type.setdefault(timed_as, _empty())
        bucket["wall_s"] += own_wall
        bucket["cpu_s"] += own_cpu
        if record is not None:
            counted = self.by_doc_type.setdefault(doc_type, _empty())
            counted["records_out"] += 1
            counted["text_chars"] += len(getattr(record, "text", "") or "")

    _last: str | None = None
    _first: bool = True


class Metrics:
    """The grid for one build, or for one shard of one.

    Built by `meter()` in pipeline order — each call links the new meter to the one before it, which
    is what makes the subtraction possible.
    """

    def __init__(self) -> None:
        self.meters: dict[str, PhaseMeter] = {}
        self._order: list[str] = []
        self._direct: dict[str, dict[str, dict[str, float]]] = {}
        self.notes: dict[str, Any] = {}
        #: Where the call running on this thread writes what it cost, when a receipt was asked for.
        #: Per-thread because a batch has many calls in flight and each one's price is its own.
        self._receipts = threading.local()

    def meter(self, phase: str, records: Iterable[Any]) -> Iterator[Any]:
        """Wrap one phase of the generator chain. Call in pipeline order."""
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}. Known: {PHASES}")
        upstream = self.meters[self._order[-1]] if self._order else None
        meter = PhaseMeter(phase, upstream)
        self.meters[phase] = meter
        self._order.append(phase)
        return meter.wrap(records)

    @contextmanager
    def charging(self, phase: str, doc_type: str, records: int = 1):
        """Time a block that is not part of the generator chain — `index`, and `close()`.

        `records=0` for work that is real but is not a record: the final flush is the largest single
        write of a build and belongs on the `index` phase, but counting it as a document would make
        every build report one more record than it produced.
        """
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            bucket = self._direct.setdefault(phase, {}).setdefault(doc_type, _empty())
            bucket["wall_s"] += time.perf_counter() - t0
            bucket["cpu_s"] += time.process_time() - c0
            bucket["records_out"] += records

    def charge_llm(self, phase: str, label: str, wall_s: float, calls: int = 1,
                   tokens_in: int = 0, tokens_out: int = 0, cost_usd: float = 0.0,
                   failed: bool = False, elapsed_s: float | None = None,
                   truncated: bool = False) -> None:
        """One model call, from `MeteredClient`. Lands in the same grid as everything else.

        The `label` is the row it appears under, beside the record types. `MeteredClient` uses `qwen`
        when the caller gives none, so a representation that says nothing still gets its model calls
        broken out — and one that labels its calls gets them grouped its own way. **The label is a
        hint and the totals are not**: a mislabelled call is still counted.
        """
        # **Not `wall_s`.** The call happens inside `derive`'s generator, so the phase meter has
        # already counted that time; adding it again would double it. `llm_wall_s` is a separate
        # field precisely so "of derive's wall time, how much was spent waiting on a model" is
        # answerable without the two numbers overlapping.
        bucket = self._direct.setdefault(phase, {}).setdefault(label, _empty())
        bucket["llm_wall_s"] += wall_s
        # A call made on its own occupied the phase for exactly as long as it took. One made
        # alongside thirty-one others did not, and only the code that ran the batch knows how long
        # the batch actually stood still — so it says, and a lone call falls back to its own time.
        bucket["llm_elapsed_s"] += wall_s if elapsed_s is None else elapsed_s
        bucket["llm_calls"] += calls
        bucket["llm_tokens_in"] += tokens_in
        bucket["llm_tokens_out"] += tokens_out
        bucket["llm_cost_usd"] += cost_usd
        bucket["llm_failed"] += 1 if failed else 0
        bucket["llm_truncated"] += 1 if truncated else 0
        receipt = getattr(self._receipts, "into", None)
        if receipt is not None:
            receipt.update(wall_s=wall_s, tokens_in=tokens_in, tokens_out=tokens_out,
                           cost_usd=cost_usd)

    @contextmanager
    def receipt(self) -> Iterator[dict]:
        """What the call made inside this cost, filled in as it is charged.

        So that whatever stores an answer can store its price beside it, and a later run reusing the
        answer can pay the meter what the call actually cost instead of nothing.
        """
        found: dict = {}
        self._receipts.into = found
        try:
            yield found
        finally:
            self._receipts.into = None

    def recharge(self, phase: str, label: str, cost: dict) -> None:
        """Charge for a call a build did not have to make, because it had the answer already.

        The tokens were spent and the model seconds were bought; a resumed build reporting them as
        zero would price the representation at less than it costs. No elapsed time, because none
        passed — reading a line from a file is not waiting for a model.
        """
        self.charge_llm(phase, label, wall_s=cost.get("wall_s", 0.0), elapsed_s=0.0,
                        tokens_in=cost.get("tokens_in", 0),
                        tokens_out=cost.get("tokens_out", 0),
                        cost_usd=cost.get("cost_usd", 0.0))

    def note(self, **facts: Any) -> None:
        """Anything measured outside a phase — bytes stored, the shard, the corpus size."""
        self.notes.update(facts)

    def resolve(self) -> dict[str, Any]:
        """The grid, plus per-phase and whole-build totals.

        Every phase in `PHASES` appears even when it did nothing, because a representation that
        skips one — `raw_files` embeds nothing and indexes nothing — has to be comparable with one
        that does not. **Those zeros are measurements.**
        """
        phases: dict[str, Any] = {}
        previous_out = 0.0
        for phase in PHASES:
            meter = self.meters.get(phase)
            # **A copy of each row, not a copy of the mapping.** The direct charges are added into
            # these below, and `dict(...)` alone shares the inner dictionaries with the meter — so
            # the addition would land in the meter's own state and the next `resolve()` would add it
            # again. Reading the grid twice is ordinary: `build()` reads it to work out
            # `unaccounted_s` and then writes it.
            #
            # It only shows when a direct charge shares a name with a record type flowing through the
            # same phase, which is what a representation labelling its model calls after the records
            # they produce does — and then the doubling is in the model's cost, on the axis a search
            # optimises.
            by_type = {name: dict(row) for name, row in meter.by_doc_type.items()} if meter else {}
            for doc_type, bucket in (self._direct.get(phase) or {}).items():
                target = by_type.setdefault(doc_type, _empty())
                for name in FIELDS:
                    target[name] += bucket[name]

            totals = _empty()
            for bucket in by_type.values():
                for name in FIELDS:
                    totals[name] += bucket[name]

            # What entered this phase is what left the one before it. Counted here rather than in
            # the meter, which only ever sees what it yields — and cannot attribute an input to a
            # record type anyway, since a summary made from 240 clips has 240 inputs and one output.
            #
            # A phase that this pass never ran is not a link in its chain, so it passes the count
            # along rather than breaking it. The indexing pass is `sources → embed → index` with no
            # `derive` between them, and without this `embed` would report nothing entering it while
            # it emitted a full slice. A phase that ran and emitted nothing is a different thing and
            # still reports zero.
            ran = phase in self.meters or phase in self._direct
            totals["records_in"] = previous_out
            previous_out = totals["records_out"] if ran else previous_out

            phases[phase] = {**{k: round(v, 4) if isinstance(v, float) else v
                                for k, v in totals.items()},
                             "by_doc_type": {t: {k: round(v, 4) for k, v in b.items()}
                                             for t, b in sorted(by_type.items())}}

        build = {name: sum(phases[p][name] for p in PHASES) for name in COST_FIELDS}
        build["records_indexed"] = phases["index"]["records_out"]

        return {"fields": list(FIELDS), "phases": phases,
                "totals": {k: round(v, 4) for k, v in build.items()},
                "notes": dict(self.notes)}

    def write(self, out: Path, shard: str | None = None, stage: str | None = None) -> Path:
        """One file per shard, beside the build's logs. The merge adds them up.

        `stage` names a pass that is not a shard — the deriving pass, which runs once and produces
        no slice. It gets its own filename rather than a shard index because `metrics_paths()`
        matches `metrics.shard*.json` and reads the digits after `shard` as a number.
        """
        index = (shard or "").partition("/")[0]
        if stage:
            path = Path(out) / f"{STAGE_METRICS_PREFIX}{stage}.json"
        else:
            path = Path(out) / (f"metrics.shard{index}.json" if shard else METRICS_FILE)
        payload = self.resolve()
        payload["shard"] = shard or ""
        payload["stage"] = stage or ""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1) + "\n")
        return path
