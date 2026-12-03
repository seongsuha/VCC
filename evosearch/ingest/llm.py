"""The model a build is allowed to call, and the meter around it.

A representation that wants a model at build time gets one here rather than constructing its own,
because a client it builds itself spends tokens nothing counts.

`build()` puts one of these on `self.llm` before the pipeline starts, for a representation that
declares `build_calls_model`; any other representation gets a client that refuses every call.

    def derive(self, records):
        for record in records:
            yield record
        yield Record(doc_id="…", doc_type="period_summary",
                     text=self.llm.qwen("Summarise these possessions: …"))

`api_base` is passed in, because nothing here may import `evosearch.services`: the build command
resolves the build-model servers of the held node and `build()` hands them down, as it does the
Elasticsearch writer.

**The counting is not the representation's business.** Every call goes through `_charge` into the
same `Metrics` grid the phases use. A cost a candidate reports about itself, on an axis a search
optimises, is a score a candidate reports about itself.
"""

from __future__ import annotations

import itertools
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

__all__ = ["MeteredClient", "LLMUnavailable", "LLMTruncated", "DEFAULT_MAX_TOKENS",
           "DEFAULT_REASONING_TOKENS"]

#: The budget one reply may spend, reasoning included. Generous on purpose: it costs nothing unless
#: it is used, and the failure it prevents is expensive and quiet. A reasoning model can spend far
#: more thinking than its input is long, so a cap set from the size of the input is set from the
#: wrong number.
DEFAULT_MAX_TOKENS = 32768

#: How much of that budget the reasoning may take, so a reply always has room left to write its
#: answer. Set well above what a complete reply spends, so it interrupts only a model that has
#: stopped converging — one which would otherwise spend the whole budget thinking and return nothing,
#: and downstream that reads as a source with nothing in it rather than as a call that failed.
DEFAULT_REASONING_TOKENS = 24000


class LLMUnavailable(RuntimeError):
    """Raised when a build asks for a model that this build was not given."""


class LLMTruncated(RuntimeError):
    """Raised when a reply ran out of token budget before it finished.

    Its own type rather than a return value, because the alternative is a caller that has to
    remember to check. A truncated summary reads as a short one, and short is what a summary is
    supposed to be.

    Carries whatever text did arrive. Often that is nothing — a model that reasons before answering
    spends the budget there and emits no answer at all — but when there is something, where it stops
    is the only clue to what the model was doing with its whole budget.
    """

    def __init__(self, message: str, partial: str = "") -> None:
        super().__init__(message)
        self.partial = partial


class MeteredClient:
    """The model on `self.llm`, and the record of what it cost.

    Constructed by `Representation.build()`. A representation never makes one.
    """

    def __init__(self, metrics: Any = None, phase: str = "derive",
                 api_base: str | None = None, model: str | None = None,
                 rejected_dir: Path | str | None = None, answers: Any = None) -> None:
        self.metrics = metrics
        self.phase = phase
        #: One endpoint or several, comma-separated. Several because a summarising pass saturates a
        #: server long before it saturates a node, and two of them halve a build that runs for a day.
        #: Calls go round the list, so nothing has to decide which games belong to which server —
        #: which matters, since a summary over many games needs every one of them and splitting the
        #: corpus between servers would break it.
        self.api_bases = [part.strip() for part in (api_base or "").split(",") if part.strip()]
        self.model = model
        self.rejected_dir = Path(rejected_dir) if rejected_dir else None
        #: What this build already paid for, so a restart does not pay twice. `None` means every
        #: call is made — which is what a first run does anyway.
        self.answers = answers
        self._turn = itertools.count()
        self._clients: dict[str, Any] = {}

    @property
    def api_base(self) -> str | None:
        """The first endpoint."""
        return self.api_bases[0] if self.api_bases else None

    def _next_client(self) -> tuple[Any, str]:
        """The next endpoint's client, made once and kept.

        `itertools.count()` rather than a lock: its increment is atomic, and the only thing at stake
        is which of two equivalent servers a call lands on.
        """
        base = self.api_bases[next(self._turn) % len(self.api_bases)]
        if base not in self._clients:
            from openai import OpenAI

            self._clients[base] = OpenAI(base_url=base, api_key="EMPTY")
        return self._clients[base], base

    def reject(self, label: str, key: str, text: str) -> None:
        """Keep a reply that could not be used, so it can be read rather than inferred.

        A reply that parses to nothing leaves no trace otherwise: the record it would have produced
        is simply absent, and a shortfall in the manifest is the only sign.

        Not counted here — the manifest already answers *how many*, by comparing what was produced
        against what was in scope. This answers *what did it say*.
        """
        if not self.rejected_dir:
            return
        self.rejected_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{label}.{key}")
        (self.rejected_dir / f"{safe}.txt").write_text(text or "")

    # ── the model ─────────────────────────────────────────────────────────────

    def qwen(self, prompt: str, *, system: str | None = None, label: str = "",
             temperature: float = 0.0, max_tokens: int = DEFAULT_MAX_TOKENS,
             reasoning_tokens: int = DEFAULT_REASONING_TOKENS,
             response_format: dict[str, Any] | None = None) -> str:
        """Our own served model. Bulk work belongs here.

        **A reply that ran out of budget raises rather than returning what it managed.** The server
        reports that as `finish_reason: length`, and the text that comes back is a sentence cut in
        half — or, when the model reasons before answering, nothing at all. Returned quietly it is a
        summary that is simply short, which is indistinguishable from a game with little in it.

        `reasoning_tokens` is the share of `max_tokens` the reasoning may take. It travels in
        `extra_body` because the client passes on only the parameters it defines itself, and rejects
        anything else before the request is sent.
        """
        if not self.api_bases:
            raise LLMUnavailable(
                "this client was given no model endpoint, so `self.llm.qwen` cannot be used.")
        client, _ = self._next_client()

        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        started = time.perf_counter()
        format_options = {"response_format": response_format} if response_format is not None else {}
        response = client.chat.completions.create(
            model=self.model or "", messages=messages,
            temperature=temperature, max_tokens=max_tokens,
            extra_body={"thinking_token_budget": reasoning_tokens}, **format_options)
        usage = getattr(response, "usage", None)
        choice = response.choices[0]
        truncated = getattr(choice, "finish_reason", None) == "length"

        self._charge(label or "qwen", wall=time.perf_counter() - started,
                     tokens_in=getattr(usage, "prompt_tokens", 0) or 0,
                     tokens_out=getattr(usage, "completion_tokens", 0) or 0,
                     cost_usd=0.0, truncated=truncated)
        if truncated:
            content = choice.message.content or ""
            raise LLMTruncated(
                f"the reply ran out of budget at max_tokens={max_tokens:,} and is unusable"
                f"{' — it returned no answer at all' if not content else ''}. Raise max_tokens for "
                f"this call: the reasoning is capped below this budget, so what ran out is the room "
                f"to write the answer rather than the room to think.",
                partial=content)
        return choice.message.content or ""

    # ── the meter ─────────────────────────────────────────────────────────────

    def _charge(self, label: str, wall: float, tokens_in: int, tokens_out: int,
                cost_usd: float, failed: bool = False, elapsed: float | None = None,
                truncated: bool = False) -> None:
        """Into the same grid the phases write to, so one file holds the whole cost of a build.

        A failed call still costs time and may still have spent tokens, so it is charged. Silence
        about a failure is how a retry storm becomes invisible.

        `elapsed` is how long the phase actually stood still for this call, which is not its own
        duration when it ran alongside others. Only whatever ran the batch knows it, so it says.
        """
        if self.metrics is None:
            return
        if elapsed is None and self._concurrent:
            elapsed = 0.0
        self.metrics.charge_llm(self.phase, label, wall_s=wall, calls=1,
                                tokens_in=tokens_in, tokens_out=tokens_out,
                                cost_usd=cost_usd, failed=failed, elapsed_s=elapsed,
                                truncated=truncated)

    #: True while a batch of calls is in flight together. Their own durations then say nothing about
    #: how long the phase stood still, so they charge no elapsed time and the batch charges it once.
    _concurrent: bool = False

    @contextmanager
    def concurrently(self) -> Iterator[None]:
        """Calls made inside this ran alongside each other, so none of them owns the elapsed time."""
        was, self._concurrent = self._concurrent, True
        try:
            yield
        finally:
            self._concurrent = was

    def charge_elapsed(self, seconds: float, label: str = "") -> None:
        """How long a batch actually took, charged once, after the fact.

        Separate from the calls because it is the one number none of them can know: thirty-two calls
        of seventy seconds each, run together, occupy the phase for seventy seconds and not for
        thirty-seven minutes.
        """
        if self.metrics is None:
            return
        self.metrics.charge_llm(self.phase, label or "batch", wall_s=0.0, calls=0,
                                elapsed_s=seconds)
