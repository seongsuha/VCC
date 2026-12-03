"""Many prompts through one model, at a concurrency, without losing the accounting.

A representation whose `derive()` calls a model once per game and waits is not slow by a little. One
call at a time is several times slower than many in flight, which can be the difference between a
build that runs overnight and one that does not finish in a working day. So `derive()` needs a way
to ask for many summaries at once, and it needs to be a shared one: a representation that rolls its
own thread pool around `self.llm` is a representation whose costs land somewhere nothing adds up.

Three things this is careful about.

**Order is preserved.** Results come back in the order the prompts went in, whatever order they
finished in, because a caller pairing summaries back to games by position is the obvious thing to
write and would otherwise be silently wrong.

**Failures do not lose the batch.** One prompt that raises comes back as `None` in its place and
counts as failed in the meter. Thousands of calls will contain some failures, and discarding the
other thirty-one results of a batch because of one of them turns a bad minute into a bad hour.

**And a failure can be asked once more with more room.** A reply that runs out of token budget before
it starts writing returns nothing at all. These calls are made at temperature 0, so asking again
unchanged produces the identical stream and fails in the identical place — the larger budget *is* the
retry, and one is enough, because it lets the same reasoning finish rather than giving it another go.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Sequence

__all__ = ["map_prompts", "in_batches", "concurrency_for", "DEFAULT_CONCURRENCY"]

#: **Per server.** Past this point throughput stops rising while each call's latency keeps growing,
#: so this is where the gain stops being worth the latency.
DEFAULT_CONCURRENCY = 32


def concurrency_for(client: Any) -> int:
    """How many calls to have in flight against this client's whole fleet.

    `DEFAULT_CONCURRENCY` is per server, and calls go round the endpoints — so asking for 32 against
    two servers runs sixteen on each, which is a measurably worse place on the curve. The number a
    caller wants is per server times however many there are.
    """
    return DEFAULT_CONCURRENCY * max(1, len(getattr(client, "api_bases", []) or [1]))


def map_prompts(client: Any, prompts: Sequence[str], *, label: str = "",
                concurrency: int = DEFAULT_CONCURRENCY,
                call: Callable[[Any, str, str], str] | None = None,
                retry_max_tokens: int | None = None,
                **options: Any) -> list[str | None]:
    """Run every prompt, return the answers in order, and charge the batch honestly.

    `call` is how one prompt is asked, and defaults to `client.qwen`. It is a parameter so a
    representation can ask its own way, and so a test can pass something that does not need a
    server.

    `retry_max_tokens` asks once more, with that much room, for whatever came back with nothing. It
    reaches the default way of asking; a caller that supplied its own `call` gets a second attempt
    through that instead, since only the caller knows what its own budget is.
    """
    prompts = list(prompts)
    if not prompts:
        return []
    tag = label or "summarise"

    # Anything this build already paid for. A resumed build asks only for what it never got, and a
    # first run finds nothing here and asks for everything.
    known = getattr(client, "answers", None)
    meter = getattr(client, "metrics", None)
    requests = [_request(client, tag, prompt, options) for prompt in prompts]
    results: list[str | None] = [None] * len(prompts)
    for index, request in enumerate(requests):
        paid = known.get(request) if known else None
        if paid is None:
            continue
        results[index] = paid.answer
        # The call was made and paid for once. Charging the meter what it cost is what keeps a
        # resumed build's total the price of the representation rather than the price of this run.
        if paid.cost and meter is not None:
            meter.recharge(getattr(client, "phase", "derive"), tag, paid.cost)

    todo = [index for index, answer in enumerate(results) if answer is None]
    if not todo:
        return results

    _ask(client, prompts, requests, results, todo, tag, concurrency, known, call or _qwen(options))

    if retry_max_tokens:
        failed = [index for index in todo if results[index] is None]
        if failed:
            retry = {**options, "max_tokens": retry_max_tokens}
            _ask(client, prompts, [_request(client, tag, prompt, retry) for prompt in prompts],
                 results, failed, tag, concurrency, known, call or _qwen(retry))
    return results


def _request(client: Any, tag: str, prompt: str, options: dict) -> dict:
    """Everything a stored answer is the answer to: the model, the kind of prompt, the prompt and
    every option it was asked with, the system prompt among them."""
    return {"model": getattr(client, "model", None), "label": tag, "prompt": prompt, **options}


def _ask(client: Any, prompts: Sequence[str], requests: Sequence[dict], results: list,
         indices: list[int], tag: str, concurrency: int, known: Any,
         call: Callable[[Any, str, str], str]) -> None:
    """Ask for these prompts together, writing the answers into `results` where they belong.

    The batch's elapsed time is measured here and charged once, because this is the only place that
    knows it. Without that, thirty-two calls each reporting their own duration add up to thirty-two
    times the wall clock, and the phase reports having spent longer waiting on a model than it
    existed for.
    """
    def one(index: int):
        try:
            with _receipt(client) as cost:
                answer = call(client, prompts[index], tag)
            return index, answer, cost or None
        except Exception as failure:                                 # noqa: BLE001
            # A truncated reply carries whatever arrived before the budget ran out, and it comes
            # back in place of the answer. That is safe because the caller parses before using
            # anything, and text cut off mid-object does not parse — so nothing half-written reaches
            # the index, and whatever records rejected replies has something to write down instead
            # of an empty file.
            return index, getattr(failure, "partial", None) or None, None

    started = time.perf_counter()
    # Inside this the calls charge their own tokens, cost and model seconds as usual, and charge no
    # elapsed time — the batch charges that once, below, because it is the only thing that knows it.
    with _concurrently(client):
        with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(indices)))) as pool:
            for index, answer, cost in pool.map(one, indices):
                results[index] = answer
                if answer is not None and known is not None:
                    known.put(requests[index], answer, cost)

    if hasattr(client, "charge_elapsed"):
        client.charge_elapsed(time.perf_counter() - started, label=tag)


def _qwen(options: dict) -> Callable[[Any, str, str], str]:
    """The default way to ask: the client's own served model, with whatever options were given."""
    return lambda client, prompt, tag: client.qwen(prompt, label=tag, **options)


@contextmanager
def _receipt(client: Any):
    """What this one call cost, when there is a meter to say so, and nothing when there is not."""
    meter = getattr(client, "metrics", None)
    if meter is None:
        yield None
    else:
        with meter.receipt() as cost:
            yield cost


@contextmanager
def _concurrently(client: Any):
    """`client.concurrently()` when the client keeps a meter, and nothing when it does not.

    A representation is exercised in tests against a client that is a stand-in with no grid behind
    it, and a helper that required one would make the shared path untestable.
    """
    if hasattr(client, "concurrently"):
        with client.concurrently():
            yield
    else:
        yield


def in_batches(items: Iterable[Any], size: int) -> Iterable[list]:
    """Split a stream into batches, for a caller that wants to summarise as it reads.

    A representation that holds every game in memory before its first model call waits the whole
    corpus read before anything starts, and reports nothing until it does.
    """
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch
