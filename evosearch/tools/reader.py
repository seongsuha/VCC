"""The model the reading tools read with.

`document_qa` and `video_qa` do not search — they hand a document or a clip's text to a model and
ask a question about it. This builds that model's caller and reads its reply. **The question itself
belongs to each tool**, in its own file, because reading a box score and reading a clip's text are
different enough to be worth saying differently.

**It lives in the tool layer, not the evaluator, for two reasons.** A candidate can see it here and
change how reading works, which is a legitimate part of the search space. And the alternative,
another argument on the agent's constructor, would break any candidate that wrote its own `__init__`
against the arguments that constructor takes.

The endpoint comes from the environment rather than from `evosearch.services`, which this file
cannot import: `tools/` is inside the proposer's read surface and `services.py` is not.
`services.export()` puts the values there, and every entry point calls it; it composes them from the
held node's allocation and the GPU configuration.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

__all__ = ["build_reader", "parse_answer", "READER_MAX_TOKENS", "READER_THINKING_TOKENS"]

#: Room for the reader to finish. It is a thinking model, and one that runs out mid-thought writes
#: no closing `</think>` and no `<answer>` block — so `parse_answer` falls through to its last
#: resort and the caller gets several thousand characters of unfinished reasoning where it wanted
#: one word. Lower this and that becomes common; it is not a knob for saving tokens.
READER_MAX_TOKENS = 4096

#: How much of that budget the reasoning may take, leaving the rest for the answer itself. Set well
#: above what a finished answer spends, so it interrupts only a reader that has stopped converging —
#: which is the one that would otherwise spend the whole budget thinking and return no answer at all.
READER_THINKING_TOKENS = 3000


def build_reader(api_base: str = "", model: str = "", temperature: float = 0.0,
                 tokens: dict[str, int] | None = None) -> Callable[..., dict[str, str]]:
    """A callable taking a finished prompt and returning `{"answer", "evidence"}`.

    A plain function rather than a client, so a representation can hand the tools anything of the
    same shape — a different model, a cache, a stub in a test.

    `tokens` is added to on every call, and it is what makes the reading tools' own model visible at
    all. Without it the only token figure a run reports is the agent's conversation, so a
    representation whose tools do the reading looks cheaper than one whose agent does — the reader's
    prompt is the documents themselves, and it is the larger half.
    """
    from openai import OpenAI

    api_base = api_base or os.environ.get("VCC_TOOL_API_BASE", "")
    model = model or os.environ.get("VCC_TOOL_MODEL", "")
    if not api_base or not model:
        raise RuntimeError(
            "no reader endpoint. The reading tools need one, and it comes from the environment: "
            "VCC_TOOL_API_BASE and VCC_TOOL_MODEL, put there by `evosearch.services.export()` "
            "while a node is held.")

    client = OpenAI(base_url=api_base, api_key="EMPTY")

    def read(prompt: str) -> dict[str, str]:
        # The reasoning cap goes through `extra_body`: it is a serving parameter, and the OpenAI
        # client rejects keywords it does not know.
        reply = client.chat.completions.create(
            model=model, temperature=temperature, max_tokens=READER_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
            extra_body={"thinking_token_budget": READER_THINKING_TOKENS})
        if tokens is not None:
            usage = getattr(reply, "usage", None)
            for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                count = getattr(usage, name, 0) or 0
                if isinstance(count, int):
                    tokens[name] = tokens.get(name, 0) + count
            tokens["calls"] = tokens.get("calls", 0) + 1
        return parse_answer(reply.choices[0].message.content or "")

    return read


def parse_answer(reply: str) -> dict[str, str]:
    """`{"answer", "evidence"}` out of the reply, dropping the model's thinking.

    **The tags are load-bearing.** The served reader is a thinking model, and asked plainly it
    returns its reasoning as the answer — *"Let me carefully read through the text to find how many
    points…"*, a thousand characters of deliberation where the caller wanted `23`. Every prompt asks
    for JSON inside `<answer>` tags so there is something to cut on.

    Three attempts, cheapest first: the tagged block, then any JSON object with an `answer` key,
    then whatever follows the last `</think>`. The third is a fallback rather than a failure — a
    reader that answered in an unexpected shape is better handed on than discarded.

    **That third attempt also catches the reader running out of room**, and it should. What comes
    back then is the reasoning it got through before it stopped, which reads nothing like an answer —
    but it names what the events say, and the caller can work from that. Replacing it with a sentence
    saying the reader did not finish is worse on every axis, because a caller handed a dead end simply
    asks again: fewer questions right, and more turns and tokens spent getting there.
    """
    block = re.search(r"<answer>(.*?)</answer>", reply, re.DOTALL)
    body = block.group(1) if block else reply

    try:
        parsed = json.loads(body.strip())
        if isinstance(parsed, dict) and "answer" in parsed:
            return {"answer": str(parsed["answer"]),
                    "evidence": str(parsed.get("evidence", ""))}
    except ValueError:
        pass

    found = {key: _field(body, key) for key in ("answer", "evidence")}
    if found["answer"]:
        return {"answer": found["answer"], "evidence": found["evidence"]}

    return {"answer": reply.rsplit("</think>", 1)[-1].strip() or reply, "evidence": ""}


def _field(body: str, key: str) -> str:
    found = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', body, re.DOTALL)
    return found.group(1).encode().decode("unicode_escape") if found else ""
