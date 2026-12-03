"""Keeping a conversation inside the model's context window.

An agent that searches a corpus accumulates tool results fast — a single `search_documents` reply
can be thousands of tokens — so a long investigation will overrun the window well before it runs
out of turns. Two limits, in order:

    soft limit    drop whole turns from the oldest end, keeping the question and the instructions
    hard limit    if it still does not fit, cut the last message and say so

Dropping *whole turns* rather than individual messages matters: an assistant's tool call and the
result it produced are one thought, and keeping half of it leaves the model reading an answer to a
question it can no longer see.

Two things are never dropped: the system prompt and the original question. An agent that forgets
what it was asked will confidently answer something else.

No agent framework is imported here, and both `transformers` and `tiktoken` are optional — token
counting degrades to characters-over-four rather than failing. So this is importable and testable
anywhere.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

__all__ = ["ContextManager", "count_tokens", "PER_MESSAGE_OVERHEAD_TOKENS", "billable_text"]

PER_MESSAGE_OVERHEAD_TOKENS = 4
PRESERVED_PREFIX = 2          # the system prompt and the first user message

TRUNCATED_NOTICE = "--- Maximum Length Limit Reached ---\nThe response is truncated."
FINAL_NOTICE = "--- Final Step Reached ---\nYou must offer your final answer now."

_TOKENIZERS: dict[str, Any] = {}


def _tokenizer(name: str):
    """A HuggingFace tokenizer, or None. Cached, because loading one is not free."""
    if name not in _TOKENIZERS:
        try:
            from transformers import AutoTokenizer
            _TOKENIZERS[name] = AutoTokenizer.from_pretrained(name)
        except Exception:
            _TOKENIZERS[name] = None
    return _TOKENIZERS[name]


def count_text_tokens(text: str, model: str = "gpt-4o", tokenizer_path: str | None = None) -> int:
    """Best available count. Falls back to characters over four, which is close enough to budget."""
    for candidate in (tokenizer_path, model if "/" in (model or "") else None):
        if candidate:
            tokenizer = _tokenizer(candidate)
            if tokenizer is not None:
                return len(tokenizer.encode(text))
    try:
        import tiktoken
        try:
            encoding = tiktoken.encoding_for_model(model)
        except Exception:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        return len(text) // 4


def role_of(message: Any) -> str:
    return message.get("role", "") if isinstance(message, dict) else getattr(message, "role", "")


def content_of(message: Any) -> str:
    value = (message.get("content", "") if isinstance(message, dict)
             else getattr(message, "content", ""))
    return value if isinstance(value, str) else str(value or "")


def calls_of(message: Any) -> list[Any]:
    """The tool calls on an assistant message, if it made any."""
    value = (message.get("tool_calls") if isinstance(message, dict)
             else getattr(message, "tool_calls", None))
    return list(value) if value else []


def reasoning_of(message: Any) -> str:
    """The thinking carried on an assistant message, which the template renders back to the model."""
    value = (message.get("reasoning_content", "") if isinstance(message, dict)
             else getattr(message, "reasoning_content", ""))
    return value if isinstance(value, str) else str(value or "")


def billable_text(message: Any) -> str:
    """Everything in a message the model is charged for.

    A message's cost is not just its `content`. When tool calls arrive through the server's own
    protocol rather than as text, an assistant reply that only calls a tool has **empty content and
    a populated `tool_calls`** — so counting content alone makes the whole message free, and thirty
    turns of that drifts the budget in the direction that believes there is room when there is not.

    `reasoning_content` counts for the same reason and weighs the most: a reply may be almost
    entirely reasoning, and the template puts all of it back in the prompt.
    """
    parts = [content_of(message), reasoning_of(message)]
    for call in calls_of(message):
        function = (call.get("function") if isinstance(call, dict) else getattr(call, "function", None))
        source = function if function is not None else call
        name = (source.get("name") if isinstance(source, dict) else getattr(source, "name", "")) or ""
        arguments = (source.get("arguments") if isinstance(source, dict)
                     else getattr(source, "arguments", "")) or ""
        parts.append(f"{name}{arguments if isinstance(arguments, str) else json.dumps(arguments)}")
    return "".join(str(p) for p in parts if p)


def _set_content(message: Any, text: str) -> None:
    if isinstance(message, dict):
        message["content"] = text
    else:
        message.content = text


def _turn_of(message: Any) -> int | None:
    value = (message.get("turn") if isinstance(message, dict) else getattr(message, "turn", None))
    return value if isinstance(value, int) else None


def count_tokens(messages: list[Any], model: str = "gpt-4o",
                 tokenizer_path: str | None = None) -> int:
    """Tokens for a whole conversation, including per-message overhead.

    Counts `tool_calls` as well as `content`, because a message can consist entirely of the former.
    """
    text = "".join(f"{role_of(m)}: {billable_text(m)}\n" for m in messages if billable_text(m))
    return count_text_tokens(text, model, tokenizer_path) + len(messages) * PER_MESSAGE_OVERHEAD_TOKENS


class ContextManager:
    """Holds the conversation and hands back a version that fits.

    `add` appends; `fit()` returns `(status, messages, meta)` where status is one of
    `OK`, `PRUNED` or `HARD_LIMIT_EXCEEDED`. The stored history is never modified — pruning
    produces a view, so the trajectory written at the end is the whole conversation, including the
    parts the model stopped seeing.

    `max_context_tokens` left as None is set by the loop it is handed to, from its model's window.
    """

    def __init__(self, *, max_context_tokens: int | None = None, token_limit: int = 240_000,
                 model: str = "gpt-4o", tokenizer_path: str | None = None,
                 function_tokens: int = 0, prompts_dir: Path | None = None) -> None:
        self.token_limit = token_limit
        self.max_context_tokens = max_context_tokens
        self.model = model
        self.tokenizer_path = tokenizer_path
        self.function_tokens = function_tokens
        self.truncated_notice, self.final_notice = _load_notices(prompts_dir)
        self.messages: list[Any] = []

    # ── the conversation ──────────────────────────────────────────────────────

    def reset(self, messages: list[Any]) -> None:
        self.messages = list(messages)

    def add(self, message: Any) -> None:
        """Append. The loop owns the turn number and stamps it on each message it adds."""
        self.messages.append(message)

    def extend_system(self, text: str) -> bool:
        """Append to the system message, which pruning never drops. True if it went in.

        Used for an activated research skill's procedure. It cannot come back as the tool's own
        output: a tool message sits in an assistant-to-assistant block, `_prune` drops those from
        `PRESERVED_PREFIX` onward when the window fills, and the agent would then activate a skill,
        work with it, and silently lose it — with the trajectory still showing the activation. The
        system message is index 0, inside the preserved prefix, so what is put here survives the
        episode.

        The cost is the other side of the same fact: this is the one thing in the context that
        cannot be evicted, so every token added here is a token pruning can never reclaim for
        evidence. That is why what a candidate may put in a skill body is capped by a gate rather
        than left open.

        Returns False rather than raising if there is no system message to extend — a loop that
        somehow has none is not a reason to lose the question.
        """
        if not self.messages or role_of(self.messages[0]) != "system":
            return False
        first = self.messages[0]
        if isinstance(first, dict):
            first["content"] = f"{content_of(first)}\n\n{text.strip()}"
        else:
            setattr(first, "content", f"{content_of(first)}\n\n{text.strip()}")
        return True

    def history(self) -> list[Any]:
        """Everything, including what pruning hid. This is what gets written as the trajectory."""
        return self.messages

    def tokens(self, messages: list[Any] | None = None) -> int:
        subject = self.messages if messages is None else messages
        return count_tokens(subject, self.model, self.tokenizer_path) + self.function_tokens

    # ── making it fit ─────────────────────────────────────────────────────────

    def fit(self) -> tuple[str, list[Any], dict]:
        before = self.tokens()
        messages, dropped_turns = self.messages, []

        if self.token_limit != -1 and before > self.token_limit:
            messages, dropped_turns = self._prune()

        after = self.tokens(messages)
        if self.max_context_tokens != -1 and after > self.max_context_tokens:
            messages = self._truncate_last(messages)
            return "HARD_LIMIT_EXCEEDED", messages, {
                "tokens": self.tokens(messages), "tokens_before": before,
                "dropped_turns": dropped_turns}

        status = "PRUNED" if dropped_turns else "OK"
        return status, messages, {"tokens": after, "tokens_before": before,
                                  "dropped_turns": dropped_turns}

    def _prune(self) -> tuple[list[Any], list[int]]:
        """Drop whole turns from the oldest end until it fits, keeping the question.

        **Why it cuts where it cuts.** It looks for the oldest assistant message it is allowed to
        drop, then for the next assistant message, and removes everything between. That is not an
        arbitrary choice of boundary — it is what keeps a tool result with the call it answers. A
        `tool` message always sits between two assistants, so it can never be left behind on its own,
        and a result whose call has gone is a request the server refuses outright.

        Anything that changes this — dropping the largest message first, say, to free more tokens per
        cut — has to preserve that pairing by some other means.
        """
        kept = list(range(len(self.messages)))
        dropped: list[int] = []

        while self.tokens([self.messages[i] for i in kept]) > self.token_limit:
            start = next((position for position, index in enumerate(kept)
                          if index >= PRESERVED_PREFIX
                          and role_of(self.messages[index]) == "assistant"), None)
            if start is None:
                break                      # nothing left that may be dropped
            end = next((position for position in range(start + 1, len(kept))
                        if role_of(self.messages[kept[position]]) == "assistant"), len(kept))

            turn = _turn_of(self.messages[kept[start]])
            if turn is not None:
                dropped.append(turn)
            kept = kept[:start] + kept[end:]

        return [self.messages[i] for i in kept], dropped

    def _truncate_last(self, messages: list[Any]) -> list[Any]:
        """Cut the final message down and append a notice saying it was cut."""
        if not messages:
            return messages
        out = list(messages)
        notice = f"\n\n{self.truncated_notice}\n\n{self.final_notice}"

        history_tokens = self.tokens(out[:-1])
        notice_tokens = count_tokens([{"role": "user", "content": notice}],
                                     self.model, self.tokenizer_path)
        budget = self.max_context_tokens - history_tokens - notice_tokens - 50

        last = copy.deepcopy(out[-1])
        text = content_of(last)
        if budget <= 0:
            text = notice.strip()
        elif history_tokens + self.tokens([last]) + notice_tokens <= self.max_context_tokens:
            text = text + notice
        else:
            text = text[:int(budget * 3.5)] + notice
        _set_content(last, text)
        out[-1] = last
        return out

    @staticmethod
    def function_token_cost(schemas: list[dict], model: str = "gpt-4o") -> int:
        """What the tool definitions themselves cost, which is charged on every single turn."""
        import json
        return count_text_tokens(json.dumps(schemas), model)


def _load_notices(prompts_dir: Path | None) -> tuple[str, str]:
    """Read the two notices from a prompts file if there is one, else use the defaults."""
    if prompts_dir:
        path = Path(prompts_dir) / "token_limit_prompts.txt"
        if path.exists():
            text = path.read_text()
            truncated = text.split("[TRUNCATED_MESSAGE]", 1)[-1].split("[FINAL_MESSAGE]")[0].strip()
            final = text.split("[FINAL_MESSAGE]", 1)[-1].strip() if "[FINAL_MESSAGE]" in text else ""
            return truncated or TRUNCATED_NOTICE, final or FINAL_NOTICE
    return TRUNCATED_NOTICE, FINAL_NOTICE
