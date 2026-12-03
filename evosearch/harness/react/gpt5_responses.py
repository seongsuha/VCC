"""GPT-5 through the Responses API.

The one family whose message handling genuinely differs, and tool calling differs with it. Four
things are shaped differently here than in Chat Completions:

    the system prompt   becomes `instructions`, outside the conversation
    every other message becomes an input item
    a tool schema       is flat — {"type": "function", "name", "description", "parameters"} —
                        rather than nested under a "function" key
    a tool call         arrives as an item in `response.output` with type "function_call", and its
                        result goes back as an item of type "function_call_output". There is no
                        `tool` role in this API at all

So this file is a translation layer, for messages and tool calls alike. The loop and the context
manager go on speaking Chat Completions shape internally — an assistant message with `tool_calls`,
then a `role: "tool"` message carrying `tool_call_id` — and `to_input_items` converts at the
boundary. Nothing shared has to know this API exists.

**Reasoning is carried across turns, and that is why this file keeps state.** A reasoning model
returns reasoning items alongside its tool calls, and a request that omits them asks the model to
continue from work it can no longer see. They are not text we can read and not part of the
conversation: they are opaque payloads belonging to the turn that produced them. So they are held
here, keyed by the id of the tool call they arrived with — the one identifier that survives
`base._as_dicts`, which strips our own turn numbers — and put back in front of that call when the
input is rebuilt. A turn the context manager has pruned never reaches `to_input_items`, so its
reasoning is never replayed: pruning and continuity stay consistent without either knowing about the
other.

`store=true` keeps each response with the provider. Each turn resends the conversation and its
reasoning items rather than using `previous_response_id`.
"""

from __future__ import annotations

import json
from typing import Any

from evosearch.harness.react.base import SERVER_UNAVAILABLE, ReactLoop, Reply

#: Asked for explicitly, because without it the reasoning items come back with nothing in them to
#: carry and continuity silently becomes a no-op.
ENCRYPTED_REASONING = "reasoning.encrypted_content"

#: What an experiment must declare to run this family. None has a default: a window, an output budget
#: and an effort are properties of the model being called, and a number chosen here would be a guess
#: applied to whichever model someone later names. `gpt-5.4` defaults to no reasoning at all, so an
#: unset effort is not a mild omission — it is a different experiment.
REQUIRED_SETTINGS = ("context_window", "max_output_tokens", "reasoning_effort")


class GPT5ResponsesReactLoop(ReactLoop):
    """The Responses API, where the system prompt is not a message and a tool result is not a role."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        missing = [name for name in REQUIRED_SETTINGS if self.generate.get(name) is None]
        if missing:
            raise ValueError(
                f"{type(self).__name__} needs {', '.join(missing)} in the experiment's `agent` "
                f"block. These describe the model being called, so there is no default that is "
                f"right for the next one.")

        if not isinstance(self.generate.get("parallel_tool_calls", False), bool):
            raise ValueError("parallel_tool_calls must be a boolean")

        #: Reasoning items from earlier turns, by the id of the tool call they arrived with. Cleared
        #: per question, because the loop is built per question and nothing carries between them.
        self.reasoning_by_call: dict[str, list] = {}

    def call_server(self, messages: list[dict]) -> Reply:
        instructions, items = self.to_input_items(messages)

        def send():
            arguments = {
                "model": self.model,
                "input": items,
                "instructions": instructions,
                "max_output_tokens": int(self.generate["max_output_tokens"]),
                "reasoning": {"effort": self.generate["reasoning_effort"]},
                # Kept by the provider so each request can be read in its dashboard. The next turn is
                # still built from this process's copy, so the trajectory stays the whole record.
                "store": True,
                "include": [ENCRYPTED_REASONING],
                # Off unless the experiment turns it on: the loop runs only the first call of a turn.
                "parallel_tool_calls": self.generate.get("parallel_tool_calls", False),
            }
            if self.schemas:
                arguments["tools"] = [self.flatten_schema(s) for s in self.schemas]
            if self.generate.get("temperature") is not None:
                arguments["temperature"] = self.generate["temperature"]

            response = self.client.responses.create(**arguments)
            if getattr(response, "status", None) in ("failed", "cancelled"):
                raise RuntimeError(f"model response {response.status}")
            return response

        response = self.with_retry(send)
        if response is None:
            return Reply(content=SERVER_UNAVAILABLE)

        content = self.text_of(response).strip()
        calls = self.calls_of(response)
        self.remember_reasoning(response, calls)
        return Reply(content=content, calls=calls,
                     finish_reason=self.finish_reason_of(response),
                     usage=self.usage_of(response))

    # ── reasoning carried between turns ───────────────────────────────────────

    @staticmethod
    def reasoning_of(response) -> list:
        """The reasoning items in a response, in the order they were produced."""
        return [item for item in (getattr(response, "output", None) or [])
                if getattr(item, "type", None) == "reasoning"]

    def remember_reasoning(self, response, calls: list[dict]) -> None:
        """File this turn's reasoning under the call it belongs to.

        The first call anchors the reasoning once for the whole response. A response without calls
        has no durable identifier in the conversation, so its reasoning is not retained.
        """
        items = self.reasoning_of(response)
        if items and calls:
            key = calls[0].get("id")
            if key:
                self.reasoning_by_call[key] = items

    # ── schemas ───────────────────────────────────────────────────────────────

    @staticmethod
    def flatten_schema(schema: dict) -> dict:
        """A Chat Completions tool schema as the Responses API wants it.

        Chat nests the details under `function`; Responses puts them at the top level. Building the
        Chat shape once in `parsing.tool_to_openai_schema` and flattening here keeps one definition
        of what a tool looks like, rather than two that can drift.
        """
        function = schema.get("function", schema)
        flat = {"type": "function", "name": function.get("name"),
                "description": function.get("description", "")}
        if function.get("parameters") is not None:
            flat["parameters"] = function["parameters"]
        return flat

    # ── the conversation, translated ──────────────────────────────────────────

    def to_input_items(self, messages: list[dict]) -> tuple[str, list[Any]]:
        """Split the system prompt out, and turn the rest into input items.

        Three cases beyond plain text. An assistant message that called tools becomes its reasoning
        items followed by one `function_call` item per call it made. A `tool` message becomes a
        `function_call_output` carrying the id of the call it answers. Everything else is a role and
        some content.

        **Only calls that were answered are replayed.** A loop may execute fewer calls than the
        model requested. Reading the answered ids from the conversation excludes calls without
        results, regardless of the loop's execution limit.

        An instance method rather than a class one: the reasoning carried between turns lives on the
        loop, and there is one loop per question.
        """
        answered = {message.get("tool_call_id") for message in messages
                    if message.get("role") == "tool"}
        instructions = ""
        items: list[Any] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "") or ""

            if role == "system":
                instructions = content
                continue

            if role == "tool":
                # No `tool` role exists here; a result is a typed item pointing at its call.
                items.append({"type": "function_call_output",
                              "call_id": message.get("tool_call_id"),
                              "output": content})
                continue

            if role == "assistant" and message.get("tool_calls"):
                if content.strip():
                    items.append({"role": "assistant", "content": content})
                replayed = [call for call in message["tool_calls"]
                            if call.get("id") in answered]
                # Before the call they belong to, which is the turn the model is being asked to
                # continue from.
                for call in replayed:
                    items.extend(self.reasoning_by_call.get(call.get("id"), []))
                for call in replayed:
                    function = call.get("function", call)
                    arguments = function.get("arguments")
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments or {})
                    items.append({"type": "function_call", "call_id": call.get("id"),
                                  "name": function.get("name"), "arguments": arguments})
                continue

            items.append({"role": "assistant" if role == "assistant" else "user",
                          "content": content})
        return instructions, items

    # ── reading a response ────────────────────────────────────────────────────

    @staticmethod
    def calls_of(response) -> list[dict]:
        """The tool calls, flattened to what `_call_tool` expects.

        They arrive as items in `output` rather than on a message, which is why `base.reply_from`
        cannot be reused here.
        """
        calls = []
        for item in getattr(response, "output", None) or []:
            if getattr(item, "type", None) != "function_call":
                continue
            arguments = getattr(item, "arguments", None)
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except ValueError:
                    # The API said this was a call, so it is one. Let the tool explain the problem.
                    arguments = {"_unparsed": arguments}
            calls.append({"name": getattr(item, "name", None), "arguments": arguments or {},
                          "id": getattr(item, "call_id", None)})
        return calls

    @staticmethod
    def finish_reason_of(response) -> str:
        """Normalised to the words the loop already understands.

        `length` has to survive the translation: it is how a reply cut off mid-sentence is told apart
        from the model having nothing more to say, and the loop gives them different advice.
        """
        incomplete = getattr(response, "incomplete_details", None)
        reason = getattr(incomplete, "reason", None) if incomplete else None
        if reason in ("max_output_tokens", "max_tokens", "length"):
            return "length"
        status = getattr(response, "status", None)
        return "length" if status == "incomplete" else "stop"

    @staticmethod
    def text_of(response) -> str:
        """The reply text, from whichever shape this response happens to be."""
        if getattr(response, "output_text", None):
            return response.output_text

        text = ""
        for item in getattr(response, "output", None) or []:
            kind = getattr(item, "type", None)
            if kind == "message":
                for part in getattr(item, "content", None) or []:
                    text += getattr(part, "text", "") or ""
            elif kind == "text":
                text += getattr(item, "text", "") or ""
        return text
