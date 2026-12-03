"""The ReAct loop: think, call a tool, read the result, repeat until answered.

Every model family runs this same loop. What actually differs between them is one method — how a
list of messages becomes a request — so that is the only thing the family files implement. Writing
the loop out once per family is how its copies drift apart.

One turn is: fit the conversation into the window, ask the model, and then either run the tool it
asked for, accept its answer, or tell it that it did neither.

No agent framework is imported here. The loop is a plain object over dict messages, so it can be
imported, read and tested anywhere, including on a node with no GPU and no server running.
"""

from __future__ import annotations

import json
import random
import time
from typing import Any, Callable

from evosearch.harness import parsing
from evosearch.harness.deadline import QuestionTimeout
from evosearch.tools.activate_skill import ACTIVATE_SKILL
from evosearch.harness.context import ContextManager

__all__ = ["ReactLoop", "Turn", "Reply", "MAX_TURNS"]

MAX_TURNS = 30
MAX_TRIES = 4          # a local vLLM on the same cluster either answers or is down
RETRY_BASE_SECONDS = 2.0
RETRY_CEILING_SECONDS = 30.0

#: What `call_server` returns when the server could not be reached at all. The loop stops on it
#: rather than treating it as a bad reply — otherwise a dead server is retried on every turn until
#: the turn budget runs out, and comes out looking like a slow candidate instead of broken
#: infrastructure. The gates depend on being able to tell the two apart.
SERVER_UNAVAILABLE = "\x00server-unavailable"

#: The server answered, and the answer was empty — no text and no tool call.
#:
#: **Not the same as being unreachable.** An empty reply is discarded and retried, and discarding is
#: not an exception, so without this sentinel it comes out as "the server could not be reached" when
#: every request in fact succeeded. That matters because `infrastructure` says our equipment broke:
#: the smoke gate halts the run on it, and an evaluation records it as `solver_api_error` rather
#: than as the model's wrong answer.
SAID_NOTHING = "\x00said-nothing"

#: Said when a reply did neither. It does not describe how to call a tool — that is the server's
#: business, and asking for a format the model was not trained on is how malformed calls happen.
#: Answering is the only thing left that we ask for in a particular shape.
NO_ACTION_REMINDER = (
    "Error: that reply contained neither a tool call nor an answer. Call one of the tools you were "
    "given, or give your final answer inside <answer></answer>.")

#: Said when the model ran out of output tokens mid-sentence. Different advice from the reminder
#: above, because the problem is length rather than the model failing to act.
TRUNCATED_REMINDER = (
    "Error: your last reply was cut off because it reached the output length limit. Be brief: "
    "either make one tool call, or give your final answer.")

#: Said at the start of the last turn. A budget the model cannot see is one it spends on another
#: search, and a question that ends mid-search returns nothing at all.
#:
#: **On the last turn rather than earlier.** A model told it has two turns left has room for one more
#: search, which is the thing it was already going to do — so the warning has to leave no turn to
#: spend on anything but the answer.
#:
#: It names both endings, because the instructions allow the no-answer reply on this turn alone: an
#: agent that has something says it, and one that has nothing says so.
FINAL_TURN_WARNING = (
    "This is your last turn. Give your final answer now, inside <answer></answer>, from what you "
    "already have. If you have no clue at all, say exactly <answer>I cannot find the answer in the "
    "provided documents or videos.</answer>")


def _ignored_note(ran: str, ignored: list[dict]) -> str:
    """Appended to the observation when a reply carried more than one call.

    The prompt asks for exactly one and only the first runs, so without this the model believes both
    ran and reasons about a result it never received.
    """
    names = ", ".join(str(c.get("name")) for c in ignored) or "the rest"
    return (f"\n\nNote: you made {len(ignored) + 1} tool calls. Only one tool call at a time is "
            f"allowed, so only {ran} ran. {names} did not — call it next turn if you still need it.")


class Turn(dict):
    """One entry in the trajectory. A dict so it serialises without ceremony."""


class Reply(dict):
    """What one call to the model produced.

    Four things: what it said, what it asked to run, why it stopped, and what it cost. A dict rather
    than a tuple, so the next field added does not change every family file's signature.

    `stop` is the server's own word for why generation ended. `length` means the model ran out of
    room mid-sentence, which is a budget problem and looks nothing like the model having no more to
    say; keeping them apart is the point of recording it.

    `reasoning` is thinking the server separated out of the reply. With a reasoning parser configured
    it arrives in its own field rather than in `content`, so a reply can look empty while the model
    in fact planned at length.

    **It goes back into the conversation**, as `reasoning_content` on the assistant message. The chat
    template renders it inside `<think>` tags for the turns since the last question — the whole of an
    agent loop — and drops it from earlier rounds itself. Carried, a conclusion outlives the turn that
    reached it; dropped, the model derives it again from the same evidence every turn, and a reply
    that is all reasoning leaves nothing behind at all.
    """

    def __init__(self, content: str = "", calls: list[dict] | None = None,
                 finish_reason: str | None = None, usage: dict | None = None,
                 reasoning: str = "") -> None:
        super().__init__(content=content or "", calls=list(calls or []),
                         finish_reason=finish_reason, usage=usage or {},
                         reasoning=reasoning or "")


class ReactLoop:
    """Runs one question to an answer, and records how it got there.

    Subclasses implement `call_server`. Everything else — retries, the turn budget, the context
    window, dispatching tools, deciding when it is finished — is here and shared.
    """

    def __init__(self, model: str, client: Any, tools: list[Any],
                 system_prompt: str = "", generate: dict | None = None,
                 max_turns: int = MAX_TURNS, context: ContextManager | None = None,
                 on_event: Callable[[str, dict], None] | None = None,
                 max_tries: int = MAX_TRIES) -> None:
        self.model = model
        self.client = client
        self.tools = {t.name: t for t in tools}
        self.generate = generate or {}
        self.max_turns = max_turns
        self.max_tries = max_tries
        self.on_event = on_event

        self.system_prompt = system_prompt + parsing.tool_prompt(list(tools))
        #: The tools as the API wants them. Handed to the server so it can build the prompt from the
        #: model's own template, rather than being described in prose we wrote.
        self.schemas = [parsing.tool_to_openai_schema(t) for t in tools]
        #: The most recent reply the server returned, whatever was in it. Set by the family's
        #: `call_server` and cleared at the start of each one, so "did the server answer at all"
        #: is a fact about this turn rather than about some earlier turn that did.
        self.last_reply: Any = None
        self.context = context or ContextManager(model=model)
        # A candidate's own manager may leave the hard limit unset; it is this model's window.
        if self.context.max_context_tokens is None:
            self.context.max_context_tokens = self.conversation_window()
        self.context.function_tokens = ContextManager.function_token_cost(self.schemas, model)

    # ── what a family must provide ────────────────────────────────────────────

    #: The setting that bounds one reply, which is charged against the same window as the
    #: conversation.
    REPLY_SETTING = "max_output_tokens"

    def conversation_window(self) -> int:
        """What the window leaves for the conversation: `context_window` minus the reply."""
        missing = [name for name in ("context_window", self.REPLY_SETTING)
                   if self.generate.get(name) is None]
        if missing:
            raise ValueError(f"{type(self).__name__} needs {', '.join(missing)} in its settings")
        window, reply = int(self.generate["context_window"]), int(self.generate[self.REPLY_SETTING])
        if reply >= window:
            raise ValueError(f"{self.REPLY_SETTING} {reply} leaves nothing of a {window}-token "
                             f"window for the conversation")
        return window - reply

    def call_server(self, messages: list[dict]) -> Reply:
        """Send the conversation and hand back a `Reply`."""
        raise NotImplementedError(f"{type(self).__name__} must implement call_server()")

    # ── reading a response, shared by every family that speaks Chat Completions ──

    @staticmethod
    def has_something_to_say(response: Any) -> bool:
        """Did the server answer? This decides whether to retry, not whether the turn was useful.

        Not the same as "did the model write text". A reply that only calls a tool has empty
        content, and a reply cut off at the output limit has neither text nor a call — both are
        answers, and retrying either only spends the same prompt again.
        """
        try:
            choice = response.choices[0]
        except (AttributeError, IndexError, TypeError):
            return False
        content = getattr(choice.message, "content", None)
        return bool((content and content.strip())
                    or getattr(choice.message, "tool_calls", None)
                    or getattr(choice, "finish_reason", None) == "length")

    def reply_from(self, response: Any) -> Reply:
        """A `Reply` from a Chat Completions response, with the calls flattened.

        `_call_tool` wants `{"name", "arguments"}`; the API nests those under `function` and hands
        arguments over as a JSON string. Flattening here means the loop and the tools never have to
        know which shape they came in.
        """
        choice = response.choices[0]
        message = choice.message
        calls = []
        for raw in (getattr(message, "tool_calls", None) or []):
            function = getattr(raw, "function", None) or raw
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", None)
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except ValueError:
                    # The server said this was a tool call, so it is one; a model that wrote
                    # unparseable arguments should hear that from the tool, not be treated as
                    # having said nothing.
                    arguments = {"_unparsed": arguments}
            calls.append({"name": name, "arguments": arguments or {},
                          "id": getattr(raw, "id", None)})

        # Thinking the server split out of the reply. Unread, a model that reasons at length has
        # that reasoning discarded and its reply looks empty.
        reasoning = (getattr(message, "reasoning_content", None)
                     or getattr(message, "reasoning", None) or "")
        content = (getattr(message, "content", None) or "").strip()
        return Reply(content=content, calls=calls,
                     finish_reason=getattr(choice, "finish_reason", None),
                     usage=self.usage_of(response), reasoning=str(reasoning).strip())

    # ── the loop ──────────────────────────────────────────────────────────────

    def run(self, question: str) -> tuple[str, list[Turn]]:
        """Answer one question. Returns the answer and the trajectory that produced it."""
        trajectory: list[Turn] = []
        try:
            return self._run(question, trajectory)
        except QuestionTimeout as failure:
            failure.trajectory = trajectory
            raise

    def _run(self, question: str, trajectory: list[Turn]) -> tuple[str, list[Turn]]:
        """Run the loop while retaining its partial trajectory if the question times out."""
        self.context.reset([{"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": question}])

        # **What the model was shown, before it is shown anything.** The prompt is assembled on the
        # server from the schemas sent with the request, so the text the model actually reads exists
        # nowhere in this repository and this emit is the only record of it. Once per question — the
        # instructions and the schemas are identical across a run, and the turns carry what changes.
        self._emit("request", {"system_prompt": self.system_prompt, "question": question,
                               "tools": self.schemas, "max_turns": self.max_turns,
                               "model": self.model, "generate": self.generate})
        answer = ""

        for turn in range(1, self.max_turns + 1):
            if turn == self.max_turns:
                self.context.add({"role": "user", "content": FINAL_TURN_WARNING, "turn": turn})
                trajectory.append(Turn(turn=turn, role="user", content=FINAL_TURN_WARNING,
                                       reason="the last turn"))
                self._emit("warning", trajectory[-1])

            status, messages, meta = self.context.fit()
            reply = self.call_server(_as_dicts(messages))
            content, calls = reply["content"], reply["calls"]

            if content == SERVER_UNAVAILABLE:
                trajectory.append(Turn(turn=turn, role="system", infrastructure=True,
                                       content="the model server could not be reached"))
                self._emit("infrastructure", trajectory[-1])
                return "", trajectory

            if content == SAID_NOTHING:
                # The server answered and the answer was empty. That is the model saying nothing,
                # which is what the reminder already exists for — so it costs a turn and the
                # question continues, rather than ending as an infrastructure failure.
                trajectory.append(Turn(turn=turn, role="system", content="the model said nothing",
                                       reason="no content and no tool call"))
                self._emit("said_nothing", trajectory[-1])
                self.context.add({"role": "user", "content": NO_ACTION_REMINDER, "turn": turn})
                continue

            record = Turn(turn=turn, role="assistant", content=content, usage=reply["usage"],
                          context=meta, context_status=status, tool_calls=calls,
                          finish_reason=reply["finish_reason"], reasoning=reply.get("reasoning", ""))
            # Everything the model said goes in — its reasoning, its text, every call it made, though
            # only one of those calls runs — because it reads this back as the record of its own turn.
            self.context.add({"role": "assistant", "content": content, "turn": turn,
                              **({"reasoning_content": reply["reasoning"]}
                                 if reply.get("reasoning") else {}),
                              **({"tool_calls": _api_calls(calls)} if calls else {})})
            trajectory.append(record)
            self._emit("assistant", record)

            if calls:
                # One call runs a turn, which the prompt asks for and the observation restates when a
                # reply carried more.
                result = self._call_tool(calls[0])
                record["ignored_tool_calls"] = calls[1:]
                # The tool's own output stays clean in the trajectory; the note about ignored calls
                # goes only to the model, which is the one that needs telling.
                observation = result["output"]
                if len(calls) > 1:
                    observation += _ignored_note(str(calls[0].get("name")), calls[1:])
                    record["told_about_ignored"] = True
                # Back as a `tool` message, which is what the model was trained to read and what
                # the chat template renders into `<tool_response>` itself. Hand-wrapping it into a
                # `user` message only works by accident, when the template sniffs for those tags.
                self.context.add({"role": "tool", "content": observation, "turn": turn,
                                  "tool_call_id": calls[0].get("id") or f"call_{turn}"})
                record_tool = Turn(turn=turn, role="tool", **result)
                # A research skill was activated: its procedure goes into the system message rather
                # than coming back as the tool's output, because a tool result is prunable and the
                # system message is not. The tool did the validating — an unresolved name has no
                # body, so nothing is appended and the two paths cannot disagree.
                body = self._activated_skill(calls[0])
                if body is not None:
                    record_tool["skill"] = calls[0].get("arguments", {}).get("name")
                    record_tool["skill_loaded"] = self.context.extend_system(body)
                trajectory.append(record_tool)
                self._emit("tool", trajectory[-1])
                continue

            if reply["finish_reason"] == "length":
                # Out of room mid-sentence. Nothing to run and nothing to answer, but it is a budget
                # problem rather than the model declining to act, and the reminder below would be
                # the wrong advice. Recorded so it can be told apart from silence.
                trajectory.append(Turn(turn=turn, role="system", truncated=True,
                                       content="the reply hit the output token limit"))
                self._emit("truncated", trajectory[-1])
                self.context.add({"role": "user", "content": TRUNCATED_REMINDER, "turn": turn})
                continue

            if parsing.is_termination(content):
                answer = _answer_from(content)
                record["final"] = True
                break

            self.context.add({"role": "user", "content": NO_ACTION_REMINDER, "turn": turn})
            trajectory.append(Turn(turn=turn, role="user", content=NO_ACTION_REMINDER,
                                   reason="no tool call and no answer"))
            self._emit("reminder", trajectory[-1])
        else:
            # The budget ran out. Recorded as its own outcome: a question that ran out of turns is
            # a different thing from one answered wrongly, and the two need different fixes.
            trajectory.append(Turn(turn=self.max_turns, role="system",
                                   content="turn budget exhausted", exhausted=True))

        return answer, trajectory

    def _call_tool(self, call: dict) -> dict:
        name = call.get("name", "")
        arguments = call.get("arguments", {}) or {}
        tool = self.tools.get(name)
        if tool is None:
            return {"tool": name, "arguments": arguments,
                    "output": f"Error: there is no tool called {name!r}. "
                              f"Available: {', '.join(sorted(self.tools))}"}
        started = time.time()
        output = tool.call(arguments)
        return {"tool": name, "arguments": arguments, "output": output,
                "seconds": round(time.time() - started, 2)}

    def _activated_skill(self, call: dict) -> str | None:
        """The body to append to the system message, or None if this call was not an activation.

        Asked of the tool rather than kept on the loop, because the tool already holds the skills
        and is the thing that decided whether the name was real. The loop's job is only placement —
        which is the loop's because a tool instance is shared across every question in a set while
        the loop, and its context, are rebuilt for each one.
        """
        if call.get("name") != ACTIVATE_SKILL:
            return None
        tool = self.tools.get(ACTIVATE_SKILL)
        resolve = getattr(tool, "body_for", None)
        if resolve is None:
            return None
        return resolve((call.get("arguments") or {}).get("name"))

    def _emit(self, kind: str, record: dict) -> None:
        if self.on_event:
            self.on_event(kind, record)

    # ── shared plumbing for the family files ──────────────────────────────────

    def with_retry(self, send: Callable[[], Any], max_tries: int | None = None) -> Any:
        """Call the server, backing off on failure.

        Returns None when every attempt failed, which the caller turns into an error string rather
        than an exception — a dead server should end the question, not the whole run.
        """
        max_tries = max_tries or self.max_tries
        for attempt in range(max_tries):
            try:
                response = send()
                if response is not None:
                    return response
            except Exception as failure:                       # noqa: BLE001
                self._emit("api_error", {"attempt": attempt + 1, "error": str(failure)})
            if attempt < max_tries - 1:
                delay = min(RETRY_BASE_SECONDS * (2 ** attempt) + random.uniform(0, 1),
                            RETRY_CEILING_SECONDS)
                time.sleep(delay)
        return None

    @staticmethod
    def usage_of(response: Any) -> dict:
        """Token usage, normalised across the two APIs' different names for the same numbers."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return {}
        try:
            counts = usage.model_dump()
        except (AttributeError, TypeError):
            try:
                counts = dict(usage)
            except (TypeError, ValueError):
                counts = {}
        for name, fallback in (("prompt_tokens", "input_tokens"),
                               ("completion_tokens", "output_tokens")):
            if name not in counts:
                counts[name] = counts.get(fallback, getattr(usage, name, 0) or 0)
        counts.setdefault("total_tokens", getattr(usage, "total_tokens", 0) or 0)
        return counts


#: Fields a message may carry beyond `role` and `content`. Dropping `tool_calls` on the way out
#: would mean the model never sees its own calls, dropping `tool_call_id` would leave every tool
#: reply unattached to the call it answers, and dropping `reasoning_content` would mean the model
#: never sees what it worked out on its own previous turns.
MESSAGE_FIELDS = ("role", "content", "tool_calls", "tool_call_id", "name", "reasoning_content")


def _as_dicts(messages: list[Any]) -> list[dict]:
    """The conversation as the API wants it: dicts, and nothing of ours that it did not ask for."""
    out = []
    for message in messages:
        source = message if isinstance(message, dict) else {
            field: getattr(message, field, None) for field in MESSAGE_FIELDS}
        out.append({field: source[field] for field in MESSAGE_FIELDS
                    if source.get(field) is not None})
    return out


def _api_calls(calls: list[dict]) -> list[dict]:
    """Our flat calls put back into the shape the API expects on an assistant message."""
    return [{"id": call.get("id") or f"call_{index}", "type": "function",
             "function": {"name": call.get("name"),
                          "arguments": json.dumps(call.get("arguments") or {})}}
            for index, call in enumerate(calls, start=1)]


def _answer_from(content: str) -> str:
    """What is inside <answer>, or the whole reply if the model said it could not find one."""
    import re

    found = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
    if found:
        return found.group(1).strip()
    return parsing.NO_ANSWER_PHRASE if parsing.NO_ANSWER_PHRASE in content else content.strip()
