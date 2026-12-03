"""The Qwen family, served locally by vLLM through an OpenAI-compatible endpoint.

The tools are handed over as schemas, not described in the prompt. vLLM then builds the tool section
of the prompt from the model's own chat template, and parses the reply back into structured calls
before we see it. That matters because Qwen3.6 is trained to write

    <tool_call><function=name><parameter=x>value</parameter></function></tool_call>

so asking it, in prose, for JSON inside those same tags is asking for a different format in the
same wrapper. That mismatch is where malformed calls come from.

The server has to be started with `--enable-auto-tool-choice --tool-call-parser qwen3_coder`, and
`--reasoning-parser qwen3` so thinking is separated from the reply rather than left in it. Without
those flags the calls come back as raw text, and the loop, which reads only structured calls, treats
such a reply as one that made no call.
"""

from __future__ import annotations

from evosearch.harness.react.base import (SAID_NOTHING, SERVER_UNAVAILABLE,
                                          ReactLoop, Reply)


class QwenReactLoop(ReactLoop):
    """Chat completions against a vLLM server."""

    REPLY_SETTING = "max_tokens"

    def call_server(self, messages: list[dict]) -> Reply:
        self.last_reply = None                  # this turn's answer, not a previous turn's

        def send():
            # Only what the experiment declares, so what was sent is what the run recorded.
            arguments = {"model": self.model, "messages": messages,
                         **{key: self.generate[key]
                            for key in ("temperature", "top_p", "seed", "max_tokens")
                            if key in self.generate}}
            effort = self.generate.get("reasoning_effort")
            if effort is not None:
                arguments["reasoning_effort"] = effort
            # How much of the reply the reasoning may take, so the rest can carry the call or the
            # answer. No default: the experiment declares it or nothing does, and a run then says in
            # its own file what a turn was allowed to do.
            #
            # **Through `extra_body`, because the client only accepts its own parameters.** The server
            # takes this one; passing it as a keyword raises `unexpected keyword argument` on every
            # request, which the retry then reports as the server being unreachable.
            budget = self.generate.get("thinking_token_budget")
            if budget is not None:
                arguments["extra_body"] = {"thinking_token_budget": budget}
            if self.schemas:
                arguments["tools"] = self.schemas
            response = self.client.chat.completions.create(**arguments)
            self.last_reply = response          # it answered, whatever it said
            # A reply that only calls a tool has empty content, so emptiness alone is not failure.
            # Treating it as one retries a perfectly good call and then reports the server as
            # unreachable.
            return response if self.has_something_to_say(response) else None

        # **The two failures are told apart here, because this is the last place they differ.**
        # `with_retry` returns None whether every attempt raised or every attempt came back empty,
        # and by then a server that was never reachable looks exactly like a model that said
        # nothing four times. One is ours and one is the model's.
        response = self.with_retry(send)
        if response is None:
            reached = self.last_reply is not None
            return Reply(content=SAID_NOTHING if reached else SERVER_UNAVAILABLE)
        return self.reply_from(response)
