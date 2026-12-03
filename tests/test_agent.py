"""The agent's loop: it calls a tool, reads the result and answers."""

from __future__ import annotations

import json

from evosearch.harness.agent import VideoResearchAgent
from evosearch.representations.base import Representation
from evosearch.tools.base import Backend, Tool
from tests.conftest import QWEN_SETTINGS

FOUND = "Kemba Walker scored 30."


class FakeTool(Tool):
    name = "fake_search"
    description = "Finds things."
    parameters = [{"name": "query", "type": "string", "required": True}]

    def run(self, **kwargs):
        return {"results": [FOUND]}


class FakeRepr(Representation):
    """A representation with no index, so the agent can be tested without one."""

    name = "fake"

    def attach(self, build_id, **_):
        self.backend = Backend()

    def toolset(self):
        return [FakeTool(self.backend)]

    def env_description(self):
        return "A corpus of games."


class ScriptedClient:
    """An OpenAI-shaped client that says whatever it was told to."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = self

    @property
    def completions(self):
        return self

    def create(self, **kwargs):
        """A reply is either text, or `("tool", name, arguments)` for a structured call."""
        self.requests.append(kwargs)
        said = self.replies.pop(0)
        text, calls = said, None
        if isinstance(said, tuple):
            text, calls = "", [type("T", (), {
                "id": "call_1",
                "function": type("F", (), {"name": said[1],
                                           "arguments": json.dumps(said[2])})()})()]
        return type("R", (), {
            "choices": [type("C", (), {"message": type("M", (), {
                "content": text, "tool_calls": calls})()})()],
            "usage": type("U", (), {"model_dump": lambda self: {
                "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})()})()


def test_the_agent_calls_a_tool_then_answers():
    client = ScriptedClient([("tool", "fake_search", {"query": "who scored 30"}),
                             "<answer>Kemba Walker</answer>"])
    agent = VideoResearchAgent(build_id="b", model="fake", client=client,
                               representation=FakeRepr(), generate=QWEN_SETTINGS)

    answer, record = agent.predict("Who scored 30?")

    assert answer == "Kemba Walker"
    assert record["error"] is None
    assert record["tools_called"] == ["fake_search"]
    assert FOUND in json.dumps(client.requests[1]["messages"])
