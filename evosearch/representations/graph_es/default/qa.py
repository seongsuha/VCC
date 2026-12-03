"""Ask independent questions about Event captions."""

from __future__ import annotations

from typing import Any

from evosearch.tools.base import Tool, ToolError, read_each
from evosearch.tools.categories import categories_for
from . import soccer_prompts
from .access import lookup_events, lookup_warnings, validate_event_ids

#: The reader instruction applied independently to each Event.
PROMPT = """You are a helpful assistant. Analyse the provided video event captions and answer the user's question.
If you can't find the relevant information to answer, return "there is no evidence" as the answer.

=== Video Event Captions ===
{context}
============================

Question: {query}

You MUST provide your answer in the following JSON format within answer tags as below.

<answer>
{{
  "answer": "Your answer here.",
  "evidence": "A short paragraph giving the events that support your answer and your reasoning."
}}
</answer>"""


class EventQATool(Tool):
    name = "event_qa"
    description = r'''Ask a focused question about specific Events you have already found, by their
event_ids. Answers from the video event captions of those Events. To inspect an
Event's caption directly, use read_event.

Note that the QA model reads each Event independently and does not know about the
other Events. Be careful of this when formulating your question — a question that
compares two Events cannot be answered by either of them alone.'''
    parameters = [
        {"name": "event_ids", "type": "array", "items": {"type": "string"}, "required": True,
         "description": "Event IDs to ask about. Provide between 1 and 25 IDs."},
        {"name": "query", "type": "string", "required": True,
         "description": "The question to answer for each Event independently."},
    ]
    example = r'''Input:
{
  "event_ids": [
    "176182:event:176182_94#a1",
    "176182:event:176182_94#a2"
  ],
  "query": "What action is described in this event?"
}

Output:
{
  "answers": {
    "176182:event:176182_94#a1": {
      "answer": "Fred VanVleet secured a rebound.",
      "evidence": "The caption states that Fred VanVleet secured a rebound."
    },
    "176182:event:176182_94#a2": {
      "answer": "Kyle Lowry assisted Danny Green.",
      "evidence": "The caption states that Kyle Lowry assisted Danny Green."
    }
  }
}'''

    def _example(self) -> str:
        return soccer_prompts.example("qa") if self.backend.sport == "soccer" else super()._example()

    def run(self, event_ids: list[str] = (), query: str = "", **_: Any) -> dict:
        event_ids = validate_event_ids(event_ids, "ask about")
        if not isinstance(query, str) or not query.strip():
            raise ToolError("give a question to answer")
        result = lookup_events(self.backend, event_ids)
        warnings = lookup_warnings(result)
        if not result.found:
            raise ToolError("; ".join(warnings))
        calls = {event_id: {"prompt": PROMPT.format(context=event.text, query=query)}
                 for event_id, event in result.found.items()}
        read = read_each(self._reader(), calls)
        answers = {event_id: read[event_id] for event_id in result.found}
        reply: dict[str, Any] = {"answers": answers}
        if warnings:
            reply["warning"] = "; ".join(warnings)
        return reply

    def _description(self) -> str:
        return f"{type(self).description}\n\n{categories_for(self.backend.sport)}"

    def _reader(self) -> Any:
        reader = self.backend.settings.get("reader")
        if reader is None:
            raise ToolError("no reader model is attached for event_qa")
        return reader
