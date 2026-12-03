"""segment_qa — independent focused questions over canonical Segments."""

from __future__ import annotations

from typing import Any

from evosearch.representations.hierarchy_es.access import (MAX_SEGMENTS, lookup_segments,
                                                           lookup_warnings)
from evosearch.representations.hierarchy_es.prompts import SOCCER_DEFAULT_QA_EXAMPLE
from evosearch.representations.hierarchy_es.prompts import (DEFAULT_QA_EXAMPLE, SOCCER_CATEGORIES,
                                                           SOCCER_QA_EXAMPLE)
from evosearch.tools.base import Tool, ToolError, read_each
from evosearch.tools.categories import categories_for

__all__ = ["SegmentQATool"]

#: The reader instruction used independently for each requested Segment.
PROMPT = """You are a helpful assistant. Analyse the provided video event captions and answer the \
user's question.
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


class SegmentQATool(Tool):
    name = "segment_qa"
    description = (
        "Ask a focused question about specific Segments you have already found, by their "
        "segment_ids. Answers from the video event captions of those Segments. To inspect a "
        "Segment's captions directly, use read_segment.\n"
        "Note that the QA model reads each Segment independently and does not know about the other "
        "Segments. Be careful of this when formulating your question — a question that compares "
        "two Segments cannot be answered by either of them alone."
    )
    parameters = [
        {"name": "segment_ids", "type": "array", "items": {"type": "string"},
         "required": True,
         "description": "Segments to ask about by exact segment_id, up to four at a time."},
        {"name": "query", "type": "string", "required": True,
         "description": "The question to answer about them."},
    ]
    example = """Input:
{"segment_ids": ["203231#p4#s3"], "query": "What type of shot did Khris Middleton make at 3:42 in the fourth quarter?"}

Output:
{
  "answers": {
    "203231#p4#s3": {
      "answer": "a contested three-point jumper",
      "evidence": "At 3:42 in the fourth quarter, Khris Middleton made a three-point shot from the point with a jumper while contested."
    }
  }
}
"""

    def _example(self) -> str:
        if self.backend.sport == "soccer" and self.backend.video_mode == "default":
            return SOCCER_DEFAULT_QA_EXAMPLE
        if self.backend.sport == "basketball" and self.backend.video_mode == "default":
            return DEFAULT_QA_EXAMPLE
        return SOCCER_QA_EXAMPLE if self.backend.sport == "soccer" else super()._example()

    def run(self, segment_ids: list[str] = (), query: str = "", **_: Any) -> dict[str, Any]:
        if not isinstance(segment_ids, list):
            raise ToolError("segment_ids must be an array.")
        if not segment_ids:
            raise ToolError("give at least one id")
        if len(segment_ids) > MAX_SEGMENTS:
            raise ToolError(f"ask about at most {MAX_SEGMENTS} at a time, not {len(segment_ids)}.")
        if any(not isinstance(segment_id, str) or not segment_id for segment_id in segment_ids):
            raise ToolError("segment_ids must contain non-empty strings.")
        if not isinstance(query, str) or not query.strip():
            raise ToolError("give a question to answer")

        looked_up = lookup_segments(self.backend, segment_ids)
        warnings = lookup_warnings(looked_up)
        if not looked_up.found:
            raise ToolError("; ".join(warnings))
        calls = {
            segment_id: {"prompt": PROMPT.format(context=segment.text, query=query)}
            for segment_id, segment in looked_up.found.items()
        }
        read = read_each(self._reader(), calls)
        answers = {segment_id: read[segment_id] for segment_id in dict.fromkeys(segment_ids)
                   if segment_id in read}
        reply: dict[str, Any] = {"answers": answers}
        if warnings:
            reply["warning"] = "; ".join(warnings)
        return reply

    def _description(self) -> str:
        categories = (SOCCER_CATEGORIES if self.backend.sport == "soccer"
                      else categories_for(self.backend.sport))
        return f"{type(self).description}\n\n{categories}"

    def _reader(self) -> Any:
        reader = self.backend.settings.get("reader")
        if reader is None:
            raise ToolError("no reader model is attached for segment_qa")
        return reader
