"""video_qa — ask about a clip, and answer from its text.

The video half of the question tools, as `document_qa` is the document half. Each clip's text is
handed to a language model with the question, and the clip itself is never opened: in an Oracle
corpus that text is the clip's recorded event captions, in a Default one the caption generated
offline from its frames.

`read_video` returns the same text unread; this returns an answer drawn from it. A clip in the
corpus that has no text is reported, and no model is asked about it.
"""

from __future__ import annotations

from typing import Any

from evosearch.tools import sources
from evosearch.tools.base import Tool, ToolError, read_each
from evosearch.tools.categories import categories_for


PROMPT = """You are a helpful assistant. Analyse the provided textual description of a video clip \
and answer the user's question.
If you can't find the relevant information to answer, return "there is no evidence" as the answer.

=== Clip Description ===
{context}
========================

Question: {query}

You MUST provide your answer in the following JSON format within answer tags as below.

<answer>
{{
  "answer": "Your answer here.",
  "evidence": "A short paragraph giving the events that support your answer and your reasoning."
}}
</answer>"""


class VideoQATool(Tool):
    name = "video_qa"
    description = (
        "Ask a focused question about specific video clips you have already found, by their "
        "clip_ids. Answers from the event captions of those clips. To inspect a clip's captions "
        "directly, use read_video.\n"
        "Note that the QA model reads each clip independently and does not know about the "
        "other clips. Be careful of this when formulating your question — a question that "
        "compares two clips cannot be answered by either of them alone."
    )
    #: A worked call and reply drawn from each supported sport and video mode.
    examples = {
        ("basketball", "oracle"): """Input:
{"clip_ids": ["937750_243", "937750_244"], "query": "What type of shot does the player use?"}

Output:
{
  "answers": {
    "937750_243": {
      "answer": "Layup",
      "evidence": "The clip description explicitly states that Nikola Jokic 'performed 2 PT Made from Restricted Area with a Lay up'. This directly identifies the shot type as a layup, which is confirmed by the context of the play involving a drive to the basket (described as 'Drives Right with the Right hand') and the restricted area location. The mention of 'using a Fake shot' describes a technique used during the layup but does not change the fundamental shot type."
    },
    "937750_244": {
      "answer": "three-point jumper",
      "evidence": "The clip description explicitly states that Andrew Wiggins 'performed 3 PT Made from Corner with a Jumper'. This indicates the shot was a three-point jumper (a jump shot taken from beyond the three-point line) specifically from the corner of the court. The term 'Jumper' directly identifies the shot type as a jump shot, and '3 PT' confirms it was a three-point attempt. The context of 'Catch and shoot' further supports this as a clean, unassisted jump shot."
    }
  }
}
""",
        ("basketball", "default"): """Input:
{"clip_ids": ["937750_243", "937750_244"], "query": "What type of shot does the player use?"}

Output:
{
  "answers": {
    "937750_243": {
      "answer": "layup",
      "evidence": "The clip description explicitly states that Jamal Murray 'made a 2-point layup from the Restricted Area using a change of speed while driving left with his right hand.' A layup is defined as a shot taken while moving toward the basket, typically with one hand, and the description confirms this action with specific details about the shot's execution and location."
    },
    "937750_244": {
      "answer": "3-point jumper",
      "evidence": "The clip description explicitly states that Klay Thompson 'made a 3-point jumper from the wing during a catch-and-shoot with his right hand.' The term '3-point jumper' directly identifies the shot type, as it specifies both the distance (3-point range) and the shooting motion (jumper). The context of 'from the wing' further confirms the shot was taken from the three-point line area, consistent with a 3-pointer."
        }
  }
}
""",
        ("soccer", "oracle"): """Input:
{"clip_ids": ["5235001_0"], "query": "What type of pass does J. Grealish make?"}

Output:
{
  "answers": {
    "5235001_0": {
      "answer": "backward pass",
      "evidence": "J. Grealish made a backward pass to Fernandinho (Score: Brentford 0 - 0 Manchester City)."
    }
  }
}
""",
        ("soccer", "default"): """Input:
{"clip_ids": ["5235001_0"], "query": "What type of set piece does Rodri take?"}

Output:
{
  "answers": {
    "5235001_0": {
      "answer": "free kick",
      "evidence": "The clip description states that Rodri executed a free kick."
    }
  }
}
""",
    }
    examples[("hockey", "oracle")] = """Input:
{"clip_ids": ["228112_0"], "query": "In which zone does the faceoff occur?"}

Output:
{
  "answers": {
    "228112_0": {
      "answer": "Neutral Zone",
      "evidence": "John Tavares took a faceoff against Colin White in the Neutral Zone."
    }
  }
}
"""
    examples[("hockey", "default")] = """Input:
{"clip_ids": ["228112_0"], "query": "In which zone does the faceoff occur?"}

Output:
{
  "answers": {
    "228112_0": {
      "answer": "Neutral Zone",
      "evidence": "The caption states that Mitchell Marner faces off against Nick Holden in the Neutral Zone."
    }
  }
}
"""
    parameters = [
        {"name": "clip_ids", "type": "array", "items": {"type": "string"}, "required": True,
         "description": 'Clips to ask about. Use the clip_id values search_videos '
                        'returned, e.g. ["22597_84"].'},
        {"name": "query", "type": "string", "required": True,
         "description": "The question to answer about them."},
    ]

    def run(self, clip_ids: list[str] | str = (), query: str = "", **_: Any) -> Any:
        if isinstance(clip_ids, str):
            clip_ids = [clip_ids]
        if not clip_ids:
            raise ToolError("give at least one clip_id, from a search_videos result")
        if not query:
            raise ToolError("give a question to answer")

        texts = sources.window_text(self.backend, list(clip_ids))
        if not texts.found and not texts.unavailable:
            raise ToolError(f"nothing in the video index has those ids: {list(clip_ids)}. "
                            f"Use a clip_id from a search_videos result.")

        answers = (read_each(self._reader(),
                             {clip_id: {"prompt": PROMPT.format(context=text, query=query)}
                              for clip_id, text in texts.found.items()})
                   if texts.found else {})
        reply: dict[str, Any] = {"answers": answers}
        if texts.unavailable:
            reply["unavailable"] = texts.unavailable
        if texts.unknown:
            reply["warning"] = f"no such clip: {texts.unknown}"
        return reply

    def _example(self) -> str:
        identity = self.backend.sport, self.backend.video_mode
        if identity not in self.examples:
            raise ValueError(f"{self.name} has no example for sport {identity[0]!r} and video mode "
                             f"{identity[1]!r}; it has {sorted(self.examples)}")
        return self.examples[identity]

    def _description(self) -> str:
        return f"{type(self).description}\n\n{categories_for(self.backend.sport)}"

    def _reader(self):
        reader = self.backend.settings.get("reader")
        if reader is None:
            raise ToolError("no reader model is attached for video_qa")
        return reader
