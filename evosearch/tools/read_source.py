"""read_document and read_video — the source itself, not a model's account of it.

The reading tools next to these send a source to a small model and return its answer. That is the
right shape for a question, and the wrong one for *"show me what this actually says"*: the model
paraphrases, it sometimes returns its own reasoning instead of an answer, and either way the text the
agent reasons over is not the text in the corpus.

**A document arrives as a range, a clip arrives whole**, because the unit differs. A document has no
size limit and every turn carries the whole conversation again, so one handed over entire can cost the
turn that received it; it returns a range and says where that sits, the same way a search returns a
page and says how many there are. A clip is one moment of play, and part of one is not a thing that
can be returned — so what bounds a clip read is how many clips it names.

**Two tools rather than one, split by modality.** `read_video` returns a clip's text, which is its
recorded event captions in an Oracle corpus and its generated caption in a Default one, so an arm's
tools are the same in both modes. A clip in the corpus that has no text is reported as such rather
than as an id that does not exist.
"""

from __future__ import annotations

from typing import Any

from evosearch.tools import sources
from evosearch.tools.base import Tool, ToolError

__all__ = ["ReadDocumentTool", "ReadVideoTool"]

#: How many lines one read returns when the caller does not say. Enough to see what a source is and
#: to read a short one whole, small enough that reading the wrong source costs little.
DEFAULT_LINES = 100

#: And how much of it, whatever the line count asks for. A line has no length limit, so a count
#: alone bounds nothing — the reply says which lines it managed, and the rest is one more call.
#:
#: Large enough that most sources arrive whole; a long box score is read in two or more calls.
MAX_READ_CHARS = 12_000

#: And how large the whole reply may be, since a call names several sources and a per-source budget
#: therefore bounds nothing. A read at this size costs about what one search does, so it is a ceiling
#: on the pathological case rather than a limit ordinary reading meets.
MAX_REPLY_CHARS = 50_000


class _ReadSource(Tool):
    """One modality's sources, handed back as text. Subclasses set the index, the wording, and how
    much of a source one read returns."""

    #: Which index holds this modality, and which one holds the other — so an id that is not here
    #: can be said to be there.
    index_role: str = "documents"
    other_role: str = ""

    #: How many sources one call may name. Reading in batches is how a set gets covered, so this sits
    #: above what that takes and exists to stop a reply nothing can act on.
    MAX_SOURCES = 25

    parameters: list[dict] = []

    def run(self, ids: list[str] | str = (), **asked: Any) -> Any:
        if isinstance(ids, str):
            ids = [ids]
        if not ids:
            raise ToolError(f"give at least one id, from a {self.found_by} result")
        if len(ids) > self.MAX_SOURCES:
            raise ToolError(f"read at most {self.MAX_SOURCES} at a time, not {len(ids)}.")

        found = self._fetch(list(ids))
        if not found:
            raise ToolError(self._not_here(list(ids)))

        read = {source_id: self._present(text, **asked) for source_id, text in found.items()}
        served = sum(len(one["text"]) for one in read.values())
        if served > MAX_REPLY_CHARS:
            raise ToolError(f"those {len(read)} sources come to more than one reply holds. "
                            "Read fewer at a time.")

        missing = [i for i in ids if i not in found]
        return {"sources": read, **({"warning": f"no such id: {missing}"} if missing else {})}

    def _present(self, text: str, **asked: Any) -> dict[str, str]:
        """One source as the agent receives it."""
        raise NotImplementedError

    def _fetch(self, ids: list[str]) -> dict[str, str]:
        raise NotImplementedError

    def _not_here(self, ids: list[str]) -> str:
        """Said when none of the ids are in this index, and where they are if they are elsewhere.

        The two indices hold different modalities and an id names one of them, so "not found" and
        "not found here" are different facts and only the second says what to do about it.
        """
        said = f"nothing in the {self.index_role} index has those ids: {ids}."
        if (self.other_role and self.other_role in self.backend.indices
                and self.backend.client is not None):
            elsewhere = self._elsewhere(ids)
            if elsewhere:
                return f"{said} {elsewhere} is in the {self.other_role} index."
        return said

    def _elsewhere(self, ids: list[str]) -> str:
        body = {"query": {"ids": {"values": ids}}, "size": 1, "_source": False}
        hits = self.backend.client.search(
            index=self.backend.index(self.other_role), body=body).get("hits", {}).get("hits", [])
        return hits[0]["_id"] if hits else ""


class ReadDocumentTool(_ReadSource):
    name = "read_document"
    index_role = "documents"
    other_role = "video"
    found_by = "search_documents"
    description = (
        "Read a document's own text: a press recap, a box score, a season sheet.\n"
        "Returns the text itself rather than an answer drawn from it; document_qa answers a focused "
        f"question about a document instead. Up to {_ReadSource.MAX_SOURCES} documents may be read "
        "in one call.\n"
        f"One read returns {DEFAULT_LINES} lines by default, and says how many the source has, so a "
        "long one is read by asking for the next range.\n"
        "A read is bounded by size as well as by line count. One that stops early says so, and where "
        "the rest begins."
    )
    #: One worked example for each sport whose document corpus this tool supports.
    examples = {
        "basketball": """Input:
{"ids": ["937750_espn_report"], "start": 1, "count": 40}

Output:
{
  "sources": {
    "937750_espn_report": {
      "lines": "1-40 of 96",
      "text": "DENVER -- Nikola Jokic had 37 points ...\\n..."
    }
  }
}
""",
        "soccer": """Input:
{"ids": ["5235001_espn_report"], "start": 1, "count": 2}

Output:
{
  "sources": {
    "5235001_espn_report": {
      "lines": "1-2 of 20",
      "text": "Manchester City will head into the new year with an eight-point lead at the top of the Premier League after Phil Foden 's first-half goal earned them a 1-0 win at Brentford on Wednesday.\nFoden stroked home in the 16th minute from Kevin De Bruyne 's pass and it proved sufficient to seal a 10th successive league win for Pep Guardiola's relentless champions."
    }
  }
}
""",
    }
    examples["hockey"] = """Input:
{"ids": ["228112_espn_report"], "start": 1, "count": 1}

Output:
{
  "sources": {
    "228112_espn_report": {
      "lines": "1-1 of 19",
      "text": "TORONTO -- Auston Matthews had another big opening night for the Toronto Maple Leafs ."
    }
  }
}
"""
    parameters = [
        {"name": "ids", "type": "array", "items": {"type": "string"}, "required": True,
         "description": "Documents to read by exact doc_id. Use doc_id values returned by "
                        "search_documents."},
        {"name": "start", "type": "integer", "required": False,
         "description": "First line to return, counting from 1. Defaults to 1."},
        {"name": "count", "type": "integer", "required": False,
         "description": f"How many lines to return. Defaults to {DEFAULT_LINES}."},
    ]

    def _example(self) -> str:
        """The worked example for the attached corpus's sport."""
        sport = self.backend.sport
        if sport not in self.examples:
            raise ValueError(f"{self.name} has no example for sport {sport!r}; it has "
                             f"{sorted(self.examples)}")
        return self.examples[sport]

    def _present(self, text: str, start: Any = 1, count: Any = DEFAULT_LINES,
                 **_: Any) -> dict[str, str]:
        """A range of the document, because a document is long enough that the range is the point."""
        return _lines(text, _whole(start, "start"), _whole(count, "count"))

    def _fetch(self, ids: list[str]) -> dict[str, str]:
        return sources.document_text(self.backend.client, self.backend.index("documents"), ids)


class ReadVideoTool(_ReadSource):
    name = "read_video"
    index_role = "video"
    other_role = "documents"
    found_by = "search_videos"
    description = (
        "Read a clip's event captions.\n"
        "Returns the captions themselves rather than an answer drawn from them; video_qa answers a "
        "focused question about a clip instead.\n"
        f"A clip is returned whole, and up to {_ReadSource.MAX_SOURCES} may be read in one call."
    )
    #: One worked example for each supported sport and video-mode combination.
    examples = {
        ("basketball", "oracle"): """Input:
{"ids": ["937750_243", "937750_244"]}

Output:
{
  "sources": {
    "937750_243": {
      "text": "Nikola Jokic (#15) assisted by Monte Morris (Score: Denver Nuggets 109 - 109 Golden State Warriors).\\nNikola Jokic (#15) performed 2 PT Made from Restricted Area with a Lay up using a Fake shot during a Pick'n'pop involving a Drives Right with the Right hand while contested guarded by Draymond Green (Score: Denver Nuggets 111 - 109 Golden State Warriors)."
    },
    "937750_244": {
      "text": "Andrew Wiggins (#22) assisted by Jordan Poole (Score: Denver Nuggets 111 - 109 Golden State Warriors).\\nAndrew Wiggins (#22) performed 3 PT Made from Corner with a Jumper during a Catch and shoot with the Right hand while uncontested (Score: Denver Nuggets 111 - 112 Golden State Warriors)."
    }
  }
}
""",
        ("basketball", "default"): """Input:
{"ids": ["937750_243", "937750_244"]}

Output:
{
  "sources": {
    "937750_243": {
      "text": "Nikola Jokic executed a Pick'n'Roll, assisting Jamal Murray, who made a 2-point layup from the Restricted Area using a change of speed while driving left with his right hand, contested by Kevon Looney. The teams are the Denver Nuggets and the Golden State Warriors, with the current score at 111 - 109 following the shot."
    },
    "937750_244": {
      "text": "Kevon Looney (#5) assisted Klay Thompson (#11), who made a 3-point jumper from the wing during a catch-and-shoot with his right hand, uncontested by Nikola Jokic (#15). The teams are the Denver Nuggets and Golden State Warriors, with the current score at 111 - 112 following the shot."
    }
  }
}
""",
        ("soccer", "oracle"): """Input:
{"ids": ["5235001_0"]}

Output:
{
  "sources": {
    "5235001_0": {
      "text": "J. Grealish made a backward pass to Fernandinho (Score: Brentford 0 - 0 Manchester City).\\nFernandinho made a lateral pass to João Cancelo (Score: Brentford 0 - 0 Manchester City).\\nJoão Cancelo made a pass to Rúben Dias (Score: Brentford 0 - 0 Manchester City)."
    }
  }
}
""",
        ("soccer", "default"): """Input:
{"ids": ["5235001_0"]}

Output:
{
  "sources": {
    "5235001_0": {
      "text": "Rodri, the defensive midfielder for Manchester City, executed a free kick, which was followed by Aymeric Laporte, the left center-back, making a touch to carry the ball. The teams competing are Manchester City and Southampton."
    }
  }
}
""",
    }
    examples[("hockey", "oracle")] = """Input:
{"ids": ["228112_0"]}

Output:
{
  "sources": {
    "228112_0": {
      "text": "John Tavares (#91) took a faceoff against Colin White (#36) in the Neutral Zone (Score: Ottawa Senators 0 - 0 Toronto Maple Leafs)."
    }
  }
}
"""
    examples[("hockey", "default")] = """Input:
{"ids": ["228112_0"]}

Output:
{
  "sources": {
    "228112_0": {
      "text": "Mitchell Marner (#16) faces off against Nick Holden (#5) in the Neutral Zone. Morgan Rielly (#44) executes a Touch and an unsuccessful Dump in the Neutral Zone, followed by Puck losses in the Offensive Zone. The teams are the Ottawa Senators and Toronto Maple Leafs."
    }
  }
}
"""
    parameters = [
        {"name": "ids", "type": "array", "items": {"type": "string"}, "required": True,
         "description": "Clips to read by exact clip_id. Use clip_id values returned by "
                        "search_videos."},
    ]

    def run(self, ids: list[str] | str = (), **unknown: Any) -> Any:
        """The clips' text, with known clips that have none, unknown ids and parameters this tool
        does not take reported apart."""
        if isinstance(ids, str):
            ids = [ids]
        if not ids:
            raise ToolError(f"give at least one id, from a {self.found_by} result")
        if len(ids) > self.MAX_SOURCES:
            raise ToolError(f"read at most {self.MAX_SOURCES} at a time, not {len(ids)}.")

        texts = sources.window_text(self.backend, list(ids))
        if not texts.found and not texts.unavailable:
            raise ToolError(self._not_here(list(ids)) +
                            (f" Unknown parameters {sorted(unknown)} were dropped." if unknown else ""))
        read = {source_id: self._present(text) for source_id, text in texts.found.items()}
        if sum(len(one["text"]) for one in read.values()) > MAX_REPLY_CHARS:
            raise ToolError(f"those {len(read)} sources come to more than one reply holds. "
                            "Read fewer at a time.")
        reply: dict[str, Any] = {"sources": read}
        if texts.unavailable:
            reply["unavailable"] = texts.unavailable
        # A parameter this tool does not take is dropped, and said so, as the search tools say it.
        warnings = ([f"no such id: {texts.unknown}"] if texts.unknown else []) + (
            [f"unknown parameters {sorted(unknown)}"] if unknown else [])
        if warnings:
            reply["warning"] = "; ".join(warnings)
        return reply

    def _present(self, text: str, **_: Any) -> dict[str, str]:
        """The clip entire, so there is no range to report: a clip is one moment of play."""
        return {"text": text}

    def _example(self) -> str:
        """The worked example for the attached corpus's sport and video mode."""
        identity = self.backend.sport, self.backend.video_mode
        if identity not in self.examples:
            raise ValueError(f"{self.name} has no example for sport {identity[0]!r} and video mode "
                             f"{identity[1]!r}; it has {sorted(self.examples)}")
        return self.examples[identity]


def _whole(value: Any, name: str) -> int:
    """A positive whole number, or a `ToolError` naming the one that was not."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ToolError(f"{name} must be a whole number, not {value!r}") from None
    if number < 1:
        raise ToolError(f"{name} counts from 1")
    return number


def _lines(text: str, start: int, count: int) -> dict[str, str]:
    """The asked-for range of a source, cut to what fits, and where it sits in the whole.

    A line always arrives whole: half a caption is worse than one fewer. The first is taken however
    long it is, so a source of one enormous line is returned rather than refused.
    """
    lines = text.splitlines()
    asked = lines[start - 1:start - 1 + count]
    taken: list[str] = []
    spent = 0
    for line in asked:
        if taken and spent + len(line) + 1 > MAX_READ_CHARS:
            break
        spent += len(line) + bool(taken)
        taken.append(line)
    last = start + len(taken) - 1 if taken else start - 1
    read = {"lines": f"{start}-{last} of {len(lines)}", "text": "\n".join(taken)}

    # Said only when the budget cut it short, since a caller whose own count ran out can see that
    # from the range, and one cut by the budget cannot.
    if len(taken) < len(asked):
        read["more"] = f"stopped at the size limit; the rest begins at line {last + 1}."
    return read
