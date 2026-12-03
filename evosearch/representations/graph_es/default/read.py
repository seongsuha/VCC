"""Read the captions and metadata of exact Event nodes."""

from __future__ import annotations

import json
from typing import Any

from evosearch.tools.base import Tool, ToolError
from . import soccer_prompts
from .access import lookup_events, lookup_warnings, validate_event_ids

#: The combined caption-text budget across one read call.
MAX_TEXT_CHARS = 50_000


class ReadEventTool(Tool):
    name = "read_event"
    description = r'''Read video event captions and metadata for the requested Events.'''
    parameters = [
        {"name": "event_ids", "type": "array", "items": {"type": "string"}, "required": True,
         "description": "Event IDs to read. Provide between 1 and 25 IDs."},
    ]
    example = r'''Input:
{
  "event_ids": [
    "176182:event:176182_94#a1",
    "176182:event:176182_94#a2"
  ]
}

Output:
{
  "events": {
    "176182:event:176182_94#a1": {
      "metadata": {
        "season": "19-20",
        "date": "2019-11-08",
        "game_id": "176182",
        "teams": [
          "New Orleans Pelicans",
          "Toronto Raptors"
        ],
        "period": 2,
        "game_clock": {
          "start_remaining": "07:23",
          "end_remaining": "07:19"
        }
      },
      "text": "Fred VanVleet secured a rebound.\n\nSource caption context:\nThe teams competing are the New Orleans Pelicans and the Toronto Raptors, with the current score at 33 - 50 following the shot."
    },
    "176182:event:176182_94#a2": {
      "metadata": {
        "season": "19-20",
        "date": "2019-11-08",
        "game_id": "176182",
        "teams": [
          "New Orleans Pelicans",
          "Toronto Raptors"
        ],
        "period": 2,
        "game_clock": {
          "start_remaining": "07:23",
          "end_remaining": "07:19"
        }
      },
      "text": "Kyle Lowry assisted Danny Green.\n\nSource caption context:\nThe teams competing are the New Orleans Pelicans and the Toronto Raptors, with the current score at 33 - 50 following the shot."
    }
  }
}'''

    def _example(self) -> str:
        return soccer_prompts.example("read") if self.backend.sport == "soccer" else super()._example()

    def run(self, event_ids: list[str] = (), **unknown: Any) -> dict:
        event_ids = validate_event_ids(event_ids, "read")
        result = lookup_events(self.backend, event_ids)
        warnings = lookup_warnings(result)
        if unknown:
            warnings.append(f"unknown parameters {sorted(unknown)}")
        if not result.found:
            raise ToolError("; ".join(warnings))
        reply: dict[str, Any] = {"events": {}}
        remaining = MAX_TEXT_CHARS
        for event_id, event in result.found.items():
            if len(event.text) > remaining:
                reply["note"] = (f"Output stopped before Event {json.dumps(event_id)} because the "
                                 f"{MAX_TEXT_CHARS:,}-character text limit was reached.")
                break
            reply["events"][event_id] = {"metadata": event.metadata, "text": event.text}
            remaining -= len(event.text)
        if warnings:
            reply["warning"] = "; ".join(warnings)
        return reply
