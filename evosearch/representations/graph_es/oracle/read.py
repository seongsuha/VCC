"""Read the captions and metadata of exact Event nodes."""

from __future__ import annotations

import json
from typing import Any

from evosearch.representations.graph_es.oracle import prompts
from evosearch.representations.graph_es.oracle.access import (
    lookup_events, lookup_warnings, validate_event_ids,
)
from evosearch.tools.base import Tool, ToolError

#: The combined caption-text budget across one read call.
MAX_TEXT_CHARS = 50_000


class ReadEventTool(Tool):
    name = "read_event"
    description = """Read video event captions and metadata for the requested Events."""
    parameters = [
        {"name": "event_ids", "type": "array", "items": {"type": "string"}, "required": True,
         "description": "Event IDs to read. Provide between 1 and 25 IDs."},
    ]
    example = '''Input:
{
  "event_ids": [
    "176182:event:141704956",
    "176182:event:141672081"
  ]
}

Output:
{
  "events": {
    "176182:event:141704956": {
      "metadata": {
        "season": "19-20",
        "date": "2019-11-08",
        "game_id": "176182",
        "teams": [
          "New Orleans Pelicans",
          "Toronto Raptors"
        ],
        "period": 1,
        "game_clock": "11:50"
      },
      "text": "Pascal Siakam (#43) assisted by Fred VanVleet (Score: New Orleans Pelicans 0 - 0 Toronto Raptors)."
    },
    "176182:event:141672081": {
      "metadata": {
        "season": "19-20",
        "date": "2019-11-08",
        "game_id": "176182",
        "teams": [
          "New Orleans Pelicans",
          "Toronto Raptors"
        ],
        "period": 1,
        "game_clock": "11:50"
      },
      "text": "Pascal Siakam (#43) performed 2 PT Made from Restricted Area with a Floater during a Hand offs involving a Drives Left with the Right hand while contested guarded by Brandon Ingram (Score: New Orleans Pelicans 0 - 2 Toronto Raptors)."
    }
  }
}'''

    def _example(self) -> str:
        return prompts.READ_EXAMPLE if self.backend.sport == "soccer" else super()._example()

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
