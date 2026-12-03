"""read_segment — exact canonical Segment text and metadata."""

from __future__ import annotations

import json
from typing import Any

from evosearch.representations.hierarchy_es.access import (MAX_SEGMENTS, lookup_segments,
                                                           lookup_warnings)
from evosearch.representations.hierarchy_es.prompts import SOCCER_DEFAULT_READ_EXAMPLE
from evosearch.representations.hierarchy_es.prompts import SOCCER_READ_EXAMPLE
from evosearch.tools.base import Tool, ToolError

__all__ = ["ReadSegmentTool"]

#: The combined text budget across one read call.
MAX_TEXT_CHARS = 50_000


class ReadSegmentTool(Tool):
    name = "read_segment"
    description = "Read a Segment's video event captions and metadata."
    parameters = [
        {"name": "segment_ids", "type": "array", "items": {"type": "string"},
         "required": True,
         "description": "Segments to read by exact segment_id, up to four at a time."},
    ]

    def _example(self) -> str:
        if self.backend.sport == "soccer" and self.backend.video_mode == "default":
            return SOCCER_DEFAULT_READ_EXAMPLE
        return SOCCER_READ_EXAMPLE if self.backend.sport == "soccer" else super()._example()

    def run(self, segment_ids: list[str] = (), **unknown: Any) -> dict[str, Any]:
        if not isinstance(segment_ids, list):
            raise ToolError("segment_ids must be an array.")
        if not segment_ids:
            raise ToolError("give at least one id")
        if len(segment_ids) > MAX_SEGMENTS:
            raise ToolError(f"read at most {MAX_SEGMENTS} at a time, not {len(segment_ids)}.")
        if any(not isinstance(segment_id, str) or not segment_id for segment_id in segment_ids):
            raise ToolError("segment_ids must contain non-empty strings.")

        looked_up = lookup_segments(self.backend, segment_ids)
        warnings = lookup_warnings(looked_up)
        if unknown:
            warnings.append(f"unknown parameters {sorted(unknown)}")
        if not looked_up.found:
            raise ToolError("; ".join(warnings))

        returned: dict[str, dict] = {}
        remaining = MAX_TEXT_CHARS
        stopped_at = ""
        for segment_id in dict.fromkeys(segment_ids):
            segment = looked_up.found.get(segment_id)
            if segment is None:
                continue
            text, complete = (_complete_lines(segment.text, remaining)
                              if segment.caption_ends is None
                              else _complete_caption_blocks(segment.text, segment.caption_ends,
                                                            remaining))
            if text or not segment.text:
                returned[segment_id] = {"metadata": segment.metadata, "text": text}
                remaining -= len(text)
            if not complete:
                stopped_at = segment_id
                break

        reply: dict[str, Any] = {"segments": returned}
        if stopped_at:
            quoted = json.dumps(stopped_at)
            reply["note"] = (f"Output stopped at Segment {quoted} because the "
                             f"{MAX_TEXT_CHARS:,}-character text limit was reached.")
        if warnings:
            reply["warning"] = "; ".join(warnings)
        return reply


def _complete_lines(text: str, available: int) -> tuple[str, bool]:
    """Return the longest complete-line prefix that fits and whether it is the whole text."""
    if len(text) <= available:
        return text, True
    kept: list[str] = []
    used = 0
    for line in text.split("\n"):
        added = len(line) + (1 if kept else 0)
        if used + added > available:
            break
        kept.append(line)
        used += added
    return "\n".join(kept), False


def _complete_caption_blocks(text: str, ends: tuple[int, ...], available: int) -> tuple[str, bool]:
    """Return the longest complete-caption prefix within the remaining text budget."""
    if len(text) <= available:
        return text, True
    kept = 0
    for end in ends:
        if end > available:
            break
        kept = end
    return text[:kept], False
