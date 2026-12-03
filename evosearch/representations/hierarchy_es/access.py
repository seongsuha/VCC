"""Exact access to canonical Segment records in the hierarchy index.

Reading and question answering share this lookup. It preserves request order, distinguishes absent
IDs from other hierarchy nodes, and exposes only the agent-facing Segment metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from evosearch.tools.base import Backend, ToolError

__all__ = ["MAX_SEGMENTS", "SEGMENT_METADATA", "Segment", "SegmentLookup", "lookup_segments",
           "lookup_warnings", "project_metadata", "segment_metadata_fields"]

#: The most exact Segment IDs that one read or QA call accepts.
MAX_SEGMENTS = 4

#: Oracle Segment metadata fields shared by Segment tools.
SEGMENT_METADATA = {
    "basketball": ("season", "date", "game_id", "teams", "period", "game_clock", "n_events"),
    "soccer": ("league", "season", "date", "game_id", "teams", "period", "game_clock", "n_events"),
}


@dataclass(frozen=True, slots=True)
class Segment:
    """One canonical Segment as exact-reading tools consume it."""

    segment_id: str
    text: str
    metadata: dict
    caption_ends: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class SegmentLookup:
    """The ordered Segment records, absent IDs, and IDs of non-Segment nodes."""

    found: dict[str, Segment]
    missing: tuple[str, ...]
    invalid: tuple[str, ...]


def lookup_segments(backend: Backend, segment_ids: Iterable[str]) -> SegmentLookup:
    """Fetch exact Segment IDs in request order and classify every requested ID."""
    if backend.client is None:
        raise ToolError("no index is attached — attach() has not run, or it failed")
    requested = list(dict.fromkeys(segment_ids))
    response = backend.client.mget(
        index=backend.index("hierarchy"), ids=requested, _source=["content", "metadata"],
    )
    docs = response.get("docs", [])
    returned: dict[str, dict] = {}
    for doc in docs:
        doc_id = doc.get("_id")
        if doc_id in returned:
            raise RuntimeError(f"the hierarchy returned Segment ID {doc_id!r} more than once")
        returned[doc_id] = doc
    absent = [segment_id for segment_id in requested if segment_id not in returned]
    if absent:
        raise RuntimeError(f"the hierarchy returned no multi-get result for {absent}")

    found: dict[str, Segment] = {}
    missing: list[str] = []
    invalid: list[str] = []
    for segment_id in requested:
        doc = returned[segment_id]
        if "error" in doc:
            raise RuntimeError(doc["error"])
        if not doc.get("found"):
            missing.append(segment_id)
            continue
        source = doc.get("_source")
        if not isinstance(source, dict) or not isinstance(source.get("metadata"), dict):
            raise RuntimeError(f"{segment_id}: hierarchy record has no metadata")
        metadata = source["metadata"]
        if metadata.get("node_type") != "segment":
            invalid.append(segment_id)
            continue
        if metadata.get("node_id") != segment_id:
            raise RuntimeError(f"{segment_id}: stored node_id is {metadata.get('node_id')!r}")
        text = source.get("content")
        if not isinstance(text, str):
            raise RuntimeError(f"{segment_id}: Segment content is not text")
        shown = project_metadata(segment_id, metadata, sport=backend.sport,
                                 video_mode=backend.video_mode)
        ends = _caption_ends(metadata) if backend.video_mode == "default" else None
        found[segment_id] = Segment(segment_id, text, shown, ends)
    return SegmentLookup(found, tuple(missing), tuple(invalid))


def segment_metadata_fields(*, sport: str, video_mode: str) -> tuple[str, ...]:
    """Return the Segment fields exposed for one supported sport and video mode."""
    fields = SEGMENT_METADATA[sport]
    return (tuple("n_captions" if field == "n_events" else field for field in fields)
            if video_mode == "default" else fields)


def project_metadata(segment_id: str, metadata: dict, *, sport: str, video_mode: str) -> dict:
    """Return the complete agent-facing metadata projection of a stored Segment."""
    if metadata.get("node_type") != "segment" or metadata.get("node_id") != segment_id:
        raise RuntimeError(f"{segment_id}: record is not that Segment")
    fields = segment_metadata_fields(sport=sport, video_mode=video_mode)
    missing = [field for field in fields if field not in metadata]
    if missing:
        raise RuntimeError(f"{segment_id}: Segment metadata has no {missing}")
    return {field: metadata[field] for field in fields}


def _caption_ends(metadata: dict) -> tuple[int, ...]:
    """Return the Default block ends without exposing their source IDs."""
    return tuple(block["end"] for block in metadata["caption_blocks"])


def lookup_warnings(lookup: SegmentLookup) -> list[str]:
    """Return the common agent-facing warnings for unresolved Segment IDs."""
    warnings = [f"no such id: {list(lookup.missing)}"] if lookup.missing else []
    if lookup.invalid:
        warnings.append(f"These IDs refer to hierarchy nodes, not Segments: {list(lookup.invalid)}")
    return warnings
