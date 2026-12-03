"""Index schema and output types of the temporal hierarchy.

The build and attached representation share this declaration. Record construction and index access
remain outside this module.
"""

from __future__ import annotations

from evosearch.ingest.es import FieldType
from evosearch.representations.hierarchy_es.source import Inventory

__all__ = ["NODE_TYPES", "UPPER_TYPES", "child_types", "doc_types", "fields"]

#: The node types permitted immediately below each Basketball hierarchy node type.
BASKETBALL_CHILD_TYPES = {
    "root": frozenset({"season"}),
    "season": frozenset({"phase"}),
    "phase": frozenset({"month", "series", "game"}),
    "month": frozenset({"game"}),
    "series": frozenset({"game"}),
    "game": frozenset({"period"}),
    "period": frozenset({"segment"}),
    "segment": frozenset(),
}

#: The node types permitted immediately below each Soccer hierarchy node type.
SOCCER_CHILD_TYPES = {
    "root": frozenset({"league"}),
    "league": frozenset({"season"}),
    "season": frozenset({"month"}),
    "month": frozenset({"game"}),
    "game": frozenset({"period"}),
    "period": frozenset({"segment"}),
    "segment": frozenset(),
}

#: Every node type materialized in the temporal hierarchy.
NODE_TYPES = tuple(dict.fromkeys((*BASKETBALL_CHILD_TYPES, *SOCCER_CHILD_TYPES)))

#: Nodes that organize the hierarchy without carrying searchable evidence text.
UPPER_TYPES = frozenset(set(NODE_TYPES) - {"segment"})

#: Metadata fields stored in the hierarchy index and their index representations.
FIELDS = {
    "node_id": FieldType.KEYWORD, "node_type": FieldType.KEYWORD,
    "parent_id": FieldType.KEYWORD, "position": FieldType.INT,
    "sport": FieldType.KEYWORD, "season": FieldType.TEXT,
    "phase": FieldType.KEYWORD, "date": FieldType.DATE,
    "date_range": FieldType.RAW, "month": FieldType.KEYWORD,
    "game_id": FieldType.TEXT, "teams": FieldType.TEXT,
    "final_scores": FieldType.RAW, "period": FieldType.INT,
    "segment_ordinal": FieldType.INT, "game_clock": FieldType.RAW,
    "n_events": FieldType.INT, "n_captions": FieldType.INT,
    "caption_blocks": FieldType.RAW, "clock_elapsed_start": FieldType.INT,
    "clock_elapsed_stop": FieldType.INT,
    "league": FieldType.KEYWORD, "has_video": FieldType.BOOL,
}


def child_types(sport: str) -> dict[str, frozenset[str]]:
    """Return the parent/child topology for one supported sport."""
    if sport == "basketball":
        return BASKETBALL_CHILD_TYPES
    if sport == "soccer":
        return SOCCER_CHILD_TYPES
    raise ValueError(f"unsupported hierarchy sport {sport!r}")


def doc_types(scope: Inventory | None) -> list[str]:
    """Return populated node types, or the full declaration for an unbound probe."""
    if scope is None:
        return list(NODE_TYPES)
    kinds = list(child_types(scope.sport))
    if scope.sport == "basketball":
        if "regular" not in scope.phases:
            kinds.remove("month")
        if "post" not in scope.phases:
            kinds.remove("series")
    elif not scope.has_video:
        kinds.remove("period")
        kinds.remove("segment")
    return kinds


def fields(scope: Inventory | None) -> dict[str, str]:
    """Return populated hierarchy fields for a scope or an unbound probe."""
    declared = dict(FIELDS)
    if scope is None:
        return declared
    if scope.video_mode == "default":
        declared.pop("n_events")
    else:
        declared.pop("n_captions")
        declared.pop("caption_blocks")
    child_types(scope.sport)
    if scope.sport == "basketball":
        declared.pop("league")
        declared.pop("has_video")
        if "regular" not in scope.phases:
            declared.pop("month")
    else:
        declared.pop("phase")
        if not scope.has_video:
            counts = (("n_captions", "caption_blocks") if scope.video_mode == "default"
                      else ("n_events",))
            for name in ("period", "segment_ordinal", "game_clock",
                         "clock_elapsed_start", "clock_elapsed_stop", *counts):
                declared.pop(name)
    return declared
