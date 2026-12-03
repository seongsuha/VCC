"""browse_hierarchy — one hierarchy node and all of its immediate children."""

from __future__ import annotations

import json
from typing import Any, Iterator

from evosearch.representations.hierarchy_es import schema
from evosearch.representations.hierarchy_es.access import segment_metadata_fields
from evosearch.representations.hierarchy_es.prompts import (SOCCER_BROWSE_DESCRIPTION,
                                                           SOCCER_BROWSE_EXAMPLE)
from evosearch.tools.base import Tool, ToolError

__all__ = ["BrowseHierarchyTool"]

#: Internal traversal page size. It does not limit the children returned to the agent.
PAGE_SIZE = 500

#: Fixed English labels keep agent-facing descriptions independent of process locale.
MONTH_NAMES = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

#: The agent-facing display names of the three hierarchy phases.
PHASE_NAMES = {"regular": "Regular season", "play-in": "Play-in", "post": "Postseason"}

#: Agent-facing metadata fields for Basketball's organizing nodes.
BASKETBALL_METADATA = {
    "root": ("sport",),
    "season": ("season", "date_range"),
    "phase": ("season", "phase", "date_range"),
    "month": ("season", "phase", "month", "date_range"),
    "series": ("season", "phase", "teams", "date_range"),
    "game": ("season", "date", "game_id", "phase", "teams", "final_scores"),
    "period": ("season", "date", "game_id", "teams", "period", "game_clock"),
}

#: Soccer node projections follow its league and half topology.
SOCCER_METADATA = {
    "root": ("sport",),
    "league": ("sport", "league", "date_range"),
    "season": ("league", "season", "date_range"),
    "month": ("league", "season", "month", "date_range"),
    "game": ("league", "season", "date", "game_id", "teams", "final_scores", "has_video"),
    "period": ("league", "season", "date", "game_id", "teams", "period", "game_clock"),
}


class BrowseHierarchyTool(Tool):
    name = "browse_hierarchy"
    description = (
        "Browse the corpus as a hierarchy of seasons, phases, months or playoff series, games, "
        "periods, and Segments. Returns one node's metadata, parent, and immediate children."
    )
    parameters = [
        {"name": "node_id", "type": "string", "required": False,
         "description": "The exact node_id to open. Leave it out to open the hierarchy root."},
    ]
    example = """Input:
{"node_id": "203231#p3"}

Output:
{
  "node_id": "203231#p3",
  "node_type": "period",
  "parent_id": "203231",
  "metadata": {
    "season": "19-20",
    "date": "2019-10-24",
    "game_id": "203231",
    "teams": ["Houston Rockets", "Milwaukee Bucks"],
    "period": 3,
    "game_clock": {"start": "12:00", "end": "0:00"}
  },
  "children": [
    {"node_id": "203231#p3#s1", "node_type": "segment", "description": "3rd quarter, 12:00-9:00"},
    {"node_id": "203231#p3#s2", "node_type": "segment", "description": "3rd quarter, 9:00-6:00"},
    {"node_id": "203231#p3#s3", "node_type": "segment", "description": "3rd quarter, 6:00-3:00"},
    {"node_id": "203231#p3#s4", "node_type": "segment", "description": "3rd quarter, 3:00-0:00"}
  ]
}
"""

    def _description(self) -> str:
        return SOCCER_BROWSE_DESCRIPTION if self.backend.sport == "soccer" else super()._description()

    def _example(self) -> str:
        return SOCCER_BROWSE_EXAMPLE if self.backend.sport == "soccer" else super()._example()

    def run(self, node_id: str | None = None) -> dict[str, Any]:
        if node_id is not None and not isinstance(node_id, str):
            raise ToolError("node_id must be a string.")
        requested = self.backend.sport if node_id is None else node_id
        if not requested:
            raise RuntimeError("the attached hierarchy has no sport root identifier")
        node = self._node(requested)
        if node is None:
            if node_id is None:
                raise RuntimeError(f"the hierarchy has no root node {requested!r}")
            raise ToolError(f"no such node_id: {json.dumps(node_id)}")

        children = list(self._children(requested))
        return {
            "node_id": requested,
            "node_type": node["node_type"],
            "parent_id": node.get("parent_id"),
            "metadata": _metadata(requested, node, sport=self.backend.sport,
                                  video_mode=self.backend.video_mode),
            "children": [_child(child, sport=self.backend.sport, video_mode=self.backend.video_mode)
                         for child in children],
        }

    def _node(self, node_id: str) -> dict[str, Any] | None:
        """Return one exact hierarchy node, or None when its ID is absent."""
        if self.backend.client is None:
            raise ToolError("no index is attached — attach() has not run, or it failed")
        response = self.backend.client.mget(
            index=self.backend.index("hierarchy"), ids=[node_id], _source=["metadata"],
        )
        docs = response.get("docs", [])
        if len(docs) != 1 or docs[0].get("_id") != node_id:
            raise RuntimeError(f"the hierarchy returned an invalid lookup for {node_id!r}")
        if "error" in docs[0]:
            raise RuntimeError(docs[0]["error"])
        if not docs[0].get("found"):
            return None
        source = docs[0].get("_source")
        if not isinstance(source, dict) or not isinstance(source.get("metadata"), dict):
            raise RuntimeError(f"{node_id}: hierarchy record has no metadata")
        return _validate(node_id, source["metadata"], sport=self.backend.sport)

    def _children(self, parent_id: str) -> Iterator[dict[str, Any]]:
        """Yield every immediate child in its stored sibling order."""
        sort = [
            {"metadata.position": {"order": "asc"}},
            {"metadata.node_id": {"order": "asc"}},
        ]
        after = None
        seen = set()
        while True:
            body: dict[str, Any] = {
                "query": {"term": {"metadata.parent_id": parent_id}},
                "sort": sort,
                "size": PAGE_SIZE,
                "_source": ["metadata"],
            }
            if after is not None:
                body["search_after"] = after
            response = self.backend.client.search(
                index=self.backend.index("hierarchy"), body=body,
            )
            hits = response.get("hits", {}).get("hits", [])
            for hit in hits:
                source = hit.get("_source")
                if not isinstance(source, dict) or not isinstance(source.get("metadata"), dict):
                    raise RuntimeError(f"child of {parent_id!r} has no metadata")
                child = _validate(hit.get("_id"), source["metadata"], sport=self.backend.sport)
                if child.get("parent_id") != parent_id:
                    raise RuntimeError(f"{child['node_id']}: query returned the wrong parent")
                yield child
            if len(hits) < PAGE_SIZE:
                return
            if "sort" not in hits[-1]:
                raise RuntimeError(f"children of {parent_id!r} have no search sort values")
            marker = tuple(hits[-1]["sort"])
            if marker in seen:
                raise RuntimeError(f"children of {parent_id!r} repeated a search page")
            seen.add(marker)
            after = hits[-1]["sort"]


def _validate(node_id: Any, metadata: dict[str, Any], *, sport: str) -> dict[str, Any]:
    """Return metadata for one internally consistent hierarchy node."""
    if not isinstance(node_id, str) or metadata.get("node_id") != node_id:
        raise RuntimeError(f"hierarchy ID {node_id!r} disagrees with its stored node_id")
    node_type = metadata.get("node_type")
    if node_type not in schema.child_types(sport):
        raise RuntimeError(f"{node_id}: unknown hierarchy node type {node_type!r}")
    if "position" not in metadata:
        raise RuntimeError(f"{node_id}: hierarchy node has no position")
    return metadata


def _metadata(node_id: str, node: dict[str, Any], *, sport: str, video_mode: str) -> dict[str, Any]:
    """Return the agent-facing metadata projection for one opened node."""
    if node["node_type"] == "segment":
        fields = segment_metadata_fields(sport=sport, video_mode=video_mode)
    else:
        projections = {"basketball": BASKETBALL_METADATA, "soccer": SOCCER_METADATA}
        fields = projections[sport][node["node_type"]]
    missing = [field for field in fields if field not in node]
    if missing:
        raise RuntimeError(f"{node_id}: {node['node_type']} metadata has no {missing}")
    return {field: node[field] for field in fields}


def _child(node: dict[str, Any], *, sport: str, video_mode: str) -> dict[str, str]:
    """Return one child pointer and its selection description."""
    return {
        "node_id": node["node_id"],
        "node_type": node["node_type"],
        "description": _description(node, sport=sport, video_mode=video_mode),
    }


def _description(node: dict[str, Any], *, sport: str, video_mode: str) -> str:
    """Return the selection description for one child node."""
    kind = node["node_type"]
    _metadata(node["node_id"], node, sport=sport, video_mode=video_mode)
    if kind == "league":
        return {"EPL": "English Premier League (EPL)", "LaLiga": "LaLiga"}[node["league"]]
    if kind == "season":
        span = node["date_range"]
        return f"{node['season']} season, {span['start']} to {span['end']}"
    if kind == "phase":
        span = node["date_range"]
        phase = PHASE_NAMES.get(node["phase"])
        if phase is None:
            raise RuntimeError(f"{node['node_id']}: unknown phase {node['phase']!r}")
        return f"{phase}, {span['start']} to {span['end']}"
    if kind == "month":
        span = node["date_range"]
        try:
            year, number = (int(part) for part in node["month"].split("-"))
            month = MONTH_NAMES[number]
        except (AttributeError, IndexError, TypeError, ValueError):
            raise RuntimeError(
                f"{node['node_id']}: invalid calendar month {node['month']!r}"
            ) from None
        if year < 1 or not 1 <= number <= 12 or len(node["month"]) != 7:
            raise RuntimeError(f"{node['node_id']}: invalid calendar month {node['month']!r}")
        return f"{month} {year}, games from {span['start']} to {span['end']}"
    if kind == "series":
        span = node["date_range"]
        return f"{' vs '.join(node['teams'])}, {span['start']} to {span['end']}"
    if kind == "game":
        final = " - ".join(f"{team} {node['final_scores'][team]}" for team in node["teams"])
        return f"{node['date']}, {final}"
    if kind in {"period", "segment"}:
        clock = node["game_clock"]
        return f"{_period_name(node['period'], sport=sport)}, {clock['start']}-{clock['end']}"
    raise RuntimeError(f"{node['node_id']}: a root cannot be a child")


def _period_name(period: int, *, sport: str) -> str:
    """Return the selected sport's name of a numbered period."""
    if sport == "soccer":
        return {1: "1st half", 2: "2nd half"}[period]
    if period <= 4:
        return f"{_ordinal(period)} quarter"
    return f"{_ordinal(period - 4)} overtime"


def _ordinal(number: int) -> str:
    """Return a positive integer as an English ordinal."""
    if not isinstance(number, int) or isinstance(number, bool) or number < 1:
        raise RuntimeError(f"invalid period ordinal {number!r}")
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(
        number % 10, "th")
    return f"{number}{suffix}"
