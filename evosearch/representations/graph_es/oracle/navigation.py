"""Bounded, metadata-only traversal of game-local Event links."""

from __future__ import annotations

from evosearch.representations.graph_es.oracle.access import fetch_nodes
from evosearch.tools.base import Backend

#: The maximum number of links followed in each temporal direction.
HOPS = 3

#: Stored fields needed to browse Events and their direct Player connections.
PROJECTION = [f"metadata.{field}" for field in (
    "node_type", "game_id", "period", "game_clock", "navigation", "adjacency",
)]


def event_neighborhood(backend: Backend, node_id: str, metadata: dict) -> dict[str, dict]:
    """Return Event metadata in link order around the already fetched Event.

    The caller supplies the Event's node_id and metadata after checking its node type.
    """
    records = {node_id: metadata}
    paths = {"previous": [node_id], "next": [node_id]}
    visited = {node_id}
    for _ in range(HOPS):
        pending = {}
        for direction, path in paths.items():
            link = records[path[-1]]["navigation"][direction]
            if link is not None:
                target = link["node_id"]
                if target in visited:
                    raise RuntimeError(f"{target}: Event navigation repeats a node")
                visited.add(target)
                pending[direction] = target
        if not pending:
            break
        docs = fetch_nodes(backend, pending.values(), PROJECTION)
        for direction, target in pending.items():
            doc = docs[target]
            if not doc["found"]:
                raise RuntimeError(f"{target}: linked Event is missing")
            linked = doc["_source"]["metadata"]
            if linked.get("node_type") != "event":
                raise RuntimeError(f"{target}: linked node is not an Event")
            if linked["game_id"] != metadata["game_id"]:
                raise RuntimeError(f"{target}: linked Event belongs to a different game")
            records[target] = linked
            paths[direction].append(target)
    ordered = [*reversed(paths["previous"][1:]), node_id, *paths["next"][1:]]
    return {event_id: records[event_id] for event_id in ordered}
