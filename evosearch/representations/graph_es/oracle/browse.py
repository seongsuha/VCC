"""Browse an Event or Player and its game-scoped connections."""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from evosearch.representations.graph_es.oracle import prompts
from evosearch.representations.graph_es.oracle.soccer_relations import RELATIONS as SOCCER_RELATIONS
from evosearch.representations.graph_es.oracle.access import fetch_nodes
from evosearch.representations.graph_es.oracle.navigation import event_neighborhood
from evosearch.representations.graph_es.oracle.relations import RELATIONS
from evosearch.tools import search
from evosearch.tools.base import Tool, ToolError

#: The number of connected Events returned per Player page.
PAGE_SIZE = 100


class BrowseGraphTool(Tool):
    name = "browse_graph"
    description = """Browse Event and Player nodes within a game. Returns node metadata and compact
lists of connected nodes and their involvement relations, without captions.

For an Event, includes up to three previous and three next Events and the Player
connections for each. The requested Event is marked Requested. The previous and
next fields identify its immediate neighbors. For a Player, lists that player's
connected Events. Player node IDs appear in Event browse results.

Supported role relations:
- involved_in_shot: the shooter, including free throws and And One events.
- involved_in_assist_given: the player providing the assist.
- involved_in_assist_received: the player receiving the assist.
- involved_in_guarding: the player explicitly named by guarded by in a shot caption.
- involved_in_rebound: the player who rebounds.
- involved_in_steal: the player who steals.
- involved_in_turnover: the player who commits the turnover.
- involved_in_foul: the player named as the subject of a foul-related event,
  including 2 Point Foul events.
- involved_in_error: the player named as the subject of an Error leading to goal event.

Supported play-type relations:
- involved_in_transition: Transition.
- involved_in_isolation: Isolation.
- involved_in_post: Post.
- involved_in_cut: Cut.
- involved_in_screen_off: Screen off.
- involved_in_pick_and_roll: Pick'n'Roll.
- involved_in_pick_and_pop: Pick'n'pop.
- involved_in_pick_and_roll_without_ball: Pick-n-roll without a ball.
- involved_in_catch_and_shoot: Catch and shoot.
- involved_in_catch_and_drive: Catch and Drive.
- involved_in_handoff: Hand offs.
- involved_in_putback: Putbacks.

A play-type relation applies to the shooter and any explicitly named guarding
player in that shot caption. Assist relations apply to the separate assist Event.

Filter each Event-Player connection with relations.values and relations.match:
any matches at least one selected relation; all matches every selected relation
on that same connection. Omit relations to include all connections. Matching
connections retain all their relation labels. For Event browsing, the filter
selects Player connections; it does not remove the surrounding Events.

An Event neighborhood occupies one page; total counts the displayed Events.
For a Player, one page holds up to 100 matching Events. The reply includes page,
pages, total, previous_page and next_page. Request another page with the same
node_id and relation filters."""
    example = r'''Input:
{
  "node_id": "176182:event:141704956"
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 4,
  "previous_page": null,
  "next_page": null,
  "node_id": "176182:event:141704956",
  "node_type": "event",
  "metadata": {
    "game_id": "176182",
    "period": 1,
    "game_clock": "11:50"
  },
  "previous": null,
  "next": {
    "node_id": "176182:event:141672081",
    "period": 1,
    "game_clock": "11:50"
  },
  "results": "Event 176182:event:141704956 | Q1 11:50 | Requested\nNode ID             Node type  Relation                     Locator\n176182:player:7484  player     involved_in_assist_given     Fred VanVleet\n176182:player:7486  player     involved_in_assist_received  Pascal Siakam\n\nEvent 176182:event:141672081 | Q1 11:50\nNode ID             Node type  Relation                                   Locator\n176182:player:7480  player     involved_in_guarding, involved_in_handoff  Brandon Ingram\n176182:player:7486  player     involved_in_handoff, involved_in_shot      Pascal Siakam\n\nEvent 176182:event:141672085 | Q1 11:32\nNode ID             Node type  Relation          Locator\n176182:player:3830  player     involved_in_foul  Niccolo Melli\n\nEvent 176182:event:141704957 | Q1 11:32\nNode ID              Node type  Relation                     Locator\n176182:player:12504  player     involved_in_assist_given     Lonzo Ball\n176182:player:3830   player     involved_in_assist_received  Niccolo Melli"
}

Input:
{
  "node_id": "176182:player:3830",
  "relations": {
    "values": [
      "involved_in_shot",
      "involved_in_transition"
    ],
    "match": "any"
  }
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 5,
  "previous_page": null,
  "next_page": null,
  "node_id": "176182:player:3830",
  "node_type": "player",
  "metadata": {
    "game_id": "176182",
    "player_id": "3830",
    "player_name": "Niccolo Melli"
  },
  "results": "Node ID                 Node type  Relation                                      Locator\n176182:event:141672083  event      involved_in_shot                              Q1 11:32\n176182:event:141672087  event      involved_in_shot                              Q1 11:32\n176182:event:141672100  event      involved_in_shot, involved_in_transition      Q1 10:29\n176182:event:141672120  event      involved_in_shot, involved_in_transition      Q1 9:07\n176182:event:141686270  event      involved_in_guarding, involved_in_transition  Q3 8:02"
}

Input:
{
  "node_id": "176182:player:3830",
  "relations": {
    "values": [
      "involved_in_shot",
      "involved_in_transition"
    ],
    "match": "all"
  }
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 2,
  "previous_page": null,
  "next_page": null,
  "node_id": "176182:player:3830",
  "node_type": "player",
  "metadata": {
    "game_id": "176182",
    "player_id": "3830",
    "player_name": "Niccolo Melli"
  },
  "results": "Node ID                 Node type  Relation                                  Locator\n176182:event:141672100  event      involved_in_shot, involved_in_transition  Q1 10:29\n176182:event:141672120  event      involved_in_shot, involved_in_transition  Q1 9:07"
}'''

    parameters = [
        {"name": "node_id", "type": "string", "required": True,
         "description": "The Event or Player node ID to browse."},
        {"name": "relations", "type": "object", "required": False,
         "properties": {
             "values": {"type": "array", "items": {"type": "string", "enum": list(RELATIONS)}},
             "match": {"type": "string", "enum": ["any", "all"]},
         },
         "description": 'Filter Event-Player connections with {"values": [...], "match": "any"} '
                        'or {"values": [...], "match": "all"}. Both fields are required; '
                        'values must be non-empty. any matches at least one selected relation; '
                        'all matches every selected relation on the same connection. '
                        'Omit to include all connections. Does not filter previous/next Events.'},
        {"name": "page", "type": "integer", "required": False, "default": 1,
         "description": "Page number, starting at 1. Defaults to 1."},
    ]

    def _description(self) -> str:
        return prompts.BROWSE_DESCRIPTION if self.backend.sport == "soccer" else super()._description()

    def _example(self) -> str:
        return prompts.BROWSE_EXAMPLE if self.backend.sport == "soccer" else super()._example()

    def _relations(self) -> tuple[str, ...]:
        return SOCCER_RELATIONS if self.backend.sport == "soccer" else RELATIONS

    def _parameters(self) -> list[dict[str, Any]]:
        """Select the sport vocabulary without mutating another instance's schema."""
        parameters = super()._parameters()
        if self.backend.sport != "soccer":
            return parameters
        parameters = deepcopy(parameters)
        for parameter in parameters:
            if parameter["name"] == "relations":
                parameter["properties"]["values"]["items"]["enum"] = list(self._relations())
        return parameters

    def run(self, node_id: str, relations: dict | None = None, page: Any = 1) -> dict:
        if not isinstance(node_id, str) or not node_id.strip():
            raise ToolError("node_id must be a non-empty string.")
        selected, match = _relation_filter(relations, self._relations())
        number = search.page_number(page)
        doc = fetch_nodes(self.backend, [node_id], ["metadata"])[node_id]
        if not doc["found"]:
            raise ToolError(f"no such node_id: {json.dumps(node_id)}")
        data = doc.get("_source")
        if not isinstance(data, dict) or not isinstance(data.get("metadata"), dict):
            raise RuntimeError(f"{node_id}: graph record has no metadata")
        meta = data["metadata"]
        kind = meta.get("node_type")
        fields = {"event": ("game_id", "period", "game_clock"),
                  "player": ("game_id", "player_id", "player_name")}
        if kind not in fields:
            raise RuntimeError(f"{node_id}: graph record has an invalid node type")
        selected_fields = fields[kind]
        if self.backend.sport == "soccer":
            selected_fields = ("league", *selected_fields)
        shown = {field: meta[field] for field in selected_fields}
        if kind == "event":
            if number > 1:
                raise ToolError(f"there is no page {number}: this node has 1 page(s).")
            events = event_neighborhood(self.backend, node_id, meta)
            total, pages = len(events), 1
            results = _event_blocks(events, node_id, selected, match, sport=self.backend.sport)
        else:
            neighbors = _matching(meta["adjacency"]["neighbors"], selected, match)
            total = len(neighbors)
            pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
            if number > pages:
                raise ToolError(f"there is no page {number}: this node has {pages} page(s).")
            results = _table(neighbors[(number - 1) * PAGE_SIZE:number * PAGE_SIZE], sport=self.backend.sport)
        reply = {"page": number, "pages": pages, "total": total,
                 "previous_page": number - 1 if number > 1 else None,
                 "next_page": number + 1 if number < pages else None,
                 "node_id": node_id, "node_type": kind, "metadata": shown}
        if kind == "event":
            reply["previous"] = meta["navigation"]["previous"]
            reply["next"] = meta["navigation"]["next"]
        reply["results"] = results
        return reply


def _relation_filter(relations: dict | None, supported: tuple[str, ...]) -> tuple[set[str], str]:
    """Validate and normalize the optional connection filter."""
    if relations is None:
        return set(), "any"
    if not isinstance(relations, dict) or set(relations) != {"values", "match"}:
        raise ToolError('relations is {"values": [...], "match": "any"} or "all"')
    match = relations["match"]
    if match not in ("any", "all"):
        raise ToolError(f'relations.match is "any" or "all", not {match!r}')
    values = relations["values"]
    if not isinstance(values, list) or not values or any(not isinstance(v, str) for v in values):
        raise ToolError("relations.values is a non-empty list of supported involvement relations")
    unsupported = [value for value in values if value not in supported]
    if unsupported:
        raise ToolError(f"unsupported involvement relation(s): {unsupported!r}")
    return set(values), match


def _matching(neighbors: list[dict], selected: set[str], match: str) -> list[dict]:
    """Select connections without changing their labels or order."""
    if not selected:
        return neighbors
    predicate = selected.intersection if match == "any" else selected.issubset
    return [neighbor for neighbor in neighbors if predicate(neighbor["relations"])]


def _event_blocks(events: dict[str, dict], requested: str, selected: set[str], match: str,
                  *, sport: str) -> str:
    """Format each Event and its matching Player connections."""
    blocks = []
    for node_id, meta in events.items():
        heading = f"Event {node_id} | {_clock(meta['period'], meta['game_clock'], sport=sport)}"
        if node_id == requested:
            heading += " | Requested"
        neighbors = _matching(meta["adjacency"]["neighbors"], selected, match)
        table = _table(neighbors, sport=sport) if neighbors else "No matching player connections."
        blocks.append(f"{heading}\n{table}")
    return "\n\n".join(blocks)


def _table(neighbors: list[dict], *, sport: str) -> str:
    """Format compact node locators and relation names."""
    rows = [("Node ID", "Node type", "Relation", "Locator")]
    for neighbor in neighbors:
        kind = neighbor["node_type"]
        locator = (neighbor["player_name"] if kind == "player"
                   else _clock(neighbor["period"], neighbor["game_clock"], sport=sport))
        rows.append((neighbor["node_id"], kind, ", ".join(neighbor["relations"]), locator))
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    return "\n".join("  ".join([*(value.ljust(widths[i]) for i, value in enumerate(row[:3])),
                                row[3]]) for row in rows)


def _clock(period: int, value: str, *, sport: str) -> str:
    """Format an Event locator using the selected sport's period labels."""
    return f"{period}H {value}" if sport == "soccer" else f"Q{period} {value}"
