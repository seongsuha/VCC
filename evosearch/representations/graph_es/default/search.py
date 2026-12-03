"""Hybrid search over canonical Event captions."""

from __future__ import annotations

import json
from typing import Any

from evosearch.corpus import SOCCER_LEAGUES
from evosearch.tools import search
from evosearch.tools.base import Tool, ToolError
from . import clock as game_clock
from . import soccer_prompts
from .access import EVENT_METADATA, fetch_nodes, metadata_fields, project_event_metadata

#: The deepest ranked and filter-only Event search.
DEPTH = search.MAX_CANDIDATES

#: Filter-only results follow game and original Event order.
FILTER_ORDER = [{"metadata.date": "asc"}, {"metadata.game_id.keyword": "asc"},
                {"metadata.position": "asc"}]

#: The metadata fields needed to return an Event locator.
PROJECTION = ["metadata.node_type", *(f"metadata.{field}" for field in EVENT_METADATA)]


class SearchEventsTool(Tool):
    name = "search_events"
    description = r'''Search over video event captions, by meaning and by word.
Returns event ids and metadata, not what is in them — read_event returns an Event's
video event caption.
One page holds 100 results. The reply is
{"page": 1, "pages": 3, "total": 227, "results": [...]} — send the same search again
with "page": 2 for the next 100, and so on. Pages do not overlap.
Filters may be used with or without a query; a query with no filters searches everything.'''
    TOP_K = 100
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "What to look for in the video event captions. May be empty if you are only filtering."},
        {"name": "game_ids", "type": "array", "items": {"type": "string"}, "required": False,
         "description": "Restrict to particular games by exact game_id."},
        {"name": "event_ids", "type": "array", "items": {"type": "string"}, "required": False,
         "description": "Restrict to particular Events by exact event_id."},
        {"name": "teams", "type": "object", "required": False,
         "properties": {"values": {"type": "array", "items": {"type": "string"}},
                        "match": {"type": "string", "enum": list(search.TEAM_MATCHES)}},
         "description": 'The teams of the game an Event is from, using the exact names returned by the corpus. '
                        '{"values": [...], "match": "any"} matches games involving any listed team; '
                        '{"values": [...], "match": "all"} matches games involving every listed team.'},
        {"name": "period", "type": "integer", "required": False,
         "description": "The numbered period of the game. Periods 1–4 are the four regulation "
                        "quarters and periods 5 and above are overtime periods. Required with "
                        "game_clock because game_clock is interpreted within a period."},
        {"name": "season", "type": "string", "required": False,
         "description": "A season as the corpus writes it: {seasons}."},
        {"name": "date", "type": "string", "required": False,
         "description": 'The date the game was played: "2019-11-07", or a range '
                        '"2019-11-07..2019-12-11". Open-ended either side: "2019-11-07.." or '
                        '"..2019-12-11".'},
        {"name": "game_clock", "type": "string", "required": False,
         "description": 'A moment or span of the game clock, e.g. "3:42" or "3:58-3:22", '
                        "written as minutes:seconds REMAINING in the selected period. Needs period. "
                        "Events whose source game-clock range overlaps the requested moment or span, "
                        "including both endpoints, are returned."},
        search.PAGE_PARAMETER,
    ]
    example = r'''Input:
{
  "query": "",
  "event_ids": [
    "176182:event:176182_94#a1"
  ],
  "page": 1
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 1,
  "results": [
    {
      "event_id": "176182:event:176182_94#a1",
      "score": null,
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
      }
    }
  ]
}'''
    FILTER_KEYS = ("game_ids", "event_ids", "period", "season", "date", "game_clock")

    def _example(self) -> str:
        return soccer_prompts.example("search") if self.backend.sport == "soccer" else super()._example()

    def _parameters(self) -> list[dict[str, Any]]:
        """Describe the attached sport without mutating the class schema."""
        parameters = super()._parameters()
        if self.backend.sport != "soccer":
            return parameters
        parameters = [{**parameter, **soccer_prompts.SEARCH_PARAMETERS.get(parameter["name"], {})}
                      for parameter in parameters]
        parameters.insert(3, {"name": "league", "type": "string", "required": False,
                              "enum": list(SOCCER_LEAGUES),
                              "description": "Restrict to the named league: "
                                             + " or ".join(SOCCER_LEAGUES) + "."})
        return parameters

    def _projection(self) -> list[str]:
        if self.backend.sport == "basketball":
            return PROJECTION
        return ["metadata.node_type", *(f"metadata.{field}"
                                       for field in metadata_fields(self.backend.sport))]

    def run(self, query: str = "", page: Any = 1, teams: Any = None, **kwargs: Any) -> dict:
        if not isinstance(query, str):
            raise ToolError("query must be a string.")
        keys = self.FILTER_KEYS + (("league",) if self.backend.sport == "soccer" else ())
        requested = {key: value for key, value in kwargs.items()
                     if key in keys and value not in (None, [])}
        ordinary = {key: value for key, value in requested.items()
                    if key not in {"event_ids", "game_clock", "league"}}
        if self.backend.sport == "soccer" and ordinary.get("period") not in (None, ""):
            try:
                game_clock.validate_period(ordinary["period"], sport=self.backend.sport)
            except ValueError as failure:
                raise ToolError(str(failure)) from failure
        filters, ignored, _ = search.build_filters(ordinary)
        if requested.get("league") not in (None, ""):
            league = requested["league"]
            if league not in SOCCER_LEAGUES:
                raise ToolError("league must be " + " or ".join(SOCCER_LEAGUES) + ".")
            filters.append({"term": {"metadata.league": league}})
        filters += search.team_clauses(teams, self.backend.resolve, "metadata.teams.keyword")
        ids = requested.get("event_ids")
        if ids not in (None, ""):
            if not isinstance(ids, list):
                raise ToolError("event_ids must be an array.")
            if not all(isinstance(value, str) and value for value in ids):
                raise ToolError("event_ids must contain non-empty strings.")
            filters.append({"ids": {"values": ids}})
        clock = requested.get("game_clock")
        if clock not in (None, ""):
            if not requested.get("period"):
                if self.backend.sport == "soccer":
                    raise ToolError("game_clock needs period: 1 or 2.")
                ignored.append("game_clock (needs a period — the same time span can refer to "
                               "different moments in different periods)")
            else:
                clause = self._clock_filter(clock, requested["period"])
                if clause is None:
                    ignored.append(f"game_clock ({clock!r} is not a time or a span of times as "
                                   'minutes:seconds, e.g. "3:58-3:22" or "3:42")')
                else:
                    filters.append(clause)
        unknown = set(kwargs) - set(keys)
        if unknown:
            ignored.append(f"unknown parameters {sorted(unknown)}")
        if not query and not filters:
            raise ToolError("give a query, a filter, or both." + search.set_aside(ignored))
        if self.backend.client is None:
            raise ToolError("no index is attached — attach() has not run, or it failed")
        filters.append({"term": {"metadata.node_type": "event"}})
        index = self.backend.index("graph")
        if query:
            window, rows = self._ranked(index, query, filters, page)
        else:
            window, rows = self._filtered(index, filters, page)
        note = "No Events matched. Adjust the scope or check the spelling." if not rows else ""
        if ignored:
            return window.reply(rows, note=note, warning="; ".join(ignored))
        return window.reply(rows, note=note)

    def _ranked(self, index: str, query: str, filters: list[dict], page: Any) -> tuple:
        if self.backend.embed_query is None:
            raise ToolError("this representation cannot embed a query, so only filters work here")
        number = search.page_number(page)
        key = (index, query, json.dumps(filters, sort_keys=True))
        ranking = self.backend.ranking(key, number, lambda: self._rank(index, query, filters),
                                       hold=search.HELD_RANKINGS)
        window = search.Page(number=number, size=self.TOP_K, total=len(ranking), reach=DEPTH)
        if window.first >= max(len(ranking), 1) and number > 1:
            raise ToolError(f"there is no page {number}: this search serves {window.count} "
                            f"page(s) of {self.TOP_K}.")
        chosen = window.rows(ranking)
        docs = fetch_nodes(self.backend, [node_id for node_id, _ in chosen], self._projection())
        rows = []
        for node_id, score in chosen:
            doc = docs[node_id]
            if not doc["found"]:
                raise RuntimeError(f"the Event ranking contains missing ID {node_id!r}")
            metadata = doc["_source"]["metadata"]
            rows.append(self._row(node_id, round(score, 4), metadata))
        return window, rows

    def _rank(self, index: str, query: str, filters: list[dict]) -> list[tuple[str, float]]:
        vector = self.backend.embed_query(query)
        rankings = {
            "semantic": [hit["_id"] for hit in self._search(
                index, search.semantic_ids_body(vector, DEPTH, filters))],
            "lexical": [hit["_id"] for hit in self._search(
                index, search.lexical_ids_body(query, DEPTH, filters))],
        }
        return search.fused_order(rankings, DEPTH)

    def _filtered(self, index: str, filters: list[dict], page: Any) -> tuple:
        total = search.matching(self.backend.client, index, filters)
        window = search.page_asked_for(page, self.TOP_K, total, over_fetch=1, ranked=False)
        body = {"query": {"bool": {"filter": filters}}, "sort": FILTER_ORDER,
                "from": window.first, "size": self.TOP_K, "_source": self._projection()}
        hits = self._search(index, body)
        return window, [self._row(hit["_id"], None, hit["_source"]["metadata"]) for hit in hits]

    def _row(self, event_id: str, score: float | None, metadata: dict) -> dict:
        return {"event_id": event_id, "score": score,
                "metadata": project_event_metadata(event_id, metadata, sport=self.backend.sport)}

    def _clock_filter(self, value: Any, period: int) -> dict | None:
        """Match the source interval in the attached sport's clock convention."""
        if self.backend.sport == "basketball":
            return _clock_clause(value)
        try:
            low, high = game_clock.query_interval(value, period=period, sport=self.backend.sport)
        except ValueError as failure:
            raise ToolError(str(failure)) from failure
        return {"bool": {"filter": [
            {"range": {"metadata.time_elapsed_min": {"lte": high}}},
            {"range": {"metadata.time_elapsed_max": {"gte": low}}},
        ]}}

    def _search(self, index: str, body: dict) -> list[dict]:
        return self.backend.client.search(index=index, body=body).get("hits", {}).get("hits", [])


def _clock_clause(value: Any) -> dict | None:
    """Match inclusive overlap with an Event's original source clock interval."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    span = search._span(value, search._parse_mmss)
    if span is None:
        moment = search._parse_mmss(value)
        if moment is None or moment < 0:
            return None
        span = (moment, moment)
    low, high = span
    return {"bool": {"filter": [
        {"range": {"metadata.time_remaining_min": {"lte": high}}},
        {"range": {"metadata.time_remaining_max": {"gte": low}}},
    ]}}
