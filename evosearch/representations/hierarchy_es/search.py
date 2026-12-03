"""search_segments — hybrid retrieval over canonical Segment evidence."""

from __future__ import annotations

import json
from typing import Any

from evosearch.corpus import SOCCER_LEAGUES
from evosearch.representations.hierarchy_es import clock as game_clock
from evosearch.representations.hierarchy_es.access import project_metadata
from evosearch.representations.hierarchy_es.prompts import SOCCER_DEFAULT_SEARCH_EXAMPLE
from evosearch.representations.hierarchy_es.prompts import (DEFAULT_SEARCH_EXAMPLE,
                                                           SOCCER_SEARCH_EXAMPLE)
from evosearch.tools import search
from evosearch.tools.base import Tool, ToolError

__all__ = ["SearchSegmentsTool"]

#: How deeply each ranked branch is retrieved before reciprocal-rank fusion.
DEPTH = search.MAX_CANDIDATES

#: Total filter-only order over canonical Segment placement.
FILTER_ORDER = [
    {"metadata.date": "asc"},
    {"metadata.game_id.keyword": "asc"},
    {"metadata.period": "asc"},
    {"metadata.segment_ordinal": "asc"},
    {"metadata.node_id": "asc"},
]

#: The exact team-name field carried by every Segment.
TEAMS_FIELD = "metadata.teams.keyword"


class SearchSegmentsTool(Tool):
    name = "search_segments"
    description = (
        "Search over the video event captions within Segments, by meaning and by word. Each "
        "Segment covers a fixed game-clock interval.\n"
        "Returns segment ids and metadata, not what is in them — read_segment returns a Segment's "
        "video event captions.\n"
        + search.PAGING_NOTE + "\n"
        "Filters may be used with or without a query; a query with no filters searches everything."
    )
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "What to look for in the video event captions within Segments. May be "
                        "empty if you are only filtering."},
        {"name": "game_ids", "type": "array", "items": {"type": "string"},
         "required": False,
         "description": "Restrict to particular games by exact game_id."},
        {"name": "segment_ids", "type": "array", "items": {"type": "string"},
         "required": False,
         "description": "Restrict to particular Segments by exact segment_id."},
        {"name": "teams", "type": "object", "required": False,
         "properties": {"values": {"type": "array", "items": {"type": "string"}},
                        "match": {"type": "string", "enum": list(search.TEAM_MATCHES)}},
         "description": "The teams of the game a Segment is from, using the exact names returned "
                        'by the corpus. {"values": [...], "match": "any"} matches games involving '
                        'any listed team; {"values": [...], "match": "all"} matches games '
                        "involving every listed team."},
        {"name": "period", "type": "integer", "required": False,
         "description": "The numbered period of the game. Periods 1–4 are the four regulation "
                        "quarters and periods 5 and above are overtime periods. Required with "
                        "game_clock because game_clock is interpreted within a period."},
        {"name": "season", "type": "string", "required": False,
         "description": 'A season as the corpus writes it: {seasons}.'},
        {"name": "date", "type": "string", "required": False,
         "description": 'The date the game was played: "2019-11-07", or a range '
                        '"2019-11-07..2019-12-11". Open-ended either side: "2019-11-07.." or '
                        '"..2019-12-11".'},
        {"name": "game_clock", "type": "string", "required": False,
         "description": 'A moment or span of the game clock, e.g. "3:42" or "3:58-3:22", '
                        "written as minutes:seconds REMAINING in the selected period. Needs period. "
                        "Segments whose game-clock intervals overlap the requested time are "
                        "returned."},
        search.PAGE_PARAMETER,
    ]
    example = """Input:
{"query": "rebound followed by a putback", "game_ids": ["203231"], "period": 3,
 "game_clock": "0:01"}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 1,
  "results": [
    {
      "segment_id": "203231#p3#s4",
      "score": 0.8123,
      "metadata": {
        "season": "19-20",
        "date": "2019-10-24",
        "game_id": "203231",
        "teams": ["Houston Rockets", "Milwaukee Bucks"],
        "period": 3,
        "game_clock": {"start": "3:00", "end": "0:00"},
        "n_events": 3
      }
    }
  ]
}
"""

    FILTER_KEYS = ("game_ids", "segment_ids", "period", "season", "date", "game_clock")
    TOP_K = search.VIDEO_TOP_K
    DESCRIBED_SETTINGS = ("top_k",)

    def _example(self) -> str:
        if self.backend.sport == "soccer" and self.backend.video_mode == "default":
            return SOCCER_DEFAULT_SEARCH_EXAMPLE
        if self.backend.sport == "basketball" and self.backend.video_mode == "default":
            return DEFAULT_SEARCH_EXAMPLE
        return SOCCER_SEARCH_EXAMPLE if self.backend.sport == "soccer" else super()._example()

    def _parameters(self) -> list[dict[str, Any]]:
        """Return the search parameters for the attached sport without changing class schemas."""
        parameters = super()._parameters()
        if self.backend.sport != "soccer":
            return parameters
        descriptions = {
            "period": "The half of the match: 1 for the first half, 2 for the second half. "
                      "Required with game_clock.",
            "game_clock": 'A moment or span of the game clock, e.g. "47:30" or "90:00-95:00", '
                          "written as minutes:seconds on the match clock. The second half starts "
                          "at 45:00, and the clock continues during added time. Needs period. "
                          "Segments whose game-clock intervals overlap the requested time are "
                          "returned. Both endpoints of a requested range are included.",
            "date": 'The date the game was played: "2021-08-14", or a range '
                    '"2021-08-14..2021-08-29". Open-ended either side: "2021-08-14.." or '
                    '"..2021-08-29".',
        }
        parameters = [{**p, "description": descriptions[p["name"]]}
                      if p["name"] in descriptions else p for p in parameters]
        parameters.insert(3, {
            "name": "league", "type": "string", "required": False,
            "description": "The league of the game: "
                           + " or ".join(f'"{league}"' for league in SOCCER_LEAGUES) + ".",
        })
        return parameters

    def run(self, query: str = "", page: Any = 1, teams: Any = None, **kwargs: Any) -> Any:
        if not isinstance(query, str):
            raise ToolError("query must be a string.")
        top_k = self.settings.get("top_k", self.TOP_K)
        keys = self.FILTER_KEYS + (("league",) if self.backend.sport == "soccer" else ())
        requested = {key: value for key, value in kwargs.items()
                     if key in keys and value not in (None, [])}
        unknown = set(kwargs) - set(keys)

        ordinary = {key: value for key, value in requested.items()
                    if key not in {"segment_ids", "game_clock", "league"}}
        filters, ignored, _ = search.build_filters(ordinary)
        league = requested.get("league")
        if league not in (None, ""):
            filters.append({"term": {"metadata.league": league}})
        filters += search.team_clauses(teams, self.backend.resolve, TEAMS_FIELD)
        segment_ids = requested.get("segment_ids")
        if segment_ids not in (None, ""):
            if not isinstance(segment_ids, list) or not all(
                    isinstance(segment_id, str) and segment_id for segment_id in segment_ids):
                raise ToolError("segment_ids must be a non-empty array of strings.")
            filters.append({"ids": {"values": segment_ids}})
        clock = requested.get("game_clock")
        if isinstance(clock, str) and clock.strip():
            period = requested.get("period")
            if period in (None, ""):
                ignored.append("game_clock (needs a period — the same time span can refer to "
                               "different moments in different periods)")
            else:
                clause = _clock_clauses(clock.strip(), period, sport=self.backend.sport)
                if clause is None:
                    ignored.append(
                        f"game_clock ({clock!r} is not a time or a span of times as "
                        'minutes:seconds, e.g. "3:58-3:22" or "3:42")'
                    )
                else:
                    filters += clause
        elif clock not in (None, ""):
            ignored.append(f"game_clock ({clock!r} is not a time or a span of times as "
                           'minutes:seconds, e.g. "3:58-3:22" or "3:42")')
        if unknown:
            ignored.append(f"unknown parameters {sorted(unknown)}")

        user_filters = list(filters)
        if not query and not user_filters:
            raise ToolError("give a query, a filter, or both." + search.set_aside(ignored))
        if self.backend.client is None:
            raise ToolError("no index is attached — attach() has not run, or it failed")
        filters.append({"term": {"metadata.node_type": "segment"}})
        index = self.backend.index("hierarchy")

        if query:
            window, rows = self._ranked(index, query, filters, page, top_k)
        else:
            window, rows = self._filtered(index, filters, page, top_k)
        if ignored:
            return window.reply(rows, warning="; ".join(ignored))
        if not rows:
            return window.reply(
                rows, note="No Segments matched. Adjust the scope or check the spelling."
            )
        return window.reply(rows)

    def _ranked(self, index: str, query: str, filters: list[dict], page: Any,
                top_k: int) -> tuple[search.Page, list[dict]]:
        """Return one page of the session's fixed fused Segment ranking."""
        if self.backend.embed_query is None:
            raise ToolError("this representation cannot embed a query, so only filters work here")
        number = search.page_number(page)
        key = (index, query, json.dumps(filters, sort_keys=True))
        ranking = self.backend.ranking(
            key, number, lambda: self._rank(index, query, filters), hold=search.HELD_RANKINGS,
        )
        window = search.Page(number=number, size=top_k, total=len(ranking), reach=DEPTH)
        if window.first >= max(len(ranking), 1) and number > 1:
            raise ToolError(f"there is no page {number}: this search serves {window.count} "
                            f"page(s) of {top_k}.")
        return window, self._rows(index, window.rows(ranking))

    def _rank(self, index: str, query: str, filters: list[dict]) -> list[tuple[str, float]]:
        """Retrieve semantic and lexical Segment IDs and fuse them once."""
        vector = self.backend.embed_query(query)
        rankings = {
            "semantic": [hit["_id"] for hit in self._search(
                index, search.semantic_ids_body(vector, DEPTH, filters))],
            "lexical": [hit["_id"] for hit in self._search(
                index, search.lexical_ids_body(query, DEPTH, filters))],
        }
        return search.fused_order(rankings, DEPTH)

    def _filtered(self, index: str, filters: list[dict], page: Any,
                  top_k: int) -> tuple[search.Page, list[dict]]:
        """Return one deterministic page of every Segment matching the filters."""
        matching = search.matching(self.backend.client, index, filters)
        window = search.page_asked_for(page, top_k, matching, over_fetch=1, ranked=False)
        body = {"query": {"bool": {"filter": filters}}, "sort": FILTER_ORDER,
                "from": window.first, "size": top_k, "_source": ["metadata"]}
        hits = self._search(index, body)
        rows = []
        for hit in hits:
            source = hit.get("_source")
            if not isinstance(source, dict) or not isinstance(source.get("metadata"), dict):
                raise RuntimeError(f"filtered Segment {hit.get('_id')!r} has no metadata")
            rows.append(self._row(hit["_id"], None, source["metadata"]))
        return window, rows

    def _rows(self, index: str, chosen: list[tuple[str, float]]) -> list[dict]:
        """Fetch and project one page of ranked Segment IDs."""
        if not chosen:
            return []
        fetched = self.backend.client.mget(
            index=index, ids=[segment_id for segment_id, _ in chosen], _source=["metadata"],
        )
        found = {}
        for doc in fetched.get("docs", []):
            if "error" in doc:
                raise RuntimeError(doc["error"])
            if not doc.get("found"):
                continue
            source = doc.get("_source")
            if not isinstance(source, dict) or not isinstance(source.get("metadata"), dict):
                raise RuntimeError(f"ranked Segment {doc.get('_id')!r} has no metadata")
            if doc.get("_id") in found:
                raise RuntimeError(f"ranked Segment {doc.get('_id')!r} was returned more than once")
            found[doc["_id"]] = source["metadata"]
        absent = [segment_id for segment_id, _ in chosen if segment_id not in found]
        if absent:
            raise RuntimeError(f"the Segment ranking contains missing IDs {absent}")
        return [self._row(segment_id, round(score, 4), found[segment_id])
                for segment_id, score in chosen]

    def _row(self, segment_id: str, score: float | None, metadata: dict) -> dict:
        """Return one locator-only Segment result."""
        return {"segment_id": segment_id, "score": score,
                "metadata": project_metadata(segment_id, metadata, sport=self.backend.sport,
                                             video_mode=self.backend.video_mode)}

    def _search(self, index: str, body: dict) -> list[dict]:
        return self.backend.client.search(index=index, body=body).get("hits", {}).get("hits", [])


def _clock_clauses(value: str, period: Any, *, sport: str) -> list[dict] | None:
    """Return inclusive query-overlap clauses in the selected sport's elapsed coordinate."""
    start, dash, end = value.partition("-")
    try:
        if dash:
            first = game_clock.elapsed_seconds(start.strip(), period, sport=sport)
            second = game_clock.elapsed_seconds(end.strip(), period, sport=sport)
            low, high = min(first, second), max(first, second)
        else:
            low = high = game_clock.elapsed_seconds(value, period, sport=sport)
    except ValueError:
        return None
    return [
        {"range": {"metadata.clock_elapsed_start": {"lte": high}}},
        {"range": {"metadata.clock_elapsed_stop": {"gt": low}}},
    ]
