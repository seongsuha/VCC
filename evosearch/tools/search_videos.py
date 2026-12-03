"""search_videos — find the clip a moment happened in.

Each game is cut into a few hundred short clips, and each clip carries text: its recorded event
captions in an Oracle corpus, one caption generated from its frames in a Default one. This tool
searches that text the way `search_documents` searches documents — by meaning and by word, fused —
and is the same tool in both modes; the index it reads decides which text that is.

A result is a clip locator, never the clip's text. What is in a clip is read with `read_video` or
asked about with `video_qa`.

**A ranked search is one fixed list.** The first time a query and its filters are asked for, the
clips matching by meaning and by word are each taken to a fixed depth, fused into one ordered list,
and held for the rest of the search session. Every page is a slice of that list, so the next page
never reorders the ones before it. A search with filters and no query has no ranking at all and is
read in a fixed order of date, game, period and position in the video, so any page can be asked
for directly.
"""

from __future__ import annotations

import json
from typing import Any

from evosearch.tools import search
from evosearch.tools.base import Tool, ToolError

#: How deep a ranked search reaches into each of its two rankings, and so the most clips one search
#: can return. The cluster refuses a deeper vector search than this.
DEPTH = search.MAX_CANDIDATES

#: The order a filter-only search is read in: chronological, then by game, period and position in the
#: video. Every field is exact and the last is unique, so the order is total and the same on every
#: call.
FILTER_ORDER = [{"metadata.date": "asc"}, {"metadata.game_id.keyword": "asc"},
                {"metadata.period": "asc"}, {"metadata.video_window_start": "asc"},
                {"metadata.clip_id.keyword": "asc"}]

#: Where a team filter reads a clip's teams: the two teams of its game.
TEAMS_FIELD = "metadata.game_teams.keyword"


class SearchVideosTool(Tool):
    name = "search_videos"
    description = (
        "Search over the video clips' event captions, by meaning and by word. Each clip covers "
        "a short stretch of play.\n"
        "Returns clip ids and metadata, not what is in them — read_video returns a clip's event "
        "captions, and video_qa answers a question about the clips this finds.\n"
        + search.PAGING_NOTE + "\n"
        "Filters may be used with or without a query; a query with no filters searches everything."
    )
    #: One worked example for each sport whose video corpus this tool supports.
    examples = {
        "basketball": """Input:
{"query": "step-back three from the corner", "game_ids": ["937750"], "period": 4,
 "game_clock": "4:00-0:00"}

Output:
{
  "page": 1, "pages": 1, "total": 34,
  "results": [
    {
      "clip_id": "937750_243",
      "score": 0.8123,
      "metadata": {
        "game_id": "937750",
        "season": "21-22",
        "date": "2022-04-21",
        "period": 4,
        "teams": ["Denver Nuggets", "Golden State Warriors"],
        "video_window_start": 1565.8,
        "video_window_end": 1575.8,
        "time_remaining_max": 218,
        "time_remaining_min": 202
      }
    }
  ]
}
""",
        "soccer": """Input:
{"query": "", "game_ids": ["5235001"], "period": 1,
 "game_clock": "45:00-44:56"}

Output:
{
  "page": 1, "pages": 1, "total": 1,
  "results": [
    {
      "clip_id": "5235001_0",
      "score": null,
      "metadata": {
        "game_id": "5235001",
        "season": "21-22",
        "date": "2021-12-29",
        "period": 1,
        "teams": ["Brentford", "Manchester City"],
        "video_window_start": 0.0,
        "video_window_end": 10.601065,
        "time_remaining_max": 2700,
        "time_remaining_min": 2691
      }
    }
  ]
}
""",
    }
    examples["hockey"] = """Input:
{"query": "", "clip_ids": ["228112_0"]}

Output:
{
  "page": 1, "pages": 1, "total": 1,
  "results": [
    {
      "clip_id": "228112_0", "score": null,
      "metadata": {
        "game_id": "228112", "season": "19-20", "date": "2019-10-02",
        "period": 1, "teams": ["Ottawa Senators", "Toronto Maple Leafs"],
        "video_window_start": 22.458, "video_window_end": 32.458,
        "time_remaining_max": 1200, "time_remaining_min": 1195
      }
    }
  ]
}
"""
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "What to look for in the clip captions. May be empty if you are only "
                        "filtering."},
        {"name": "game_ids", "type": "array", "items": {"type": "string"}, "required": False,
         "description": "Restrict to particular games by exact game_id."},
        {"name": "clip_ids", "type": "array", "items": {"type": "string"}, "required": False,
         "description": "Restrict to particular clips by exact clip_id. Use clip_id values returned "
                        "by search_videos."},
        {"name": "teams", "type": "object", "required": False,
         "properties": {"values": {"type": "array", "items": {"type": "string"}},
                        "match": {"type": "string", "enum": list(search.TEAM_MATCHES)}},
         "description": "The teams of the game a clip is from, using the exact names returned by "
                        'the corpus. {"values": [...], "match": "any"} matches games involving '
                        'any listed team; {"values": [...], "match": "all"} matches games '
                        "involving every listed team."},
        {"name": "period", "type": "integer", "required": False,
         "description": "The numbered segment of the game. In Basketball, periods 1–4 are the "
                        "four regulation quarters and periods 5 and above are overtime periods. "
                        "In Soccer, period 1 is the first half and period 2 is the second half. In "
                        "Hockey, periods 1–3 are the three periods. Required with video_time or "
                        "game_clock because those times are interpreted within a period."},
        {"name": "season", "type": "string", "required": False,
         "description": 'A season as the corpus writes it: {seasons}.'},
        {"name": "date", "type": "string", "required": False,
         "description": 'The date the game was played: "2019-11-07", or a range '
                        '"2019-11-07..2019-12-11". Open-ended either side: "2019-11-07.." or '
                        '"..2019-12-11".'},
        {"name": "video_time", "type": "string", "required": False,
         "description": 'A span of the source video in seconds, e.g. "100.5-120.0". These are '
                        'VIDEO TIMESTAMPS, not the game clock. Needs period. Clips whose video '
                        'windows overlap the span are returned.'},
        {"name": "game_clock", "type": "string", "required": False,
         "description": 'A moment or span of the game clock, e.g. "3:42" or "3:58-3:22", '
                        'written as minutes:seconds REMAINING in the selected period. The period '
                        'may be a basketball quarter, hockey period, or soccer half. Needs period. '
                        'The clock window is an estimate, so use a wider span than the exact moment '
                        'you need. Clips whose clock windows overlap or touch the requested time '
                        'are returned.'},
        search.PAGE_PARAMETER,
    ]

    #: Anything not named here is dropped before `build_filters` sees it, so a parameter declared
    #: above and missing from this tuple is advertised to the model and silently ignored. `teams` is
    #: built by `search.team_clauses` rather than there, because it matches by `any` or `all`.
    FILTER_KEYS = ("game_ids", "clip_ids", "period", "season", "date", "video_time", "game_clock")

    TOP_K = search.VIDEO_TOP_K
    DESCRIBED_SETTINGS = ("top_k",)

    def _example(self) -> str:
        """The worked example for the attached corpus's sport."""
        sport = self.backend.sport
        if sport not in self.examples:
            raise ValueError(f"{self.name} has no example for sport {sport!r}; it has "
                             f"{sorted(self.examples)}")
        return self.examples[sport]

    def run(self, query: str = "", page: Any = 1, teams: Any = None, **kwargs: Any) -> Any:
        top_k = self.settings.get("top_k", search.VIDEO_TOP_K)

        requested = {k: v for k, v in kwargs.items() if k in self.FILTER_KEYS and v not in (None, [])}
        unknown = set(kwargs) - set(self.FILTER_KEYS)
        # No filter here takes a name to resolve; teams are resolved, strictly, below.
        filters, ignored, _ = search.build_filters(requested)
        filters += search.team_clauses(teams, self.backend.resolve, TEAMS_FIELD)
        # A parameter this tool does not know would otherwise be dropped in silence, and the
        # narrowed search would read as a normal result.
        if unknown:
            ignored.append(f"unknown parameters {sorted(unknown)}")

        if not query and not filters:
            raise ToolError("give a query, a filter, or both." + search.set_aside(ignored))
        if self.backend.client is None:
            raise ToolError("no index is attached — attach() has not run, or it failed")
        index = self.backend.index("video")

        if query:
            window, rows = self._ranked(index, query, filters, page, top_k)
        else:
            window, rows = self._filtered(index, filters, page, top_k)

        if ignored:
            return window.reply(rows, warning="; ".join(ignored))
        if not rows:
            return window.reply(rows, note=self._nothing_found(requested, teams))
        return window.reply(rows)

    # ── the two kinds of search ───────────────────────────────────────────────

    def _ranked(self, index: str, query: str, filters: list[dict], page: Any,
                top_k: int) -> tuple[search.Page, list[dict]]:
        """A page of the session's one fused ranking for this query and these filters."""
        if self.backend.embed_query is None:
            raise ToolError("this representation cannot embed a query, so only filters work here")
        number = search.page_number(page)
        key = (index, query, json.dumps(filters, sort_keys=True))
        ranking = self.backend.ranking(key, number, lambda: self._rank(index, query, filters),
                                       hold=search.HELD_RANKINGS)
        window = search.Page(number=number, size=top_k, total=len(ranking), reach=DEPTH)
        if window.first >= max(len(ranking), 1) and number > 1:
            raise ToolError(f"there is no page {number}: this search serves {window.count} "
                            f"page(s) of {top_k}.")
        chosen = window.rows(ranking)
        return window, self._rows(index, chosen)

    def _rank(self, index: str, query: str, filters: list[dict]) -> list[tuple[str, float]]:
        """Both rankings to `DEPTH`, fused once."""
        vector = self.backend.embed_query(query)
        rankings = {
            "semantic": [h["_id"] for h in self._search(
                index, search.semantic_ids_body(vector, DEPTH, filters))],
            "lexical": [h["_id"] for h in self._search(
                index, search.lexical_ids_body(query, DEPTH, filters))],
        }
        return search.fused_order(rankings, DEPTH)

    def _filtered(self, index: str, filters: list[dict], page: Any,
                  top_k: int) -> tuple[search.Page, list[dict]]:
        """A page of everything the filters match, in `FILTER_ORDER`. No score: nothing ranks."""
        matching = search.matching(self.backend.client, index, filters)
        window = search.page_asked_for(page, top_k, matching, over_fetch=1, ranked=False)
        body = {"query": {"bool": {"filter": filters}}, "sort": FILTER_ORDER,
                "from": window.first, "size": top_k, "_source": ["metadata"]}
        hits = self._search(index, body)
        return window, [self._row(h["_id"], None, h["_source"]["metadata"]) for h in hits]

    # ── presenting ────────────────────────────────────────────────────────────

    def _rows(self, index: str, chosen: list[tuple[str, float]]) -> list[dict]:
        """The rows for one page of a ranking, their metadata fetched in one call."""
        if not chosen:
            return []
        fetched = self.backend.client.mget(index=index, ids=[clip_id for clip_id, _ in chosen],
                                           _source=["metadata"])
        found = {doc["_id"]: doc["_source"]["metadata"] for doc in fetched["docs"]
                 if doc.get("found")}
        absent = [clip_id for clip_id, _ in chosen if clip_id not in found]
        if absent:
            raise ToolError(f"the index no longer holds {absent}, which this search ranked")
        return [self._row(clip_id, round(score, 4), found[clip_id]) for clip_id, score in chosen]

    def _row(self, clip_id: str, score: float | None, meta: dict) -> dict:
        """One result: which clip, how well it matched, and the window it covers."""
        shown = {("teams" if k == "game_teams" else k): v for k, v in meta.items()
                 if k not in search.DROP_ALWAYS and k != "clip_id"}
        return {"clip_id": clip_id, "score": score, "metadata": shown}

    def _nothing_found(self, requested: dict, teams: Any) -> str:
        advice = search.nothing_found(
            "No clips matched. Adjust the scope or check the spelling.",
            self.backend.client, self.backend.index("video"), requested,
            resolve=self.backend.resolve)
        if teams is None:
            return advice
        absent = search.teams_absent(self.backend.client, self.backend.index("video"), TEAMS_FIELD,
                                     teams, self.backend.resolve)
        return f"{advice} No clips of {absent}." if absent else advice

    def _search(self, index: str, body: dict) -> list[dict]:
        return self.backend.client.search(index=index, body=body).get("hits", {}).get("hits", [])
