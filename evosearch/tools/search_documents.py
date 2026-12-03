"""search_documents — find written material: recaps, box scores, season statistics.

Hybrid: semantic and lexical run in parallel and are fused by rank. Both are needed. A vector
finds "who dominated the fourth quarter" when nothing says those words; a keyword match finds
"Jordan Avery" or "23 points", which a vector blurs into every other name and number.

The description and the parameter list below are what the model reads. They are the agent's whole
understanding of this tool, so they are part of the experiment rather than documentation.
"""

from __future__ import annotations

import json
from typing import Any

from evosearch.tools import search
from evosearch.tools.base import Tool, ToolError

DOC_TYPES = ["espn_report", "game_stat_player", "game_stat_team",
             "season_stat_player", "season_stat_team"]

#: How deep a ranked search reaches into each of its two rankings of chunks, and so the most
#: documents one search can return. The cluster refuses a deeper vector search than this.
DEPTH = search.MAX_CANDIDATES

#: Every document has exactly one first chunk, so a filter-only search that reads first chunks lists
#: each matching document once, and its count is the number of documents.
FIRST_CHUNK = {"term": {"metadata.chunk_index": 0}}

#: The order a filter-only search is read in. Document ids are unique, so the order is total and the
#: same on every call.
FILTER_ORDER = [{"metadata.parent_doc_id.keyword": "asc"}]

#: Metadata a result does not show: how the document was cut, and the player names a filter reads,
#: which a row does not need.
HIDDEN = search.DROP_ALWAYS | {"players"}

#: Where a team filter reads a document's teams: a game's two teams on each of its documents, and
#: the one team on a season sheet.
TEAMS_FIELD = "metadata.teams.keyword"


class SearchDocumentsTool(Tool):
    name = "search_documents"
    description = (
        "Hybrid search (semantic + lexical) over the written record of the games: press recaps, "
        "per-game player and team box scores, and season statistics.\n"
        "For a query search, results show the passages that matched, not the whole document; for a "
        "filter-only search, the preview is taken from the beginning of the document.\n"
        "read_document returns a document's own text; document_qa answers a question about it.\n"
        + search.PAGING_NOTE + "\n"
        "Filters may be used with or without a query; a query with no filters searches everything."
    )
    #: One worked example for each sport whose document corpus this tool supports.
    examples = {
        "basketball": """Input:
{"query": "Stephen Curry fourth quarter", "doc_type": "espn_report", "season": "21-22"}

Output:
{
  "page": 1, "pages": 4, "total": 68,
  "results": [
    {
      "doc_id": "937750_espn_report",
      "score": 0.6412,
      "metadata": {
        "doc_type": "espn_report",
        "game_id": "937750",
        "season": "21-22",
        "season_type": "post-season",
        "date": "2022-04-21",
        "teams": ["Denver Nuggets", "Golden State Warriors"]
      },
      "highlights": "Curry had 12 points in the fourth quarter ... (truncated)"
    }
  ]
}

A box score is the same shape with doc_type game_stat_player and a doc_id of
{game_id}_game_stat_player. A season sheet is {entity_type}_{entity_id}_{season}_{doc_type},
e.g. player_10037_21-22_season_stat_player.
""",
        "soccer": """Input:
{"query": "", "doc_type": "espn_report", "game_ids": ["5235001"], "season": "21-22"}

Output:
{
  "page": 1, "pages": 1, "total": 1,
  "results": [
    {
      "doc_id": "5235001_espn_report",
      "score": null,
      "metadata": {
        "doc_type": "espn_report",
        "game_id": "5235001",
        "season": "21-22",
        "season_type": "regular-season",
        "date": "2021-12-29",
        "teams": ["Brentford", "Manchester City"]
      },
      "highlights": "Manchester City will head into the new year with an eight-point lead at the top of the Premier League after Phil Foden's first-half goal earned them a 1-0 win at Brentford on Wednesday. Foden scored in the 16th minute from Kevin De Bruyne's pass ... (truncated)"
    }
  ]
}

A box score has the same ID shape with doc_type game_stat_player:
{game_id}_game_stat_player.

A season sheet in this multi-league corpus includes the league:
{entity_type}_{entity_id}_{league}_{season}_{doc_type},
for example player_47_EPL_21-22_season_stat_player.
""",
    }
    examples["hockey"] = """Input:
{"query": "", "doc_type": "espn_report", "game_ids": ["228112"], "season": "19-20"}

Output:
{
  "page": 1, "pages": 1, "total": 1,
  "results": [
    {
      "doc_id": "228112_espn_report",
      "score": null,
      "metadata": {
        "doc_type": "espn_report", "game_id": "228112", "season": "19-20",
        "season_type": "regular-season", "date": "2019-10-02",
        "teams": ["Ottawa Senators", "Toronto Maple Leafs"]
      },
      "highlights": "TORONTO -- Auston Matthews had another big opening night for the Toronto Maple Leafs . ... (truncated)"
    }
  ]
}

A player season sheet uses {entity_type}_{entity_id}_{season}_{doc_type}.
"""
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "What to search for. May be empty if you are only filtering."},
        {"name": "doc_type", "type": "string", "required": False,
         "description": f"Restrict to one kind of document. Takes one doc_type, not a list: "
                        f"{', '.join(DOC_TYPES)}. To cover two kinds, search twice."},
        {"name": "game_ids", "type": "array", "items": {"type": "string"}, "required": False,
         "description": "Restrict to particular games by exact game_id."},
        {"name": "doc_ids", "type": "array", "items": {"type": "string"}, "required": False,
         "description": "Particular documents by exact doc_id. Use doc_id values returned by "
                        "search_documents."},
        {"name": "teams", "type": "object", "required": False,
         "properties": {"values": {"type": "array", "items": {"type": "string"}},
                        "match": {"type": "string", "enum": list(search.TEAM_MATCHES)}},
         "description": "The teams a document involves, using the exact names returned by the "
                        'corpus. {"values": [...], "match": "any"} matches documents involving '
                        'any listed team; {"values": [...], "match": "all"} matches documents '
                        "involving every listed team. A game document involves both teams; a season "
                        "sheet involves one."},
        {"name": "players", "type": "array", "items": {"type": "string"}, "required": False,
         "description": "Player names exactly as the corpus writes them. Applies to player box "
                        "scores (game_stat_player) and player season sheets (season_stat_player), "
                        "and matches documents for any listed player."},
        {"name": "season", "type": "string", "required": False,
         "description": 'A season, written as the corpus writes it: {seasons}.'},
        {"name": "date", "type": "string", "required": False,
         "description": 'A date "2019-11-07", or a range "2019-11-07..2019-12-11". '
                        'Open-ended either side: "2019-11-07.." or "..2019-12-11".'},
        search.PAGE_PARAMETER,
    ]

    #: Anything not named here is dropped before `build_filters` sees it. `teams` is built by
    #: `search.team_clauses` rather than there, because it matches by `any` or `all`.
    FILTER_KEYS = ("doc_type", "game_ids", "doc_ids", "players", "season", "date")

    TOP_K = search.DOCUMENT_TOP_K
    DESCRIBED_SETTINGS = ("top_k",)

    def _example(self) -> str:
        """The worked example for the attached corpus's sport."""
        sport = self.backend.sport
        if sport not in self.examples:
            raise ValueError(f"{self.name} has no example for sport {sport!r}; it has "
                             f"{sorted(self.examples)}")
        return self.examples[sport]

    def run(self, query: str = "", page: Any = 1, teams: Any = None, **kwargs: Any) -> Any:
        top_k = self.settings.get("top_k", search.DOCUMENT_TOP_K)
        highlight_chars = self.settings.get("highlight_chars", search.HIGHLIGHT_CHARS)

        requested = {k: v for k, v in kwargs.items() if k in self.FILTER_KEYS and v not in (None, [])}
        unknown = set(kwargs) - set(self.FILTER_KEYS)
        filters, ignored, unresolved = search.build_filters(requested, resolve=self.backend.resolve)
        filters += search.team_clauses(teams, self.backend.resolve, TEAMS_FIELD)

        # A player name we could not resolve is searched for as text instead of being dropped — and
        # the agent is told, so a misspelling is visible rather than silently narrowing the search.
        if unresolved:
            query = f"{query} {' '.join(unresolved)}".strip()
        if unknown:
            ignored.append(f"unknown parameters {sorted(unknown)}")

        if not query and not filters:
            raise ToolError("give a query, a filter, or both — this asks for everything."
                            + search.set_aside(ignored))

        if self.backend.client is None:
            raise ToolError("no index is attached — attach() has not run, or it failed")
        index = self.backend.index("documents")
        if query:
            window, results = self._ranked(index, query, filters, page, top_k, highlight_chars)
        else:
            window, results = self._filtered(index, filters, page, top_k, highlight_chars)

        if ignored:
            return window.reply(results, warning="; ".join(ignored))
        if not results:
            return window.reply(results, note=self._nothing_found(requested, teams))
        return window.reply(results)

    def _nothing_found(self, requested: dict, teams: Any) -> str:
        """Say why nothing came back, so the model can adjust rather than repeat itself."""
        advice = search.nothing_found(
            "No documents matched. Adjust the scope or check the spelling.",
            self.backend.client, self.backend.index("documents"), requested,
            resolve=self.backend.resolve)
        if teams is None:
            return advice
        absent = search.teams_absent(self.backend.client, self.backend.index("documents"),
                                     TEAMS_FIELD, teams, self.backend.resolve)
        return f"{advice} No documents of {absent}." if absent else advice

    # ── the two kinds of search ───────────────────────────────────────────────

    def _ranked(self, index: str, query: str, filters: list[dict], page: Any, top_k: int,
                highlight_chars: int) -> tuple[search.Page, list[dict]]:
        """A page of the session's one ranking of documents for this query and these filters."""
        number = search.page_number(page)
        key = (index, query, json.dumps(filters, sort_keys=True))
        documents, reach = self.backend.ranking(
            key, number, lambda: self._rank(index, query, filters), hold=search.HELD_RANKINGS)
        window = search.Page(number=number, size=top_k, total=len(documents), reach=reach)
        if window.first >= max(len(documents), 1) and number > 1:
            raise ToolError(f"there is no page {number}: this search serves {window.count} "
                            f"page(s) of {top_k}.")
        return window, self._rows(index, window.rows(documents), highlight_chars)

    def _rank(self, index: str, query: str, filters: list[dict]
              ) -> tuple[list[tuple[str, float, list[str]]], int]:
        """Both chunk rankings to `DEPTH`, fused once, then read as documents: each document at its
        best chunk, with every chunk of it that ranked. Returns them and how deep they reach — all of
        them, unless a ranking stopped at `DEPTH` with more of the index unread."""
        if self.backend.embed_query is None:
            raise ToolError("this representation cannot embed a query, so only filters work here")
        vector = self.backend.embed_query(query)
        rankings = {
            "semantic": [h["_id"] for h in self._search(
                index, search.semantic_ids_body(vector, DEPTH, filters))],
            "lexical": [h["_id"] for h in self._search(
                index, search.lexical_ids_body(query, DEPTH, filters))],
        }
        documents: dict[str, tuple[float, list[str]]] = {}
        for chunk_id, score in search.fused_order(rankings, DEPTH):
            # A chunk's id is `<document id>#<n>`; see `ingest.chunk.sentences`.
            documents.setdefault(chunk_id.rsplit("#", 1)[0], (score, []))[1].append(chunk_id)
        ranked = [(doc_id, score, chunks) for doc_id, (score, chunks) in documents.items()]
        cut = any(len(ids) == DEPTH for ids in rankings.values())
        return ranked, (len(ranked) if cut else DEPTH)

    def _filtered(self, index: str, filters: list[dict], page: Any, top_k: int,
                  highlight_chars: int) -> tuple[search.Page, list[dict]]:
        """A page of every document the filters match, in `FILTER_ORDER`, each read at its first
        chunk and shown by its opening. No score: nothing ranks."""
        first_chunks = [*filters, FIRST_CHUNK]
        matching = search.matching(self.backend.client, index, first_chunks)
        window = search.page_asked_for(page, top_k, matching, over_fetch=1, ranked=False)
        body = {"query": {"bool": {"filter": first_chunks}}, "sort": FILTER_ORDER,
                "from": window.first, "size": top_k, "_source": ["metadata"]}
        rows = [self._row(hit["_source"]["metadata"]["parent_doc_id"], None,
                          hit["_source"]["metadata"], [hit["_source"]["metadata"]["window"]],
                          highlight_chars)
                for hit in self._search(index, body)]
        return window, rows

    # ── presenting ────────────────────────────────────────────────────────────

    def _rows(self, index: str, chosen: list[tuple[str, float, list[str]]],
              highlight_chars: int) -> list[dict]:
        """The rows for one page of a ranking, each document's ranked chunks fetched in one call."""
        if not chosen:
            return []
        wanted = [chunk_id for _, _, chunks in chosen for chunk_id in chunks]
        fetched = self.backend.client.mget(index=index, ids=wanted, _source=["content", "metadata"])
        found = {doc["_id"]: doc["_source"] for doc in fetched["docs"] if doc.get("found")}
        absent = [chunk_id for chunk_id in wanted if chunk_id not in found]
        if absent:
            raise ToolError(f"the index no longer holds {absent}, which this search ranked")
        return [self._row(doc_id, round(score, 4), found[chunks[0]]["metadata"],
                          [found[chunk_id]["content"] for chunk_id in chunks], highlight_chars)
                for doc_id, score, chunks in chosen]

    def _row(self, doc_id: str, score: float | None, meta: dict, passages: list[str],
             highlight_chars: int) -> dict:
        """One result: which document, how well it matched, what it is, and the passages shown."""
        return {"doc_id": doc_id, "score": score,
                "metadata": {k: v for k, v in meta.items() if k not in HIDDEN},
                "highlights": search.highlight(passages, highlight_chars)}

    def _search(self, index: str, body: dict) -> list[dict]:
        response = self.backend.client.search(index=index, body=body)
        return response.get("hits", {}).get("hits", [])
