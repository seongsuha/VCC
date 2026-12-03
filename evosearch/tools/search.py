"""Reading the index back: filters, queries, fusion, highlights.

Shared by `search_documents` and `search_videos`, which differ in which index they read and which
filters they accept, not in how searching works.

Three query shapes, and which one runs depends on what was asked:

    query only        semantic and lexical in parallel, fused
    query + filters   the same two, with the filters applied to both
    filters only      no scoring at all — everything matching, unranked

**Ids first, then one page.** A ranked search takes ids from each ranking, fuses them once, and
fetches only the rows of the page asked for.
"""

from __future__ import annotations

from typing import Any, Iterable, NamedTuple

__all__ = ["build_filters", "semantic_body", "lexical_body", "filter_body",
           "semantic_ids_body", "lexical_ids_body", "fused_order",
           "reciprocal_rank_fusion", "group_hits", "highlight", "Hit", "Page", "PAGE_PARAMETER",
           "matching", "page_number", "page_asked_for", "set_aside"]

RRF_K = 60.0

#: How many results one page of a search holds. A page below the size of a filtered set is not a
#: sample of it: `Page` says how many there are and which of them these are, so the rest can be asked
#: for.
DOCUMENT_TOP_K = 20
VIDEO_TOP_K = 100

SEMANTIC_MULTIPLIER = 10        # how many more candidates to pull than we return, before fusion
LEXICAL_MULTIPLIER = 10
FUSION_MULTIPLIER = 5

#: Raw RRF over two rankings tops out near 0.033, which reads as "nothing matched" however good the
#: match was. Scaled so first-in-every-ranking is 1.0.
RRF_SCALE = 30.0

#: How much of a matched document a search shows. Enough to judge whether it is worth reading
#: properly, and short enough that a full page of results is not the whole conversation.
HIGHLIGHT_CHARS = 500


class Hit:
    """One Elasticsearch hit, read straight off the response."""

    __slots__ = ("id", "score", "content", "meta")

    def __init__(self, raw: dict) -> None:
        source = raw.get("_source", {}) or {}
        self.id: str = raw["_id"]
        self.score: float = raw.get("_score") or 0.0
        self.content: str = source.get("content", "")
        self.meta: dict = source.get("metadata", {}) or {}

    @property
    def parent(self) -> str:
        """The document this piece came from — chunks of one file group back together."""
        return self.meta.get("parent_doc_id") or self.meta.get("doc_id") or self.id


# ─────────────────────────────────────────────────────────────────────────────
# Filters
# ─────────────────────────────────────────────────────────────────────────────

TERM_FIELDS = {"game_ids": "game_id", "doc_ids": "parent_doc_id", "clip_ids": "clip_id",
               "game_id": "game_id", "doc_type": "doc_type", "season": "season",
               "teams": "teams", "players": "players", "period": "period",
               "level": "level", "month": "month", "children": "children",
               "relation": "relation"}

#: Fields already stored exactly — an integer, or a keyword. Everything else here is analysed text
#: and is filtered on its `.keyword` sub-field, which a keyword field does not have. Asking for
#: `metadata.level.keyword` matches nothing, and matching nothing looks like an empty result rather
#: than a wrong query.
EXACT_FIELDS = {"period", "level", "month", "children", "relation"}

#: Never handed to the agent, whatever the index holds — bulk the tools exist to summarise
#: (`window`), fields already at the top of the result (`parent_doc_id`), and fields that stop
#: meaning anything once chunks are grouped (`chunk_index`).
DROP_ALWAYS = {"window", "parent_doc_id", "chunk_index"}

#: Filters that only make sense on some record types. Asking for a player on a team stat sheet is
#: not an error, it just cannot match, so the search says so rather than returning nothing.
ONLY_ON = {
    "players": ["game_stat_player", "season_stat_player"],
    "date": ["espn_report", "game_stat_player", "game_stat_team"],
}


def set_aside(ignored: list[str]) -> str:
    """What to add to a refusal of a search left with nothing to search by: the filters given and
    set aside, and why. Empty when none were — then the call really asked for nothing."""
    return f" Every filter given was set aside: {'; '.join(ignored)}." if ignored else ""


def build_filters(requested: dict[str, Any] | None,
                  resolve: Any = None) -> tuple[list[dict], list[str], list[str]]:
    """Turn the tool's arguments into Elasticsearch filter clauses.

    Returns the clauses, a note of anything ignored, and any names that could not be resolved, which
    the caller must not drop: a misspelled name silently filtered to nothing reads as a normal
    result.
    """
    clauses: list[dict] = []
    ignored: list[str] = []
    unresolved: list[str] = []
    if not requested:
        return clauses, ignored, unresolved

    # Both temporal filters name a moment inside one period, and neither says which. Video
    # timestamps restart every period because each period is a separate file, and the game clock
    # restarts by definition — so either one without a `period` names one moment per period and
    # quietly returns that many times the clips, which reads as a normal result. So the filter is
    # dropped and the result says why: a model that forgot sees that it forgot.
    #
    # A filter left blank was not asked for. Some models fill every optional parameter, sending
    # `"date": ""` or `"season": ""` for the ones they mean to leave out, and a blank value taken as
    # a filter either fails the whole search or restricts it to nothing.
    requested = {key: value for key, value in requested.items() if not _blank(value)}
    temporal = [key for key in TEMPORAL_FIELDS if requested.get(key) not in (None, "")]
    if temporal and requested.get("period") in (None, ""):
        for key in temporal:
            requested.pop(key)
        ignored.append(f"{' and '.join(temporal)} (needs a period — the same time span can refer "
                       f"to different moments in different periods)")

    doc_types = requested.get("doc_type")
    doc_types = [doc_types] if isinstance(doc_types, str) else (doc_types or [])

    for key, value in requested.items():
        if key in ONLY_ON and doc_types and not set(doc_types) & set(ONLY_ON[key]):
            ignored.append(f"{key} (does not apply to doc_type {doc_types})")
            continue

        if key == "date":
            clauses.append(_date_clause(str(value).strip()))
            continue

        if key in TEMPORAL_FIELDS:
            build, shape = TEMPORAL_FIELDS[key]
            clause = build(str(value).strip())
            if clause is None:
                ignored.append(f"{key} ({value!r} is not {shape})")
            else:
                clauses += clause
            continue

        if key in ("teams", "players") and resolve is not None:
            wanted = value if isinstance(value, list) else [value]
            found, missing = resolve(key, wanted)
            if missing:
                unresolved += missing
                ignored.append(f"{key} (could not resolve {missing}, searched as text instead)")
            if not found:
                continue
            value = found

        field = TERM_FIELDS.get(key)
        if field is None:
            ignored.append(f"{key} (not a filter this index supports)")
            continue

        keyword = field if field in EXACT_FIELDS else f"{field}.keyword"
        if isinstance(value, list):
            clauses.append({"terms": {f"metadata.{keyword}": value}})
        else:
            clauses.append({"term": {f"metadata.{keyword}": value}})

    return clauses, ignored, unresolved


# ── teams ────────────────────────────────────────────────────────────────────

#: The two ways a team filter matches: a record involving any of the teams named, or all of them.
TEAM_MATCHES = ("any", "all")


def team_clauses(teams: Any, resolve: Any, field: str) -> list[dict]:
    """The clauses a `teams` argument asks for, on the keyword field `field`. Raises `ToolError` on
    anything malformed, and on a name that does not resolve — dropping it would widen the search,
    which for `all` turns a matchup into any game of the other team."""
    from evosearch.tools.base import ToolError

    if teams is None:
        return []
    if not isinstance(teams, dict) or set(teams) != {"values", "match"}:
        raise ToolError('teams is {"values": [...], "match": "any"} or "all"')
    values, match = teams["values"], teams["match"]
    if match not in TEAM_MATCHES:
        raise ToolError(f'teams.match is "any" or "all", not {match!r}')
    if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
        raise ToolError("teams.values is a non-empty list of team names")
    found, missing = resolve("teams", values)
    if missing:
        raise ToolError(f"could not resolve the team name(s) {missing}")
    if match == "any":
        return [{"terms": {field: found}}]
    return [{"term": {field: team}} for team in found]


def teams_absent(client: Any, index: str, field: str, teams: dict, resolve: Any) -> list[str]:
    """The teams of an accepted `teams` argument that no record in `index` involves."""
    return [team for team in resolve("teams", teams["values"])[0]
            if not matching(client, index, [{"term": {field: team}}])]


# ── the two temporal filters ─────────────────────────────────────────────────
#
# Both mean overlap, so a clip straddling either edge of the span is kept. They differ in which pair
# of fields they read — `video_time` is a position in the clip file, `game_clock` is where the play
# sits in its period — and at the edges: a game-clock span also keeps a clip that only touches it,
# because a clip's clock can be a single instant at a period's start or end, and a span ending
# there has to reach it.
#
# Both need `period` and neither carries its own, because `period` is already a filter and one fact
# in two places needs a rule for when they disagree.
#
# The indexed clock comes from the event log, not from the scoreboard, so it is available in oracle
# mode and default mode alike. Against the broadcast it is accurate to about two seconds, which is
# why the description says to ask wider rather than this widening the span silently.

def _video_window_clause(value: str) -> list[dict] | None:
    """`"100.5-120.0"` — a span of **video timestamps**, in seconds into the clip file."""
    span = _span(value, _parse_seconds)
    if span is None:
        return None
    low, high = span
    return [{"range": {"metadata.video_window_start": {"lt": high}}},
            {"range": {"metadata.video_window_end": {"gt": low}}}]


def _game_clock_clause(value: str) -> list[dict] | None:
    """`"3:58-3:22"`, or `"3:42"` for a single moment. Which period comes from `period`.

    Times are minutes:seconds **remaining**, which is what `time_remaining_min/max` hold and what
    the scoreboard shows. A single moment matches any clip whose window contains it, and a span any
    clip whose window overlaps or touches it; endpoints are included in both.
    """
    span = _span(value, _parse_mmss)
    if span is not None:
        low, high = span
        return [{"range": {"metadata.time_remaining_min": {"lte": high}}},
                {"range": {"metadata.time_remaining_max": {"gte": low}}}]

    moment = _parse_mmss(value)
    if moment is None:
        return None
    return [{"range": {"metadata.time_remaining_min": {"lte": moment}}},
            {"range": {"metadata.time_remaining_max": {"gte": moment}}}]


#: The two temporal filters, each with the shape a warning should name when it cannot parse one.
#: Anything listed here requires a `period` — see the top of `build_filters`.
TEMPORAL_FIELDS = {
    "video_time": (_video_window_clause,
                   'two seconds separated by a dash, e.g. "100.5-120.0"'),
    "game_clock": (_game_clock_clause,
                   'a time or a span of times as minutes:seconds, e.g. "3:58-3:22" or "3:42"'),
}


def _span(value: str, parse: Any) -> tuple[float, float] | None:
    """`"a-b"` in either order, as a low/high pair. None if it is not two readable numbers."""
    start, dash, end = value.partition("-")
    if not dash:
        return None
    first, second = parse(start.strip()), parse(end.strip())
    if first is None or second is None or first < 0 or second < 0:
        return None
    return min(first, second), max(first, second)


def _parse_seconds(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _parse_mmss(value: str) -> float | None:
    """`"3:42"` as 222 seconds. Anything else, including bare seconds, is refused — the warning
    naming the format is better feedback to the model than a guess about what it meant."""
    minutes, colon, seconds = value.partition(":")
    if not colon:
        return None
    try:
        return int(minutes) * 60 + float(seconds)
    except ValueError:
        return None


def _blank(value: Any) -> bool:
    """Nothing, an empty list, or a string of nothing but whitespace."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return isinstance(value, list) and not value


def _date_clause(value: str) -> dict:
    """`2019-11-07`, `2019-11-07..`, `..2019-12-11`, or a range between two dates."""
    if ".." not in value:
        return {"term": {"metadata.date": value}}
    start, _, end = value.partition("..")
    bounds = {}
    if start:
        bounds["gte"] = start
    if end:
        bounds["lte"] = end
    return {"range": {"metadata.date": bounds}} if bounds else {"match_all": {}}


# ─────────────────────────────────────────────────────────────────────────────
# Query bodies
# ─────────────────────────────────────────────────────────────────────────────

#: The most neighbours Elasticsearch will consider for one vector search. Its own limit, and a deep
#: page reaches it: the pool grows with the page number, and past this the search is refused rather
#: than narrowed.
MAX_CANDIDATES = 10_000

#: How many ranked searches one search session holds before the oldest is dropped. Far more than one
#: question asks; the bound only keeps a runaway session from holding every list it ever made.
HELD_RANKINGS = 64


def semantic_body(vector: list[float], top_k: int, filters: list[dict],
                  over_fetch: int = SEMANTIC_MULTIPLIER) -> dict:
    """Nearest neighbours by meaning. `over_fetch` pulls extra candidates for fusion to work
    with; a search that does not fuse passes 1."""
    candidates = min(top_k * over_fetch, MAX_CANDIDATES)
    knn: dict[str, Any] = {"field": "embedding", "query_vector": vector, "k": candidates,
                           "num_candidates": min(max(candidates * 10, 100), MAX_CANDIDATES)}
    if filters:
        knn["filter"] = {"bool": {"must": filters}}
    return {"knn": knn, "size": candidates, "_source": ["content", "metadata"]}


def lexical_body(query: str, top_k: int, filters: list[dict]) -> dict:
    """Matches by word, which is what finds a name or a number that means nothing to a vector."""
    body: dict[str, Any] = {
        "query": {"bool": {"must": [{"match": {"content": query}}]}},
        "size": top_k * LEXICAL_MULTIPLIER,
        "_source": ["content", "metadata"],
    }
    if filters:
        body["query"]["bool"]["filter"] = filters
    return body


def filter_body(top_k: int, filters: list[dict], over_fetch: int = SEMANTIC_MULTIPLIER) -> dict:
    """Everything matching the filters, in a fixed order — there is no query to rank by.

    The order is the index's own, which is stable while the index is not being written. Without it
    two pages of the same filter can hold the same record and miss another, so a sweep is neither
    complete nor free of repeats.
    """
    return {"query": {"bool": {"filter": filters}},
            "size": top_k * over_fetch,
            "sort": ["_doc"],
            "_source": ["content", "metadata"]}


# ─────────────────────────────────────────────────────────────────────────────
# Paging
# ─────────────────────────────────────────────────────────────────────────────

#: The parameter every search takes, worded once so every search tool agrees. It says what to send
#: and what comes back, because a parameter an agent cannot picture the effect of is one it does not
#: use.
PAGE_PARAMETER = {
    "name": "page", "type": "integer", "required": False,
    "description": "Which page of results to return. Defaults to 1. Every reply opens with "
                   '"page", "pages" and "total". To read the rest, send the same search again with '
                   "page 2, then page 3, and so on up to \"pages\". Results do not repeat between "
                   "pages. If a ranked search reaches the search limit, the reply says so; narrow it "
                   "with filters to search deeper.",
}

#: Said in each search tool's description, so the reply shape is known before the first call.
#: `{top_k}` is filled in by substitution rather than by `format`, so the braces below are literal.
PAGING_NOTE = (
    "One page holds {top_k} results. The reply is "
    '{"page": 1, "pages": 3, "total": 227, "results": [...]} — send the same search again with '
    '"page": 2 for the next {top_k}, and so on. Pages do not overlap.')

#: Said once in every representation's corpus description, since it is true of searching this corpus
#: rather than of any one tool. No number here: how deep a search can page depends on how many
#: candidates it pulls per row, so the reply carries the figure in the one case it matters.
SWEEP_LIMIT = (
    "[Paging]: Every search returns one page at a time and says how many results it has, so a set "
    "can be read through by asking for page 2, page 3, and so on. There is a limit to how many "
    "pages a search will serve, so scope the search accordingly. A search with more results than "
    "it can serve says so in its reply.")


class Page(NamedTuple):
    """Which rows a search was asked for, out of how many there are.

    **A search that cannot say what it withheld is answered as though it were complete.** Where the
    answer is one row that is harmless, and where the answer is a count over many it is not: every
    row left out lowers the total, and the arithmetic on top of it is correct. So the number of
    matching records travels with the rows, and asking for the rest is a parameter rather than a
    rephrasing.

    `reach` is the deepest row this search can return, which is smaller than the number matching
    whenever a filter is wide. Pages are counted against it rather than against the total, so the
    reply never offers a page it cannot serve.
    """

    number: int
    size: int
    total: int
    reach: int

    @property
    def first(self) -> int:
        """Index of this page's first row within the whole result."""
        return (self.number - 1) * self.size

    @property
    def depth(self) -> int:
        """How many rows have to be produced for this page to be sliced out of them."""
        return self.first + self.size

    @property
    def available(self) -> int:
        """How many of the matching records can be reached by paging."""
        return min(self.total, self.reach)

    @property
    def count(self) -> int:
        """How many pages can be served. Never zero: an empty result is one empty page."""
        return max(1, -(-self.available // self.size))

    def rows(self, produced: list) -> list:
        """This page's slice of an ordered result."""
        return produced[self.first:self.depth]

    def reply(self, results: list, note: str = "", **extra: Any) -> dict:
        """The rows, where they sit in the whole, and anything the caller should know.

        A ranked search whose total was cut down to the ceiling says so, because a ceiling is a
        round number and reads like a count. A filter-only search needs no such line: a total larger
        than its pages can hold already says the filter is too wide.

        One `note` rather than one per reason, since what the caller does with it is the same:
        read it. Two of them can be true at once, and then they are said together.
        """
        notes = [note] if note else []
        if self.total == self.reach:
            notes.append(f"This search has {self.reach} results at most. Narrow it with a filter "
                         f"to search a smaller set.")
        body = {"page": self.number, "pages": self.count, "total": self.total,
                "results": results, **extra}
        return {**body, "note": " ".join(notes)} if notes else body


def matching(client: Any, index: str, filters: list[dict]) -> int:
    """How many records the filters match, which is what a page is a page of.

    Counted rather than read off a search: a semantic search has no match count, since every record
    is some distance from the query and only the nearest are asked for. What is countable is the set
    the filters cut out, and with no filters that is the whole index — which is the honest answer to
    "how much is there", and the one that says to narrow the search.
    """
    return client.count(index=index, query={"bool": {"filter": filters}} if filters
                        else {"match_all": {}})["count"]


def nothing_found(advice: str, client: Any, index: str, requested: dict[str, Any],
                  resolve: Any = None) -> str:
    """The caller's advice, and any filter value the index has no record of.

    Each value is checked on its own, so a list of ids says which of them are the problem rather
    than that the list as a whole found nothing — several ids where one is wrong is a search worth
    repeating without it, and a search repeated whole finds nothing again.
    """
    missing = []
    for key, value in (requested or {}).items():
        for one in value if isinstance(value, list) else [value]:
            clause, _, _ = build_filters({key: one}, resolve=resolve)
            if clause and not matching(client, index, clause):
                missing.append(f"{key}={one!r}")
    return f"{advice} No results with {', '.join(missing)}." if missing else advice


def page_number(page: Any) -> int:
    """The page asked for, as a whole number from 1. Raises `ToolError` otherwise."""
    from evosearch.tools.base import ToolError

    # `or 1` would read page 0 as "no page given", and a zero asked for is a mistake worth saying.
    try:
        number = 1 if page in (None, "") else int(page)
    except (TypeError, ValueError):
        raise ToolError(f"page must be a whole number, not {page!r}") from None
    if number < 1:
        raise ToolError("pages count from 1")
    return number


def page_asked_for(number: Any, size: int, matching: int, over_fetch: int, ranked: bool) -> Page:
    """The page a caller asked for, or a `ToolError` saying why that page cannot be served.

    `over_fetch` is how many candidates the running search pulls per row it returns, which is what
    decides how deep it can page: the pool grows with the page number and Elasticsearch will not
    return one beyond `MAX_CANDIDATES`. It belongs to the search rather than to the tool, since a
    tool fetches differently depending on whether it was given a query.

    `ranked` says whether a query was given, and it decides what `matching` can honestly become. A
    filter defines a set, so its size is a real number and worth reporting whole. A query does not:
    every record is some distance from it and only the nearest are asked for, so the only true
    figure is how many rows can be served.
    """
    from evosearch.tools.base import ToolError

    number = page_number(number)
    reach = max(size, MAX_CANDIDATES // max(over_fetch, 1))
    page = Page(number=number, size=size, reach=reach,
                total=min(matching, reach) if ranked else matching)
    if page.first >= page.available and page.number > 1:
        raise ToolError(f"there is no page {number}: this search serves "
                        f"{page.count} page(s) of {size}.")
    return page


# ─────────────────────────────────────────────────────────────────────────────
# Combining and presenting
# ─────────────────────────────────────────────────────────────────────────────

def semantic_ids_body(vector: list[float], depth: int, filters: list[dict]) -> dict:
    """The `depth` nearest neighbours by meaning, ids and scores only."""
    depth = min(depth, MAX_CANDIDATES)
    knn: dict[str, Any] = {"field": "embedding", "query_vector": vector, "k": depth,
                           "num_candidates": depth}
    if filters:
        knn["filter"] = {"bool": {"must": filters}}
    return {"knn": knn, "size": depth, "_source": False}


def lexical_ids_body(query: str, depth: int, filters: list[dict]) -> dict:
    """The `depth` best matches by word, ids and scores only."""
    body: dict[str, Any] = {"query": {"bool": {"must": [{"match": {"content": query}}]}},
                            "size": min(depth, MAX_CANDIDATES), "_source": False,
                            "track_total_hits": False}
    if filters:
        body["query"]["bool"]["filter"] = filters
    return body


def fused_order(rankings: dict[str, list[str]], depth: int) -> list[tuple[str, float]]:
    """Several rankings of ids as one, by reciprocal rank, in a fully determined order.

    Each ranking is already in its own order, best first. Ties in the fused score are broken by the
    best rank the id reached in any one ranking, then by the id itself, so the same rankings always
    produce the same list. Scores are scaled as in `reciprocal_rank_fusion`.
    """
    fused: dict[str, float] = {}
    best: dict[str, int] = {}
    for ids in rankings.values():
        for rank, doc_id in enumerate(ids):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rank + RRF_K)
            best[doc_id] = min(best.get(doc_id, rank), rank)
    ordered = sorted(fused, key=lambda doc_id: (-fused[doc_id], best[doc_id], doc_id))
    return [(doc_id, min(fused[doc_id] * RRF_SCALE, 1.0)) for doc_id in ordered[:depth]]


def reciprocal_rank_fusion(rankings: dict[str, list[Hit]], top_k: int) -> list[tuple[Hit, float]]:
    """Combine several rankings by position rather than by score.

    Semantic similarity and BM25 produce numbers on scales that cannot be compared, so fusing on
    rank instead of score is what makes a hybrid search possible at all.
    """
    fused: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for hits in rankings.values():
        for rank, hit in enumerate(sorted(hits, key=lambda h: h.score, reverse=True)):
            fused[hit.id] = fused.get(hit.id, 0.0) + 1.0 / (rank + RRF_K)
            best.setdefault(hit.id, hit)
    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [(best[hit_id], min(score * RRF_SCALE, 1.0)) for hit_id, score in ordered[:top_k]]


def group_hits(scored: Iterable[tuple[Hit, float]], top_k: int, highlight_chars: int,
               drop_meta: Iterable[str] = ()) -> list[dict]:
    """Collapse chunks back to the documents they came from.

    A document cut into forty pieces can match on several of them; the agent wants one result per
    document with the matching passages, not forty near-identical rows eating its context.
    """
    drop = set(drop_meta) | DROP_ALWAYS
    grouped: dict[str, dict] = {}

    for hit, score in scored:
        entry = grouped.get(hit.parent)
        if entry is None:
            grouped[hit.parent] = {
                "doc_id": hit.parent,
                "score": round(score, 4) if score is not None else None,
                "metadata": {k: v for k, v in hit.meta.items() if k not in drop},
                "_passages": [hit.content],
            }
        elif hit.content not in entry["_passages"]:
            entry["_passages"].append(hit.content)

    # A filter-only search has no scores, and every row ties. `-1.0` orders them by nothing, which
    # is honest; sorting on `None` would raise.
    results = sorted(grouped.values(), key=lambda d: d["score"] if d["score"] is not None else -1.0,
                     reverse=True)[:top_k]
    for entry in results:
        entry["highlights"] = highlight(entry.pop("_passages"), highlight_chars)
    return results


def highlight(passages: list[str], chars: int) -> str:
    """A document's passages as one result shows them: each once, in order, cut at `chars`."""
    joined = "\n... ".join(dict.fromkeys(passages))
    return joined[:chars] + " ... (truncated)" if len(joined) > chars else joined
