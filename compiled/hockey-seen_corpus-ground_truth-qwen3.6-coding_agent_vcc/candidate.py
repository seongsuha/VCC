"""Context-complete tables: the corpus flattened so that one line is one self-describing fact.

The seed's agent spends most of its budget turning per-game JSON and stat text into something it can
count. A recorded event lives inside a large `clips_metadata.json`, repeated in every overlapping
window, and the line `grep` returns carries neither the date, the teams, nor the game — so every
cross-game question becomes a parsing problem solved anew, one fragile `sed` at a time.

This build keeps the original tree (hard links, so nothing is duplicated where the filesystem allows)
and writes `tables/` beside it: tab-separated files in which every row repeats the context it needs
(game, date, season, season type, both teams, period), events are de-duplicated and ordered, and the
stat documents are split into one row per (game, period, team[, player]). A question across hundreds
of games is then one `grep | awk | sort | uniq -c` pipeline instead of twenty turns.

Everything written here is derived by reading the corpus at build time; only the shape the source
arrives in (its JSON keys, its section headers) is known in advance.

On top of the tables, the same rows are loaded into one read-only SQLite database and the agent gets a
`sql` tool beside the shell. The shell makes every multi-step computation a single line of `awk`: no
newlines, nothing saved between turns, no joins, and "the event just before this one" is hand-rolled
state that breaks on the first syntax error. SQL has CTEs, joins, GROUP BY and window functions
(LAG/LEAD over a game's event order), so a question that took twenty turns of awk repair is one or
two queries.

Finally, every event description is split into the players it names and the role each plays (an
`event_players` table, plus actor/action/target columns on `events`). Questions about two people in
one event — who scored on which goaltender, who assisted whom, who was fouled by whom, who was
blamed for a goal — become a self-join on role strings rather than regex extraction from `text`.
Names are found with each game's own roster, and the role vocabulary shown to the agent is whatever
this build found.

Last, the scoring ledger. Every score in the tables is the score *after* an event, so "with his team
trailing when he scored", "tying goal", "game-winning goal" or "trailing after two periods" each had
to be re-derived per question, and was often derived wrong (the score after a goal read as the
state it was scored in; any goal in the winner's last margin taken for the game-winner). The build
computes these once: the score before every event, a `goals` table (scorer, shot, goaltender or
empty net, assists by order, players blamed, state before, what the goal did, game-winning flag)
and a `team_games` table (goals by period, lead after each period, how the game was decided, who
scored the game-winning goal). Goals are recognised by what they do to the scoreboard — the action
templates across which the acting team's score rises by one — not by a list of words.

And the reports. Everything the event log does not record — debuts, milestones, returns from
injury, coaching changes, ceremonies, delays, quotes — is only in each game's written report, and
the only way to it was `grep` over two thousand files: a word list guessed in advance, flooded by
every other use of the same word ("power" in every power play), and repeated with new guesses until
the turns ran out. The build splits each report into sentences with its game's context
(`report_sentences`) and puts a full-text index over them (`report_fts`: stemmed, accents folded,
BM25-ranked), so several wordings can be tried in one ranked query whose best hits come first and
join straight to the game tables.

And the numbers. Every stat sheet was loaded as one verbatim string per row ("1 assists; shots [2
attempted; 1 on goal; …]; action zones [Offensive Zone [1 shot]]"), so "points per game", "shots on
goal by period" or "hits per game" each began with regex extraction: capture groups forgotten,
NULL where a count was absent (absent means none), goals mistaken for goals_allowed, and per-game
averages multiplied back into rounded totals. The build parses that grammar once into numbers:
every stat sheet table gets one numeric column per statistic the sheets use (the vocabulary is the
one found in the sheets, nested groups flattened into `group_item` names, 0 when not recorded),
plus `opp` and an ordinal `period_num`; `player_games` holds each player's whole-game totals, and
`team_games` gains each team's whole-game totals beside its scoring ledger.

And the turn itself. Every turn ran exactly one call, so a step that needed three independent looks —
the columns of two tables, the anchor fact the question states beside the main count, the same
query for each side of a comparison, two readings of an ambiguous term — cost three turns, and each
of those turns re-sent the whole conversation. The agent already wrote several calls in one reply
about once in every 25 tool turns and was told all but the first had been dropped. Now up to four
calls in one reply all run, each answered by its own result, and the prompt says when to batch:
calls whose inputs do not depend on one another's outputs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from evosearch.harness import parsing
from evosearch.harness.react import FAMILIES
from evosearch.harness.react.base import (FINAL_TURN_WARNING, NO_ACTION_REMINDER, SAID_NOTHING,
                                          SERVER_UNAVAILABLE, TRUNCATED_REMINDER, Turn,
                                          _answer_from, _as_dicts, _api_calls)
from evosearch.harness.react.qwen import QwenReactLoop
from evosearch.ingest.records import Record
from evosearch.representations.raw_files import RawFiles
from evosearch.representations.raw_files.agent import SYSTEM_PROMPT, RawFilesAgent
from evosearch.representations.raw_files.build import TREE
from evosearch.tools.base import Tool, ToolError

TABLES = "tables"

#: The columns of each table, in order. The header line of every file repeats them.
GAMES_COLS = ("game_id", "date", "season", "season_type", "team1", "team2", "team1_score",
              "team2_score", "winner", "stat_periods", "has_video", "has_report", "video_events",
              "video_team1_score", "video_team2_score")
EVENTS_COLS = ("game_id", "date", "season", "season_type", "team1", "team2", "period", "clock",
               "team", "team1_score", "team2_score", "event_id", "video_second", "text")
GAME_TEAM_COLS = ("game_id", "date", "season", "season_type", "team1", "team2", "period", "team",
                  "stats")
GAME_PLAYER_COLS = ("game_id", "date", "season", "season_type", "team1", "team2", "period", "team",
                    "player", "player_id", "stats")
SEASON_TEAM_COLS = ("season", "team_id", "team", "games_played", "statistics_available", "period",
                    "stats")
SEASON_PLAYER_COLS = ("season", "player_id", "player", "teams", "games_played",
                      "statistics_available", "period", "stats")

#: `[P1 19:35] [Team name] text` — the team bracket is absent on some lines.
_LOG = re.compile(r"^\[(\S+) (\d+:\d+)\] (?:\[([^\]]*)\] )?(.*)$")
_SCORE_SUFFIX = re.compile(r" \(Score: [^()]*\)\.?$")
_PLAYER_LINE = re.compile(r"^(.*?)(?: \[(\w+)\])?: (.*)$")


def _cell(value: Any) -> str:
    """One TSV cell: no tabs, no newlines."""
    if value is None:
        return ""
    return re.sub(r"[\t\r\n]+", " ", str(value)).strip()


def _row(values: Iterable[Any]) -> str:
    return "\t".join(_cell(v) for v in values) + "\n"


def _bare(text: str) -> str:
    return _SCORE_SUFFIX.sub("", text.strip()).rstrip(".").strip()


def _mirror(src: Path, dst: Path) -> None:
    """The source tree under `dst`, as hard links where possible and copies where not."""
    for folder, _dirs, files in os.walk(src):
        rel = Path(folder).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in files:
            target = dst / rel / name
            if target.exists():
                continue
            try:
                os.link(Path(folder) / name, target)
            except OSError:
                shutil.copy2(Path(folder) / name, target)


def _sections(text: str, marker: str) -> Iterator[tuple[str, list[str]]]:
    """(header, lines) for each `marker` header (e.g. `## `) in a stat document."""
    header, lines = None, []
    for line in text.splitlines():
        if line.startswith(marker) and not line.startswith(marker + "#"):
            if header is not None:
                yield header, lines
            header, lines = line[len(marker):].strip(), []
        elif header is not None and line.strip():
            lines.append(line.rstrip())
    if header is not None:
        yield header, lines


def _game_events(path: Path, team1: str, team2: str) -> list[dict[str, Any]]:
    """Every recorded event of one game, once each, ordered by period and video time."""
    data = json.loads(path.read_text())
    seen: dict[str, dict[str, Any]] = {}
    for window in data.get("windows", {}).values():
        meta = window.get("metadata") or {}
        logs: dict[str, tuple[str, str, str]] = {}
        for line in (meta.get("game_logs") or "").splitlines():
            m = _LOG.match(line.strip())
            if m:
                logs.setdefault(_bare(m.group(4)), (m.group(1), m.group(2), m.group(3) or ""))
        for event_id, event in (meta.get("events") or {}).items():
            if event_id in seen:
                continue
            caption = event.get("caption") or ""
            text = _bare(caption)
            period, clock, team = logs.get(text, (f"P{window.get('period', '')}", "", ""))
            score = event.get("score") or {}
            s1, s2 = score.get(team1), score.get(team2)
            if (s1 is None or s2 is None) and len(score) == 2:
                s1, s2 = list(score.values())
            seen[event_id] = {
                "period": period, "clock": clock, "team": team,
                "team1_score": s1, "team2_score": s2, "event_id": event_id,
                "video_second": event.get("second"), "text": text,
                "_order": (int(window.get("period") or 0), float(event.get("second") or 0.0)),
            }
    return sorted(seen.values(), key=lambda e: e["_order"])


class ContextTables(RawFiles):
    """The corpus tree, plus `tables/`: flat, de-duplicated, context-complete TSV files."""

    name = "context_tables"

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        root = self.build_dir / TREE
        _mirror(Path(self.corpus.root), root)
        self._write_tables(root / TABLES)
        yield from records

    # ── build ─────────────────────────────────────────────────────────────────

    def _write_tables(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        games = []
        for game in self.corpus.games():
            info = game.info
            games.append((info.get("date") or "", game.game_id, game, info))
        games.sort(key=lambda g: (g[0], g[1]))

        counts = {"games": 0, "events": 0, "game_team_rows": 0, "game_player_rows": 0}
        with open(out / "games.tsv", "w") as g_out, \
                open(out / "events.tsv", "w") as e_out, \
                open(out / "game_team_stats.tsv", "w") as t_out, \
                open(out / "game_player_stats.tsv", "w") as p_out:
            g_out.write(_row(GAMES_COLS))
            e_out.write(_row(EVENTS_COLS))
            t_out.write(_row(GAME_TEAM_COLS))
            p_out.write(_row(GAME_PLAYER_COLS))
            for date, game_id, game, info in games:
                team1, team2 = info.get("team1", ""), info.get("team2", "")
                context = (game_id, date, info.get("season", game.season),
                           info.get("season_type", ""), team1, team2)

                events: list[dict[str, Any]] = []
                clips = game.files.get("clips_metadata")
                if clips is not None and clips.is_file():
                    events = _game_events(clips, team1, team2)
                for e in events:
                    e_out.write(_row(context + tuple(e[c] for c in EVENTS_COLS[6:])))
                counts["events"] += len(events)

                periods: list[str] = []
                team_file = game.files.get("game_stat_team")
                if team_file is not None and team_file.is_file():
                    for period, lines in _sections(team_file.read_text(), "## "):
                        periods.append(period)
                        for line in lines:
                            team, _, stats = line.partition(": ")
                            t_out.write(_row(context + (period, team, stats)))
                            counts["game_team_rows"] += 1

                player_file = game.files.get("game_stat_player")
                if player_file is not None and player_file.is_file():
                    for period, lines in _sections(player_file.read_text(), "## "):
                        team = ""
                        for line in lines:
                            if line.startswith("### "):
                                team = line[4:].strip()
                                continue
                            m = _PLAYER_LINE.match(line)
                            if not m:
                                continue
                            p_out.write(_row(context + (period, team, m.group(1), m.group(2),
                                                        m.group(3))))
                            counts["game_player_rows"] += 1

                s1, s2 = info.get("team1_score"), info.get("team2_score")
                winner = ""
                if isinstance(s1, int) and isinstance(s2, int) and s1 != s2:
                    winner = team1 if s1 > s2 else team2
                report = game.files.get("espn_report")
                last = events[-1] if events else {}
                g_out.write(_row(context + (
                    s1, s2, winner, ",".join(periods),
                    "yes" if clips is not None and clips.is_file() else "no",
                    "yes" if report is not None and report.is_file() else "no",
                    len(events), last.get("team1_score", ""), last.get("team2_score", ""))))
                counts["games"] += 1

        counts["season_team_rows"] = self._write_season(
            out / "season_team_stats.tsv", SEASON_TEAM_COLS, self.corpus.season_teams(), team=True)
        counts["season_player_rows"] = self._write_season(
            out / "season_player_stats.tsv", SEASON_PLAYER_COLS, self.corpus.season_players(),
            team=False)
        self.notes["tables"] = counts

    @staticmethod
    def _write_season(path: Path, cols: tuple[str, ...], entities: Iterable[Any],
                      team: bool) -> int:
        rows = []
        for entity in entities:
            info = entity.info
            name = info.get("entity_name", "")
            head: tuple[Any, ...] = (entity.season, entity.entity_id, name)
            if not team:
                teams = info.get("teams") or []
                head += ("; ".join(t.get("team_name", "") for t in teams
                                   if isinstance(t, dict)),)
            head += (info.get("games_played", ""),
                     "yes" if info.get("statistics_available", True) else "no")
            stat_file = next((p for k, p in entity.files.items()
                              if k != "entity_info" and str(p).endswith(".txt")), None)
            text = stat_file.read_text() if stat_file is not None and stat_file.is_file() else ""
            sections = [(h, ls) for h, ls in _sections(text, "## ")
                        if not h.lower().startswith("games played")]
            if not sections:
                body = " ".join(line.strip() for line in text.splitlines()
                                if line.strip() and not line.startswith("#"))
                rows.append((entity.season, name, "-", head + ("-", body)))
                continue
            for period, lines in sections:
                rows.append((entity.season, name, period, head + (period, " ".join(lines))))
        rows.sort(key=lambda r: r[:3])
        with open(path, "w") as f:
            f.write(_row(cols))
            for r in rows:
                f.write(_row(r[3]))
        return len(rows)

    def verify_build(self, out: Path) -> list[str]:
        problems = super().verify_build(out)
        tables = Path(out) / TREE / TABLES
        for name in ("games.tsv", "events.tsv", "game_team_stats.tsv", "game_player_stats.tsv",
                     "season_team_stats.tsv", "season_player_stats.tsv"):
            path = tables / name
            if not path.is_file():
                problems.append(f"missing table {path}")
                continue
            with open(path) as f:
                f.readline()
                if not f.readline().strip():
                    problems.append(f"table {name} has a header and no rows")
        return problems

    # ── query time ────────────────────────────────────────────────────────────

    def env_description(self) -> str:
        """The tables first — header and first row of each, read from this build — then the
        corpus's own description of the original tree, which is still present unchanged. Read
        once per attach: the prompt is assembled for every question."""
        cached = getattr(self, "_env_description", None)
        if cached is not None:
            return cached
        root = Path(self.backend.corpus_root) if getattr(self, "backend", None) else None
        parts = [TABLES_GUIDE]
        tables = root / TABLES if root is not None else None
        if tables is not None and tables.is_dir():
            for path in sorted(tables.glob("*.tsv")):
                with open(path) as f:
                    header = f.readline().rstrip("\n")
                    first = f.readline().rstrip("\n")
                rows = sum(1 for _ in open(path)) - 1
                size = path.stat().st_size / 1e6
                if len(first) > 600:
                    first = first[:600] + " …"
                parts.append(f"### {TABLES}/{path.name} ({rows:,} rows, {size:,.0f} MB)\n"
                             f"columns: {header.replace(chr(9), ' | ')}\n"
                             f"first row: {first.replace(chr(9), ' | ')}")
        parts.append("## The original tree (unchanged, beside tables/)\n\n"
                     + self.corpus_description("raw_files"))
        self._env_description = "\n\n".join(parts)
        return self._env_description


TABLES_GUIDE = """## tables/ — start here
Besides the original per-game files, the working directory holds `tables/`: tab-separated files
built from those same files, in which **every row carries its own context**. The first line of each
file is its header; every other line is one row.

- `games.tsv`: one row per game — date, season, season type, both teams, final score (with overtime
  and shootout handling), `winner`, `stat_periods` (the period sections present in the game's stats,
  e.g. overtime or shootout sections when the game had them), whether it has video and a report,
  and the score after the last recorded video event (`video_team1_score`, `video_team2_score`).
- `events.tsv`: every recorded video event, **once** (overlapping windows de-duplicated), ordered by
  date, game, period and video time. `clock` is the game clock remaining in the period, `team` the
  acting team when recorded, `team1_score`/`team2_score` the score after the event, `text` the
  event's description with player names and numbers.
- `game_team_stats.tsv` / `game_player_stats.tsv`: the game stat documents split into one row per
  game, period section and team (or player), `stats` holding that section's statistics verbatim.
- `season_team_stats.tsv` / `season_player_stats.tsv`: season documents (per-game averages by period
  section) one row per entity and period section; `games_played` is the averaging denominator.

Columns are tab-separated, so `awk -F'\\t'` and `cut -f` address them by number (count from 1 in
the header). A whole-corpus question is usually one pipeline over one table — filter rows with
`grep`/`awk`, project the columns you need, then `sort | uniq -c` — rather than a walk over game
directories. Count matching rows (`| wc -l`) before printing them. `events.tsv` is large: narrow
it with `grep` (fast) before handing it to `awk` or `sort` (slow over the whole file). Team1/team2
order does not mean home/away.

Each table's header and first row, as built:"""


# ── SQL over the same tables ──────────────────────────────────────────────────

DB_NAME = "tables.sqlite"

#: Columns stored as numbers rather than text, so comparisons and sums are numeric.
INTEGER_COLS = {"team1_score", "team2_score", "video_team1_score", "video_team2_score",
                "video_events", "games_played", "team_score", "opp_score", "seq", "period_num",
                "clock_s", "elapsed_s"}
REAL_COLS = {"video_second"}

#: Columns the `events` table has beyond the TSV's, computed while loading.
EVENT_EXTRA_COLS = ("seq", "period_num", "clock_s", "elapsed_s", "opp", "team_score", "opp_score")

INDEXES = (
    ("events", ("game_id", "seq")), ("events", ("season", "season_type")), ("events", ("team",)),
    ("events", ("date",)), ("games", ("game_id",)), ("games", ("date",)),
    ("game_team_stats", ("game_id",)), ("game_team_stats", ("team",)),
    ("game_player_stats", ("game_id",)), ("game_player_stats", ("player",)),
    ("season_team_stats", ("team",)), ("season_player_stats", ("player",)),
)


def _typed(col: str, value: str) -> Any:
    if value == "":
        return None
    if col in INTEGER_COLS:
        try:
            return int(value)
        except ValueError:
            return value
    if col in REAL_COLS:
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _clock_seconds(clock: str) -> int | None:
    m = re.match(r"^(\d+):(\d+)$", clock or "")
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def _period_number(label: str) -> int | None:
    m = re.search(r"(\d+)$", label or "")
    return int(m.group(1)) if m else None


def _regexp(pattern: str, value: Any) -> bool:
    if value is None:
        return False
    return re.search(pattern, str(value)) is not None


def _rx(value: Any, pattern: str, group: int = 0) -> Any:
    if value is None:
        return None
    m = re.search(pattern, str(value))
    if not m:
        return None
    try:
        return m.group(group)
    except IndexError:
        return None


def _rx_count(value: Any, pattern: str) -> int:
    return 0 if value is None else len(re.findall(pattern, str(value)))


def connect(path: Path) -> sqlite3.Connection:
    """A read-only connection with the regex helpers registered."""
    conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, check_same_thread=False)
    conn.create_function("regexp", 2, _regexp, deterministic=True)
    conn.create_function("rx", 2, _rx, deterministic=True)
    conn.create_function("rx", 3, _rx, deterministic=True)
    conn.create_function("rx_count", 2, _rx_count, deterministic=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


class SqlTool(Tool):
    name = "sql"
    description = (
        "Run one read-only SQLite query over the corpus tables (games, events, game_team_stats, "
        "game_player_stats, season_team_stats, season_player_stats — their columns are listed in "
        "the system prompt). Full SQLite: WITH/CTEs, JOINs, GROUP BY, HAVING, subqueries, and "
        "window functions such as LAG()/LEAD() OVER (PARTITION BY game_id ORDER BY seq) for 'the "
        "event before/after this one'. Regex helpers: `x REGEXP 'pat'` (true if the Python regex "
        "matches), `rx(x, 'pat')` (the first match, or NULL), `rx(x, 'pat', n)` (capture group n), "
        "`rx_count(x, 'pat')` (number of matches). LIKE is case-insensitive and faster than "
        "REGEXP. The query may span several lines. Returns the rows as tab-separated text with a "
        "header line; long results are cut, with the total row count reported — aggregate in SQL "
        "rather than reading raw rows."
    )
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "One SQL statement (SELECT or WITH … SELECT). Nothing can be written."},
    ]

    TIMEOUT_SECONDS = 60
    MAX_OUTPUT_CHARS = 20_000
    MAX_COUNTED_ROWS = 100_000

    def run(self, query: str = "", **_: Any) -> Any:
        root = self.backend.corpus_root
        if root is None:
            raise ToolError("no corpus root is attached")
        path = Path(root) / TABLES / DB_NAME
        if not path.is_file():
            raise ToolError(f"the database {TABLES}/{DB_NAME} is missing from this build")
        query = (query or "").strip().rstrip(";").strip()
        if not query:
            raise ToolError("give a query to run")
        conn = connect(path)
        timeout = self.settings.get("timeout", self.TIMEOUT_SECONDS)
        deadline = time.monotonic() + timeout
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20_000)
        try:
            cur = conn.execute(query)
            if cur.description is None:
                return "(the statement returned no rows)"
            header = [d[0] for d in cur.description]
            limit = self.settings.get("max_output_chars", self.MAX_OUTPUT_CHARS)
            lines = ["\t".join(header)]
            size, shown, total = len(lines[0]), 0, 0
            for row in cur:
                total += 1
                if size <= limit:
                    line = "\t".join("NULL" if v is None else _cell(v) for v in row)
                    size += len(line) + 1
                    if size <= limit:
                        lines.append(line)
                        shown += 1
                if total >= self.MAX_COUNTED_ROWS and size > limit:
                    break
        except sqlite3.OperationalError as failure:
            if "interrupted" in str(failure):
                raise ToolError(f"the query ran longer than {timeout}s and was "
                                f"stopped — filter earlier (LIKE before REGEXP, restrict by "
                                f"season or game) or aggregate in a CTE")
            raise ToolError(f"SQL error: {failure}")
        except sqlite3.Error as failure:
            raise ToolError(f"SQL error: {failure}")
        finally:
            conn.close()
        text = "\n".join(lines)
        if total == 0:
            return text + "\n(0 rows)"
        if shown < total:
            more = f"{total:,}+" if total >= self.MAX_COUNTED_ROWS else f"{total:,}"
            return (text + f"\n(output cut: showing {shown:,} of {more} rows — aggregate, add "
                    f"WHERE conditions, or use LIMIT/OFFSET)")
        return text + f"\n({total:,} rows)"


class SqlTables(ContextTables):
    """The context tables, also loaded into a read-only SQLite database queried by a `sql` tool."""

    name = "sql_context_tables"

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        yield from super().derive(records)
        self._write_db(self.build_dir / TREE / TABLES)

    def _write_db(self, tables: Path) -> None:
        path = tables / DB_NAME
        if path.exists():
            path.unlink()
        conn = sqlite3.connect(str(path))
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        counts = {}
        for tsv in sorted(tables.glob("*.tsv")):
            table = tsv.stem
            with open(tsv) as f:
                cols = f.readline().rstrip("\n").split("\t")
                extra = EVENT_EXTRA_COLS if table == "events" else ()
                all_cols = list(cols) + list(extra)
                decl = ", ".join(
                    f'"{c}" ' + ("INTEGER" if c in INTEGER_COLS else
                                 "REAL" if c in REAL_COLS else "TEXT") for c in all_cols)
                conn.execute(f'CREATE TABLE "{table}" ({decl})')
                marks = ", ".join("?" for _ in all_cols)
                insert = f'INSERT INTO "{table}" VALUES ({marks})'
                rows = (line.rstrip("\n").split("\t") for line in f)
                if table == "events":
                    rows = self._event_rows(cols, rows, self._clock_max(tsv, cols))
                batch: list[tuple[Any, ...]] = []
                n = 0
                for values in rows:
                    values = list(values) + [""] * (len(all_cols) - len(values))
                    batch.append(tuple(_typed(c, v) if isinstance(v, str) else v
                                       for c, v in zip(all_cols, values)))
                    if len(batch) >= 50_000:
                        conn.executemany(insert, batch)
                        n += len(batch)
                        batch = []
                if batch:
                    conn.executemany(insert, batch)
                    n += len(batch)
                counts[table] = n
            conn.commit()
        for table, cols in INDEXES:
            if table in counts:
                name = f"ix_{table}_{'_'.join(cols)}"
                conn.execute(f'CREATE INDEX "{name}" ON "{table}" ({", ".join(cols)})')
        conn.execute("ANALYZE")
        conn.commit()
        conn.close()
        self.notes["sql_rows"] = counts

    @staticmethod
    def _clock_max(tsv: Path, cols: list[str]) -> int:
        """The period length: the largest clock value the corpus records, read rather than
        assumed."""
        at = cols.index("clock")
        best = 0
        with open(tsv) as f:
            f.readline()
            for line in f:
                parts = line.split("\t")
                if len(parts) > at:
                    best = max(best, _clock_seconds(parts[at]) or 0)
        return best

    @staticmethod
    def _event_rows(cols: list[str], rows: Iterator[list[str]],
                    clock_max: int) -> Iterator[list[Any]]:
        """Each event row with its order in the game, numeric period and clock, elapsed regulation
        time, the opposing team, and the score from the acting team's side."""
        at = {c: i for i, c in enumerate(cols)}
        game, seq = None, 0
        for r in rows:
            r = r + [""] * (len(cols) - len(r))
            if r[at["game_id"]] != game:
                game, seq = r[at["game_id"]], 0
            seq += 1
            period = _period_number(r[at["period"]])
            clock = _clock_seconds(r[at["clock"]])
            elapsed = (period - 1) * clock_max + (clock_max - clock) \
                if period is not None and clock is not None else None
            team, t1, t2 = r[at["team"]], r[at["team1"]], r[at["team2"]]
            s1, s2 = _typed("team1_score", r[at["team1_score"]]), \
                _typed("team2_score", r[at["team2_score"]])
            opp = t2 if team == t1 else t1 if team == t2 else None
            mine = s1 if team == t1 else s2 if team == t2 else None
            theirs = s2 if team == t1 else s1 if team == t2 else None
            yield [_typed(c, v) for c, v in zip(cols, r)] + [seq, period, clock, elapsed, opp,
                                                              mine, theirs]

    def verify_build(self, out: Path) -> list[str]:
        problems = super().verify_build(out)
        path = Path(out) / TREE / TABLES / DB_NAME
        if not path.is_file():
            return problems + [f"missing database {path}"]
        try:
            conn = connect(path)
            for table in ("games", "events", "game_team_stats", "game_player_stats",
                          "season_team_stats", "season_player_stats"):
                if not conn.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone():
                    problems.append(f"database table {table} is empty")
            conn.close()
        except sqlite3.Error as failure:
            problems.append(f"database {path} cannot be read: {failure}")
        return problems

    def toolset(self) -> list[Any]:
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(["shell", SqlTool], self.backend,
                             settings=getattr(self, "tool_settings", {}))

    def env_description(self) -> str:
        """The SQL tables — columns, row count and first row of each, read from this build's
        database — then the corpus's own description of the original tree."""
        cached = getattr(self, "_env_description", None)
        if cached is not None:
            return cached
        root = Path(self.backend.corpus_root) if getattr(self, "backend", None) else None
        parts = [SQL_GUIDE]
        path = root / TABLES / DB_NAME if root is not None else None
        if path is not None and path.is_file():
            conn = connect(path)
            names = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite%' "
                "ORDER BY name")]
            for table in names:
                cols = [f"{r[1]} {r[2]}" for r in conn.execute(f'PRAGMA table_info("{table}")')]
                count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                first = conn.execute(f'SELECT * FROM "{table}" LIMIT 1').fetchone() or ()
                if table == "events":
                    first = conn.execute(
                        "SELECT * FROM events WHERE clock_s IS NOT NULL AND team IS NOT NULL "
                        "LIMIT 1 OFFSET 1").fetchone() or first
                shown = " | ".join("NULL" if v is None else _cell(v) for v in first)
                if len(shown) > 600:
                    shown = shown[:600] + " …"
                parts.append(f"### {table} ({count:,} rows)\ncolumns: {', '.join(cols)}\n"
                             f"example row: {shown}")
            conn.close()
        parts.append("## The original tree (unchanged, beside tables/)\n\n"
                     + self.corpus_description("raw_files"))
        self._env_description = "\n\n".join(parts)
        return self._env_description


SQL_GUIDE = """## The corpus as SQL tables — start here
You have two tools: `sql`, a read-only SQLite database built from the corpus, and `shell`, for the
original files. The database holds the same facts as the per-game files, flattened so that **every
row carries its own context** (game, date, season, season type, both teams, period):

- `games`: one row per game — date, season, season_type, both teams, final score, `winner`,
  `stat_periods` (the period sections present in the game's stats, e.g. overtime or shootout
  sections when the game had them), whether it has video and a report, and the score after the
  last recorded video event.
- `events`: every recorded video event, **once**, in game order. `seq` numbers a game's events in
  order (use it for ORDER BY and LAG/LEAD), `clock` / `clock_s` is the game clock remaining in the
  period, `period_num` the period number, `elapsed_s` the game time elapsed, `team` the acting team
  when recorded and `opp` the other one, `team1_score`/`team2_score` the score after the event and
  `team_score`/`opp_score` the same from the acting team's side, `text` the event description with
  player names and numbers.
- `game_team_stats` / `game_player_stats`: the game stat documents, one row per game, period section
  and team (or player); `stats` holds that section's statistics verbatim (extract numbers with rx).
- `season_team_stats` / `season_player_stats`: season documents (per-game averages by period
  section), one row per entity and period section; `games_played` is the averaging denominator.

Work in SQL: one query should filter, extract (`rx` with a capture group pulls a name or number out
of `text` or `stats`), and aggregate — rather than printing rows to read. Look at a few `text`
values for the kind of event you need before writing the pattern that extracts from it, and check
a pattern's coverage (how many rows it matches vs. how many it should) before trusting a count.
Team1/team2 order does not mean home/away. The same tables exist as TSV files under `tables/` for
the shell; the `shell` is also how to read game reports and other original documents.

Each table's columns, size and an example row, as built:"""


# ── who did what to whom: captions split into player roles ───────────────────

#: ` (#19)` after a player's name, when a game's captions carry numbers.
_NUMBER = re.compile(r" \(#(\d+)\)")
#: A sentence boundary in a caption once its names have been replaced by placeholders.
_SENTENCE = re.compile(r"\. (?=[A-Z\x00])")
#: A sentence's trailing location phrase: ` in the <Capitalised Words>`.
_PLACE = re.compile(r" in the ((?:[A-Z][\w-]*)(?: [A-Z][\w-]*)*)$")
_MARK = re.compile(r"\x00(\d+)\x00")

PLAYER = "<player>"
TEAM = "<team>"
SELF = "@"

EVENT_PLAYER_COLS = (
    ("game_id", "TEXT"), ("date", "TEXT"), ("season", "TEXT"), ("season_type", "TEXT"),
    ("seq", "INTEGER"), ("event_id", "TEXT"), ("period_num", "INTEGER"), ("clock", "TEXT"),
    ("clock_s", "INTEGER"), ("elapsed_s", "INTEGER"), ("mention", "INTEGER"),
    ("player", "TEXT"), ("number", "TEXT"), ("team", "TEXT"), ("opp", "TEXT"), ("role", "TEXT"),
    ("team_score", "INTEGER"), ("opp_score", "INTEGER"),
)
EVENT_ROLE_COLS = (("actor", "TEXT"), ("actor_number", "TEXT"), ("action", "TEXT"),
                   ("zone", "TEXT"), ("target", "TEXT"), ("target_team", "TEXT"),
                   ("notes", "TEXT"))
ROLE_INDEXES = (("event_players", ("player",)), ("event_players", ("role",)),
                ("event_players", ("game_id", "seq")), ("event_players", ("team", "season")),
                ("events", ("action",)), ("events", ("actor",)))


def _fallback_name(before: str) -> str:
    """The name that ends `before` when it is not on the game's roster: the trailing run of
    capitalised words since the last sentence break (an initial such as `J.T.` is not a break)."""
    cut = before.rfind(". ")
    while cut > 0 and before[cut - 1].isupper():
        cut = before.rfind(". ", 0, cut)
    words = (before[cut + 2:] if cut >= 0 else before).split(" ")
    run: list[str] = []
    for word in reversed(words):
        if not word or not word[0].isupper():
            break
        run.insert(0, word)
    return " ".join(run)


class CaptionParser:
    """Splits one game's event captions into who did what, using the names on that game's
    roster (and the jersey number after a name, when the captions carry one, for a name the
    roster lacks)."""

    def __init__(self, roster: dict[str, str], teams: Iterable[str]):
        self.roster = roster
        names = sorted((n for n in roster if n), key=len, reverse=True)
        self._names = re.compile(
            r"(?<![\w'-])(" + "|".join(re.escape(n) for n in names) + r")(?![\w'-])"
            r"(?: \(#(\d+)\))?") if names else None
        self.teams = sorted((t for t in teams if t), key=len, reverse=True)
        self.game_id: str | None = None

    def _mentions(self, text: str) -> tuple[str, list[tuple[str, str]]]:
        found: list[tuple[int, int, str, str]] = []
        if self._names is not None:
            found = [(m.start(), m.end(), m.group(1), m.group(2) or "")
                     for m in self._names.finditer(text)]
        spans = [(a, b) for a, b, _, _ in found]
        for m in _NUMBER.finditer(text):
            if any(a <= m.start() < b for a, b in spans):
                continue
            name = _fallback_name(text[:m.start()])
            if name:
                found.append((m.start() - len(name), m.end(), name, m.group(1)))
        found.sort()
        parts, people, pos = [], [], 0
        for start, end, name, number in found:
            if start < pos:
                continue
            parts += [text[pos:start], f"\x00{len(people)}\x00"]
            people.append((name, number))
            pos = end
        parts.append(text[pos:])
        return "".join(parts), people

    def parse(self, text: str) -> dict[str, Any]:
        """The players mentioned, each with the role pattern of the sentence naming it (`@` for
        that player, `<player>` for any other), and the event's main action, place and target."""
        acting_team = next((t for t in self.teams if text.startswith(t + " ")), None)
        if acting_team is not None:
            text = TEAM + text[len(acting_team):]
        template, people = self._mentions(text)
        sentences = _SENTENCE.split(template)
        main = sentences[0]
        place = _PLACE.search(main)
        roles: list[tuple[int, str]] = []
        notes: list[str] = []
        for sentence in sentences:
            ids = _MARK.findall(sentence)
            if not ids:
                notes.append(sentence)
                continue
            bare = _PLACE.sub("", sentence)
            for k in ids:
                roles.append((int(k), _MARK.sub(PLAYER, bare.replace(f"\x00{k}\x00", SELF))))
        in_main = [int(k) for k in _MARK.findall(main)]
        leads = bool(_MARK.match(main))
        return {
            "people": people, "roles": roles,
            "action": _MARK.sub(PLAYER, _PLACE.sub("", main)),
            "zone": place.group(1) if place else None,
            "actor": people[in_main[0]] if leads else None,
            "acting_team": acting_team,
            "target": people[in_main[1]] if leads and len(in_main) > 1 else
                      people[in_main[0]] if in_main and not leads else None,
            "notes": ". ".join(notes) or None,
        }


class RoleTables(SqlTables):
    """The SQL tables, with every event caption split into the players it names and the role
    each plays: an `event_players` table (one row per player per event, with that player's team
    and side of the score) and actor/action/target columns on `events`."""

    name = "sql_role_tables"

    def _write_db(self, tables: Path) -> None:
        super()._write_db(tables)
        conn = sqlite3.connect(str(tables / DB_NAME))
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        self._write_roles(conn)
        for table, cols in ROLE_INDEXES:
            conn.execute(f'CREATE INDEX "ix_{table}_{"_".join(cols)}" ON "{table}" '
                         f'({", ".join(cols)})')
        conn.execute("ANALYZE")
        conn.commit()
        conn.execute("VACUUM")
        conn.close()

    def _write_roles(self, conn: sqlite3.Connection) -> None:
        rosters: dict[str, dict[str, str]] = {}
        for game_id, team, player in conn.execute(
                "SELECT DISTINCT game_id, team, player FROM game_player_stats "
                "WHERE player IS NOT NULL AND player != ''"):
            rosters.setdefault(game_id, {}).setdefault(player, team)
        for col, kind in EVENT_ROLE_COLS:
            conn.execute(f'ALTER TABLE events ADD COLUMN "{col}" {kind}')
        conn.execute(f'CREATE TABLE event_players ('
                     f'{", ".join(f"{c} {k}" for c, k in EVENT_PLAYER_COLS)})')
        conn.execute("CREATE TABLE role_patterns (role TEXT, mentions INTEGER, example TEXT)")

        games = [r[0] for r in conn.execute("SELECT DISTINCT game_id FROM events")]
        parser = None
        updates: list[tuple[Any, ...]] = []
        players: list[tuple[Any, ...]] = []
        patterns: dict[str, list[Any]] = {}
        counts = {"events_with_players": 0, "mentions": 0, "mentions_off_roster": 0,
                  "teams_filled": 0}

        def flush() -> None:
            conn.executemany(
                "UPDATE events SET actor = ?, actor_number = ?, action = ?, zone = ?, target = ?, "
                "target_team = ?, notes = ?, team = coalesce(team, ?), "
                "opp = coalesce(opp, ?), team_score = coalesce(team_score, ?), "
                "opp_score = coalesce(opp_score, ?) WHERE rowid = ?", updates)
            marks = ", ".join("?" for _ in EVENT_PLAYER_COLS)
            conn.executemany(f"INSERT INTO event_players VALUES ({marks})", players)
            updates.clear()
            players.clear()

        rows = (row for game_id in games for row in conn.execute(
            "SELECT rowid, game_id, date, season, season_type, seq, event_id, period_num, clock, "
            "clock_s, elapsed_s, team1, team2, team1_score, team2_score, team, text "
            "FROM events WHERE game_id = ? ORDER BY seq", (game_id,)).fetchall())
        for (rowid, game_id, date, season, season_type, seq, event_id, period_num, clock,
             clock_s, elapsed_s, t1, t2, s1, s2, team, text) in rows:
            if parser is None or parser.game_id != game_id:
                parser = CaptionParser(rosters.get(game_id, {}), (t1, t2))
                parser.game_id = game_id
            parsed = parser.parse(text or "")
            roster = parser.roster

            def side(of: str | None) -> tuple[Any, Any, Any]:
                if of == t1:
                    return t2, s1, s2
                if of == t2:
                    return t1, s2, s1
                return None, None, None

            actor = parsed["actor"]
            acting = team or (roster.get(actor[0]) if actor else None) or parsed["acting_team"]
            if acting and not team:
                counts["teams_filled"] += 1
            target = parsed["target"]
            updates.append((
                actor[0] if actor else None, (actor[1] or None) if actor else None,
                parsed["action"], parsed["zone"], target[0] if target else None,
                roster.get(target[0]) if target else None, parsed["notes"],
                acting, *side(acting), rowid))
            if parsed["people"]:
                counts["events_with_players"] += 1
            for k, role in parsed["roles"]:
                name, number = parsed["people"][k]
                own = roster.get(name) or (acting if k == 0 and actor else None)
                counts["mentions"] += 1
                if name not in roster:
                    counts["mentions_off_roster"] += 1
                opp, mine, theirs = side(own)
                players.append((game_id, date, season, season_type, seq, event_id, period_num,
                                clock, clock_s, elapsed_s, k + 1, name, number or None, own, opp,
                                role, mine, theirs))
                entry = patterns.setdefault(role, [0, text])
                entry[0] += 1
            if len(players) >= 50_000:
                flush()
        flush()
        conn.executemany("INSERT INTO role_patterns VALUES (?, ?, ?)",
                         sorted(((r, n, ex) for r, (n, ex) in patterns.items()),
                                key=lambda r: -r[1]))
        conn.commit()
        counts["role_patterns"] = len(patterns)
        self.notes["roles"] = counts

    def verify_build(self, out: Path) -> list[str]:
        problems = super().verify_build(out)
        path = Path(out) / TREE / TABLES / DB_NAME
        if not path.is_file():
            return problems
        conn = connect(path)
        try:
            for table in ("event_players", "role_patterns"):
                if not conn.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone():
                    problems.append(f"database table {table} is empty")
            if not conn.execute("SELECT 1 FROM events WHERE actor IS NOT NULL LIMIT 1").fetchone():
                problems.append("no event has a parsed actor")
        except sqlite3.Error as failure:
            problems.append(f"database {path} cannot be read: {failure}")
        finally:
            conn.close()
        return problems

    def env_description(self) -> str:
        """The SQL tables as before, with the role guide and the role patterns this build found
        (most frequent first) placed ahead of the per-table listing."""
        cached = getattr(self, "_env_description", None)
        if cached is not None:
            return cached
        text = super().env_description()
        root = Path(self.backend.corpus_root) if getattr(self, "backend", None) else None
        path = root / TABLES / DB_NAME if root is not None else None
        lines = []
        if path is not None and path.is_file():
            conn = connect(path)
            try:
                lines = [f"{n:>9,}  {role}" for role, n in conn.execute(
                    "SELECT role, mentions FROM role_patterns WHERE mentions >= ? "
                    "ORDER BY mentions DESC", (ROLE_LIST_MIN,))]
            except sqlite3.Error:
                lines = []
            finally:
                conn.close()
        guide = ROLES_GUIDE + "\n" + "\n".join(lines) + "\n\n"
        self._env_description = text.replace(SQL_GUIDE, SQL_GUIDE.replace(
            "\nEach table's columns, size and an example row, as built:",
            "\n" + guide + "Each table's columns, size and an example row, as built:"))
        return self._env_description


#: Role patterns rarer than this are left out of the prompt; `role_patterns` lists them all.
ROLE_LIST_MIN = 3

ROLES_GUIDE = """### Who did what to whom: `event_players` and the role columns
Every event's description has also been split by the players it names. **Use these instead of
pulling names out of `text` with patterns.**

- `event_players`: one row per player named in an event — `game_id`, `seq` and `event_id` (join to
  `events` on game_id + seq), date/season/season_type, period and clock, `mention` (1 = first
  named), `player`, `number`, `team` (the player's own team in that game, from the game's roster)
  and `opp`, `team_score`/`opp_score` (the score **after** the event, from that player's side), and
  `role`: the sentence that names the player, with the player written `@`, any other player
  `<player>`, and the trailing "in the … Zone" dropped. Two players in one sentence get mirrored
  roles (one `@ … <player>`, the other `<player> … @`), so the actor and the player acted on are
  told apart by `role`, and players in later sentences of the same event (people credited or blamed
  for it, the other party in a foul) have roles of their own.
- `events` also has `actor` / `actor_number` (the player the description opens with), `action`
  (the opening sentence with players as `<player>` and teams as `<team>`, place dropped), `zone`,
  `target` / `target_team` (the other player in that sentence), and `notes` (sentences naming no
  player). `team` is filled from the roster where the log gave none.

To relate two people in the same event, join `event_players` to itself on (game_id, seq) and
choose each side by its `role`; to place an event in its game, use `seq` with LAG/LEAD or a join on
the same game. Choose the exact `role` strings from the list below (use `=` or a prefix `LIKE`
rather than REGEXP over `text`), and check counts against the event's `action` when unsure.

Every role pattern in this build with at least 3 player mentions, and how many it has (the table
`role_patterns` lists all of them, with an example description each):"""


# ── the scoring ledger: goals and game state as rows ──────────────────────────

#: An action template is a goal when the acting team's score rises by exactly one across it at
#: least this often (measured over the whole build: goal templates do so essentially always,
#: every other kind of event essentially never).
GOAL_SHARE = 0.5
#: A stat-sheet line's goal count, and a shootout's attempts and successes.
_STAT_GOALS = re.compile(r"(?:^|; )(\d+) goals(?:;|$)")
_STAT_SHOOTOUT = re.compile(r"shootout \[(\d+) attempts; (\d+) successes\]")

GOAL_COLS = (
    ("game_id", "TEXT"), ("date", "TEXT"), ("season", "TEXT"), ("season_type", "TEXT"),
    ("seq", "INTEGER"), ("event_id", "TEXT"), ("period_num", "INTEGER"), ("clock", "TEXT"),
    ("clock_s", "INTEGER"), ("elapsed_s", "INTEGER"), ("team", "TEXT"), ("opp", "TEXT"),
    ("scorer", "TEXT"), ("scorer_number", "TEXT"), ("shot", "TEXT"), ("goalie", "TEXT"),
    ("empty_net", "INTEGER"), ("assist1", "TEXT"), ("assist2", "TEXT"), ("blamed", "TEXT"),
    ("goalie_blamed", "INTEGER"), ("notes", "TEXT"),
    ("team_score_before", "INTEGER"), ("opp_score_before", "INTEGER"),
    ("team_score_after", "INTEGER"), ("opp_score_after", "INTEGER"),
    ("margin_before", "INTEGER"), ("state_before", "TEXT"), ("effect", "TEXT"),
    ("team_goal_no", "INTEGER"), ("scorer_goal_no", "INTEGER"), ("scorer_game_goals", "INTEGER"),
    ("secs_since_prev_goal", "INTEGER"), ("prev_goal_by", "TEXT"),
    ("team_final", "INTEGER"), ("opp_final", "INTEGER"), ("team_result", "TEXT"),
    ("decided_in", "TEXT"), ("game_winning", "INTEGER"), ("text", "TEXT"),
)
TEAM_GAME_COLS = (
    ("game_id", "TEXT"), ("date", "TEXT"), ("season", "TEXT"), ("season_type", "TEXT"),
    ("team", "TEXT"), ("opp", "TEXT"), ("side", "TEXT"),
    ("goals_p1", "INTEGER"), ("goals_p2", "INTEGER"), ("goals_p3", "INTEGER"),
    ("opp_goals_p1", "INTEGER"), ("opp_goals_p2", "INTEGER"), ("opp_goals_p3", "INTEGER"),
    ("margin_after_p1", "INTEGER"), ("margin_after_p2", "INTEGER"),
    ("margin_after_p3", "INTEGER"), ("goals_ot", "INTEGER"), ("opp_goals_ot", "INTEGER"),
    ("so_goals", "INTEGER"), ("so_attempts", "INTEGER"), ("opp_so_goals", "INTEGER"),
    ("opp_so_attempts", "INTEGER"), ("final_score", "INTEGER"), ("opp_final_score", "INTEGER"),
    ("result", "TEXT"), ("decided_in", "TEXT"), ("has_video", "TEXT"),
    ("video_goals", "INTEGER"), ("opp_video_goals", "INTEGER"),
    ("video_shows_all_reg_goals", "INTEGER"), ("max_lead", "INTEGER"),
    ("max_deficit", "INTEGER"), ("gwg_scorer", "TEXT"), ("gwg_period", "TEXT"),
)
SCORING_INDEXES = (("goals", ("game_id", "seq")), ("goals", ("scorer",)),
                   ("goals", ("goalie",)), ("goals", ("team", "season")),
                   ("goals", ("assist1",)), ("team_games", ("game_id",)),
                   ("team_games", ("team", "season")), ("events", ("is_goal",)))


def _stat_goals(stats: str | None) -> int:
    m = _STAT_GOALS.search(stats or "")
    return int(m.group(1)) if m else 0


def _state(margin: int | None) -> str | None:
    if margin is None:
        return None
    return "leading" if margin > 0 else "tied" if margin == 0 else "trailing"


def _effect(margin: int) -> str:
    """What a goal did to the game, from the scoring team's margin before it."""
    if margin == 0:
        return "go-ahead"
    if margin == -1:
        return "tying"
    return "cuts deficit" if margin < 0 else "extends lead"


def _shot_names(templates: list[str]) -> dict[str, str]:
    """Each goal template's shot: the template with the prefix every goal template shares, and
    the suffix every two-player goal template shares, removed — read from the templates found,
    not listed in advance."""
    if not templates:
        return {}
    prefix = os.path.commonprefix(templates)
    prefix = prefix[:prefix.rfind(" ") + 1] if " " in prefix else ""
    paired = [t[::-1] for t in templates if t.count(PLAYER) >= 2]
    suffix = os.path.commonprefix(paired)[::-1] if len(paired) > 1 else ""
    suffix = suffix[suffix.find(" "):] if " " in suffix else ""
    names = {}
    for t in templates:
        body = t[len(prefix):]
        if suffix and t.count(PLAYER) >= 2 and body.endswith(suffix):
            body = body[:-len(suffix)]
        names[t] = body.strip() or t
    return names


class ScoringTables(RoleTables):
    """The role tables, plus the scoring ledger: the score *before* every event, a `goals`
    table with what each goal did to the game, and a `team_games` table with each team's
    period-by-period scoring, how the game was decided and who scored the game-winning goal."""

    name = "sql_scoring_ledger"

    def _write_roles(self, conn: sqlite3.Connection) -> None:
        super()._write_roles(conn)
        self._write_scoring(conn)

    # ── build ─────────────────────────────────────────────────────────────────

    def _goal_actions(self, conn: sqlite3.Connection) -> list[str]:
        """The action templates across which the acting team's score rises by exactly one."""
        rows = conn.execute(
            "WITH e AS (SELECT action, team, team1, team2, team1_score s1, team2_score s2, "
            "coalesce(lag(team1_score) OVER w, 0) p1, coalesce(lag(team2_score) OVER w, 0) p2 "
            "FROM events WINDOW w AS (PARTITION BY game_id ORDER BY seq)) "
            "SELECT action, count(*), sum((team = team1 AND s1 = p1 + 1 AND s2 = p2) OR "
            "(team = team2 AND s2 = p2 + 1 AND s1 = p1)) FROM e WHERE action IS NOT NULL "
            "GROUP BY action").fetchall()
        return sorted(a for a, n, inc in rows if n and (inc or 0) / n >= GOAL_SHARE)

    def _game_sheets(self, conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
        """Per game: goals by team and period, shootout attempts and successes by team, and each
        player's goals (shootout excluded), all from the game stat documents."""
        sheets: dict[str, dict[str, Any]] = {}
        for game_id, period, team, stats in conn.execute(
                "SELECT game_id, period, team, stats FROM game_team_stats"):
            g = sheets.setdefault(game_id, {"goals": {}, "so": {}, "players": {}, "ot": {}})
            m = _STAT_SHOOTOUT.search(stats or "")
            if m:
                g["so"][team] = (int(m.group(1)), int(m.group(2)))
            else:
                g["goals"][(team, period)] = _stat_goals(stats)
        for game_id, period, team, player, stats in conn.execute(
                "SELECT game_id, period, team, player, stats FROM game_player_stats"):
            if _STAT_SHOOTOUT.search(stats or ""):
                continue
            n = _stat_goals(stats)
            if not n:
                continue
            g = sheets.setdefault(game_id, {"goals": {}, "so": {}, "players": {}, "ot": {}})
            g["players"][player] = g["players"].get(player, 0) + n
            if (_period_number(period) or 0) > 3 or not period.startswith("P"):
                g["ot"].setdefault(team, []).append(player)
        return sheets

    def _write_scoring(self, conn: sqlite3.Connection) -> None:
        goal_actions = self._goal_actions(conn)
        shots = _shot_names(goal_actions)
        sheets = self._game_sheets(conn)
        games = {r[0]: r for r in conn.execute(
            "SELECT game_id, date, season, season_type, team1, team2, team1_score, team2_score, "
            "has_video FROM games")}

        for col, kind in (("is_goal", "INTEGER"), ("team_score_before", "INTEGER"),
                          ("opp_score_before", "INTEGER"), ("margin_before", "INTEGER"),
                          ("state_before", "TEXT")):
            conn.execute(f'ALTER TABLE events ADD COLUMN "{col}" {kind}')
        conn.execute("CREATE TEMP TABLE goal_actions (action TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO goal_actions VALUES (?)", [(a,) for a in goal_actions])
        conn.execute(
            "UPDATE events SET is_goal = (action IN (SELECT action FROM goal_actions))")
        conn.execute(
            "UPDATE events SET team_score_before = team_score - is_goal, "
            "opp_score_before = opp_score, margin_before = team_score - is_goal - opp_score, "
            "state_before = CASE WHEN team_score - is_goal > opp_score THEN 'leading' "
            "WHEN team_score - is_goal = opp_score THEN 'tied' ELSE 'trailing' END "
            "WHERE team_score IS NOT NULL AND opp_score IS NOT NULL")

        # Who each goal credits beyond scorer and goaltender: the roles named in a goal's later
        # sentences, sorted into assists by order and blame by the words of the role itself.
        credit_roles: dict[str, str] = {}
        for (role,) in conn.execute(
                "SELECT DISTINCT p.role FROM event_players p JOIN events e "
                "ON e.game_id = p.game_id AND e.seq = p.seq WHERE e.is_goal = 1 "
                "AND p.role NOT LIKE ?", (f"%{PLAYER}%",)):
            low = role.lower()
            if "assist" in low and "first" in low:
                credit_roles[role] = "assist1"
            elif "assist" in low and "second" in low:
                credit_roles[role] = "assist2"
            elif "error" in low or "fault" in low or "blame" in low:
                credit_roles[role] = "blamed"
        credits: dict[tuple[str, int], dict[str, list[str]]] = {}
        for game_id, seq, player, role in conn.execute(
                "SELECT p.game_id, p.seq, p.player, p.role FROM event_players p JOIN events e "
                "ON e.game_id = p.game_id AND e.seq = p.seq WHERE e.is_goal = 1 "
                "ORDER BY p.game_id, p.seq, p.mention"):
            kind = credit_roles.get(role)
            if kind:
                credits.setdefault((game_id, seq), {}).setdefault(kind, []).append(player)

        conn.execute(f'CREATE TABLE goals ({", ".join(f"{c} {k}" for c, k in GOAL_COLS)})')
        goal_rows: list[tuple[Any, ...]] = []
        by_game: dict[str, list[dict[str, Any]]] = {}
        for (game_id, seq, event_id, period_num, clock, clock_s, elapsed_s, team, opp, actor,
             actor_number, action, target, notes, ts, os_, text) in conn.execute(
                "SELECT game_id, seq, event_id, period_num, clock, clock_s, elapsed_s, team, opp, "
                "actor, actor_number, action, target, notes, team_score, opp_score, text "
                "FROM events WHERE is_goal = 1 ORDER BY game_id, seq"):
            by_game.setdefault(game_id, []).append(dict(
                game_id=game_id, seq=seq, event_id=event_id, period_num=period_num, clock=clock,
                clock_s=clock_s, elapsed_s=elapsed_s, team=team, opp=opp, scorer=actor,
                scorer_number=actor_number, shot=shots.get(action, action), goalie=target,
                empty_net=0 if target else 1, notes=notes, team_score_after=ts,
                opp_score_after=os_, text=text, **{k: "; ".join(v) for k, v in
                                                   credits.get((game_id, seq), {}).items()}))

        conn.execute(f'CREATE TABLE team_games '
                     f'({", ".join(f"{c} {k}" for c, k in TEAM_GAME_COLS)})')
        team_rows: list[tuple[Any, ...]] = []
        counts = {"goal_actions": len(goal_actions), "goals": 0, "game_winning_in_video": 0,
                  "final_score_mismatch": 0, "games_video_complete": 0}
        for game_id, (_, date, season, season_type, t1, t2, f1, f2, has_video) in games.items():
            sheet = sheets.get(game_id, {"goals": {}, "so": {}, "players": {}, "ot": {}})
            goals = by_game.get(game_id, [])
            result = self._decide(sheet, t1, t2, f1, f2)
            if result["mismatch"]:
                counts["final_score_mismatch"] += 1
            final = {t1: f1, t2: f2}
            winner = result["winner"]
            seen_by: dict[str, int] = {}
            prev = None
            gwg = None
            for g in goals:
                team, opp = g["team"], g["opp"]
                margin = g["team_score_after"] - 1 - g["opp_score_after"]
                g["team_score_before"] = g["team_score_after"] - 1
                g["opp_score_before"] = g["opp_score_after"]
                g["margin_before"] = margin
                g["state_before"] = _state(margin)
                g["effect"] = _effect(margin)
                g["team_goal_no"] = g["team_score_after"]
                seen_by[g["scorer"]] = seen_by.get(g["scorer"], 0) + 1
                g["scorer_goal_no"] = seen_by[g["scorer"]]
                g["scorer_game_goals"] = sheet["players"].get(g["scorer"]) or None
                if prev is not None and g["elapsed_s"] is not None and \
                        prev["elapsed_s"] is not None:
                    g["secs_since_prev_goal"] = g["elapsed_s"] - prev["elapsed_s"]
                    g["prev_goal_by"] = "same team" if prev["team"] == team else "opponent"
                g["team_final"], g["opp_final"] = final.get(team), final.get(opp)
                g["team_result"] = None if winner is None else "W" if winner == team else "L"
                g["decided_in"] = result["decided_in"]
                g["game_winning"] = int(
                    winner == team and result["decided_in"] != "SO"
                    and g["opp_final"] is not None
                    and g["team_score_after"] == g["opp_final"] + 1)
                if g["game_winning"]:
                    gwg = g
                    counts["game_winning_in_video"] += 1
                g["goalie_blamed"] = int(bool(g["goalie"]) and g["goalie"] in
                                         (g.get("blamed") or "").split("; "))
                g.update(date=date, season=season, season_type=season_type)
                goal_rows.append(tuple(g.get(c) for c, _ in GOAL_COLS))
                prev = g
            counts["goals"] += len(goals)

            reg_complete = has_video == "yes" and all(
                sheet["goals"].get((t, p), 0) ==
                sum(1 for g in goals if g["team"] == t and g["period_num"] == int(p[1:]))
                for t in (t1, t2) for p in ("P1", "P2", "P3"))
            if reg_complete:
                counts["games_video_complete"] += 1
            for team, opp, side in ((t1, t2, "team1"), (t2, t1, "team2")):
                per = [sheet["goals"].get((team, p)) for p in ("P1", "P2", "P3")]
                oper = [sheet["goals"].get((opp, p)) for p in ("P1", "P2", "P3")]
                margins, run = [], 0
                for a, b in zip(per, oper):
                    run = None if run is None or (a is None and b is None) else \
                        run + (a or 0) - (b or 0)
                    margins.append(run)
                so = sheet["so"].get(team, (None, None))
                oso = sheet["so"].get(opp, (None, None))
                leads = [0] + [(g["team_score_after"] - g["opp_score_after"]) *
                               (1 if g["team"] == team else -1) for g in goals]
                gwg_scorer, gwg_period = None, None
                if winner == team and result["decided_in"] == "REG" and gwg is not None:
                    gwg_scorer, gwg_period = gwg["scorer"], f"P{gwg['period_num']}"
                elif winner == team and result["decided_in"] == "OT":
                    ot = sheet["ot"].get(team) or []
                    gwg_scorer = ot[0] if len(ot) == 1 else "; ".join(ot) or None
                    gwg_period = "OT"
                team_rows.append((
                    game_id, date, season, season_type, team, opp, side, *per, *oper, *margins,
                    result["ot"].get(team), result["ot"].get(opp), so[1], so[0], oso[1], oso[0],
                    final.get(team), final.get(opp),
                    None if winner is None else "W" if winner == team else "L",
                    result["decided_in"], has_video,
                    sum(1 for g in goals if g["team"] == team),
                    sum(1 for g in goals if g["team"] == opp),
                    int(reg_complete), max(leads) if goals else None,
                    -min(leads) if goals else None, gwg_scorer, gwg_period))

        conn.executemany(f"INSERT INTO goals VALUES ({', '.join('?' for _ in GOAL_COLS)})",
                         goal_rows)
        conn.executemany(f"INSERT INTO team_games VALUES "
                         f"({', '.join('?' for _ in TEAM_GAME_COLS)})", team_rows)
        for table, cols in SCORING_INDEXES:
            conn.execute(f'CREATE INDEX "ix_{table}_{"_".join(cols)}" ON "{table}" '
                         f'({", ".join(cols)})')
        conn.commit()
        counts["credit_roles"] = sorted(credit_roles.items())
        self.notes["scoring"] = counts

    @staticmethod
    def _decide(sheet: dict[str, Any], t1: str, t2: str, f1: Any, f2: Any) -> dict[str, Any]:
        """The winner and how the game was decided: in regulation, in overtime (goals in an
        overtime section) or by shootout (successes in a shootout section)."""
        ot = {t: sum(n for (team, p), n in sheet["goals"].items()
                     if team == t and not (p.startswith("P") and (_period_number(p) or 0) <= 3))
              for t in (t1, t2)}
        reg = {t: sum(n for (team, p), n in sheet["goals"].items()
                      if team == t and p in ("P1", "P2", "P3")) for t in (t1, t2)}
        so = {t: sheet["so"].get(t, (0, 0))[1] for t in (t1, t2)}
        winner = None
        if isinstance(f1, int) and isinstance(f2, int) and f1 != f2:
            winner = t1 if f1 > f2 else t2
        if sheet["so"] and so[t1] != so[t2]:
            decided = "SO"
        elif ot[t1] or ot[t2]:
            decided = "OT"
        elif sheet["goals"]:
            decided = "REG"
        else:
            decided = None
        expected = None
        if sheet["goals"]:
            expected = {t: reg[t] + ot[t] for t in (t1, t2)}
            if decided == "SO":
                expected[t1 if so[t1] > so[t2] else t2] += 1
        mismatch = expected is not None and (expected[t1], expected[t2]) != (f1, f2)
        return {"winner": winner, "decided_in": decided, "ot": ot, "mismatch": mismatch}

    def verify_build(self, out: Path) -> list[str]:
        problems = super().verify_build(out)
        path = Path(out) / TREE / TABLES / DB_NAME
        if not path.is_file():
            return problems
        conn = connect(path)
        try:
            for table in ("goals", "team_games"):
                if not conn.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone():
                    problems.append(f"database table {table} is empty")
            if not conn.execute("SELECT 1 FROM goals WHERE game_winning = 1 LIMIT 1").fetchone():
                problems.append("no goal is marked game-winning")
            if not conn.execute("SELECT 1 FROM goals WHERE assist1 IS NOT NULL LIMIT 1"
                                ).fetchone():
                problems.append("no goal has a primary assist")
        except sqlite3.Error as failure:
            problems.append(f"database {path} cannot be read: {failure}")
        finally:
            conn.close()
        return problems

    def env_description(self) -> str:
        """The role-table description, with the scoring guide placed ahead of the per-table
        listing (which now also lists `goals` and `team_games`)."""
        cached = getattr(self, "_env_description", None)
        if cached is not None:
            return cached
        text = super().env_description()
        marker = "\nEach table's columns, size and an example row, as built:"
        at = text.find(marker)
        if at >= 0:
            text = text[:at] + "\n" + SCORING_GUIDE + "\n" + text[at:]
        else:
            text = SCORING_GUIDE + "\n\n" + text
        self._env_description = text
        return text


SCORING_GUIDE = """### Game state and goals: `goals`, `team_games` and the `*_before` columns
Score columns named without `_before` (`team1_score`, `team2_score`, `team_score`, `opp_score`)
are the score **after** the event, so on a goal they already include that goal. For the state of
the game **at the moment of** an event — "while leading", "with his team trailing", "tying" or
"go-ahead" goals — use the `_before` columns, which the build computed for you:

- `events` also has `is_goal` (1 for the event of a goal), `team_score_before` /
  `opp_score_before`, `margin_before` (acting team minus opponent) and `state_before`
  (`leading` / `tied` / `trailing`), all from the acting team's side.
- `goals`: one row per goal shown in the footage (regulation only). `scorer`, `shot`, `goalie`
  (NULL and `empty_net` = 1 when no goaltender was beaten), `assist1` (primary) and `assist2`
  (secondary), `blamed` (players charged with an error leading to it, `; `-separated) and
  `goalie_blamed`, `notes` (the goaltender's view and position); `team_score_before` /
  `opp_score_before`, `margin_before`, `state_before`, and `effect` (`go-ahead`, `tying`,
  `extends lead`, `cuts deficit`); `team_goal_no` (the team's nth goal of the game), `scorer_goal_no`
  (his nth goal of the game in the footage) and `scorer_game_goals` (his goals in the whole game
  from the stat sheets, overtime included, shootout excluded — `>= 3` is a hat trick);
  `secs_since_prev_goal` and `prev_goal_by` (`same team` / `opponent`); the game's `team_final`,
  `opp_final`, `team_result` (W/L for the scoring team), `decided_in` (REG / OT / SO), and
  `game_winning` = 1 for the official game-winning goal (the winner's goal that put it one ahead of
  the loser's final total; a game decided by shootout has none, and in an overtime game it is the
  overtime goal, which is not in the footage). Join to `events`/`event_players` on (game_id, seq).
- `team_games`: two rows per game, one from each team's side — goals by period (`goals_p1..3`,
  `opp_goals_p1..3`, from the stat sheets), `margin_after_p1..3` (the lead after each period;
  negative = trailing), overtime goals, shootout goals and attempts, `final_score` /
  `opp_final_score`, `result` (W/L) and `decided_in` (REG / OT / SO — a W/L/OTL record counts an OT
  or SO loss as OTL), `video_goals` / `opp_video_goals` and `video_shows_all_reg_goals` (1 when the
  footage shows every regulation goal of both teams), `max_lead` / `max_deficit` (largest lead and
  deficit in the footage), and `gwg_scorer` / `gwg_period` (who scored the game-winning goal;
  P1–P3 from the footage, OT from the overtime stat sheet).
"""


# ── the game reports as searchable rows ───────────────────────────────────────

#: A line made only of capitals, digits, spaces and punctuation: a report's section heading.
_HEADING = re.compile(r"^[^a-z]*[A-Z][^a-z]*$")
#: A run of dashes alone on a line: what follows it is the wire service's footer, not the story.
_FOOTER = re.compile(r"^-{3,}\s*$")
#: A candidate sentence break: end punctuation (and a closing quote), space, then a capital,
#: digit or opening quote.
_BREAK = re.compile(r"[.!?][\"\u201d\u2019)]*\s+(?=[\"\u201c\u2018(]?[A-Z0-9])")
#: The word just before a full stop that is more likely an abbreviation or initial than the end of
#: a sentence: one to three letters starting with a capital (`J.`, `St.`, `Jan.`, `Jr.`).
_ABBREV = re.compile(r"(?:^|[\s(.])[A-Z][a-z]{0,2}\.$")

REPORT_COLS = (("game_id", "TEXT"), ("date", "TEXT"), ("season", "TEXT"),
               ("season_type", "TEXT"), ("team1", "TEXT"), ("team2", "TEXT"),
               ("para", "INTEGER"), ("sent", "INTEGER"), ("heading", "TEXT"), ("text", "TEXT"))
#: Shadow tables SQLite creates behind the full-text index; not for the agent.
_FTS_SHADOW = re.compile(r"^report_fts_\w+$")


def _sentences(paragraph: str) -> list[str]:
    """A paragraph split into sentences, keeping abbreviations and initials joined."""
    out, start = [], 0
    for m in _BREAK.finditer(paragraph):
        head = paragraph[start:m.start() + 1]
        if paragraph[m.start()] == "." and _ABBREV.search(head):
            continue
        piece = paragraph[start:m.end()].strip()
        if piece.strip(" ."):
            out.append(piece)
        start = m.end()
    tail = paragraph[start:].strip()
    if tail.strip(" ."):
        out.append(tail)
    return out


def _report_rows(text: str) -> Iterator[tuple[int, str, str]]:
    """(paragraph number, section heading, sentence) for one report, in reading order."""
    heading, para = "", 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if _FOOTER.match(line):
            break
        if len(line) <= 60 and _HEADING.match(line):
            heading = line.rstrip(":").strip()
            continue
        para += 1
        for sentence in _sentences(line):
            yield para, heading, sentence


class ReportTables(ScoringTables):
    """The scoring tables, plus every game report split into sentences — `report_sentences`, one
    row per sentence with its game's context — and `report_fts`, a full-text index over them
    (stemmed, accents folded, ranked by BM25), so a narrative fact can be found across all reports
    by ranked search instead of by guessing the exact words a grep needs."""

    name = "sql_report_search"

    def _write_db(self, tables: Path) -> None:
        super()._write_db(tables)
        conn = sqlite3.connect(str(tables / DB_NAME))
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        self._write_reports(conn)
        conn.commit()
        conn.close()

    def _write_reports(self, conn: sqlite3.Connection) -> None:
        cols = ", ".join(f"{c} {k}" for c, k in REPORT_COLS)
        conn.execute(f"CREATE TABLE report_sentences ({cols})")
        indexed = ", ".join(c if c == "text" else f"{c} UNINDEXED" for c, _ in REPORT_COLS)
        conn.execute(f"CREATE VIRTUAL TABLE report_fts USING fts5({indexed}, "
                     f"tokenize = 'porter unicode61 remove_diacritics 2')")
        marks = ", ".join("?" for _ in REPORT_COLS)
        games = sorted(((g.info.get("date") or "", g.game_id, g) for g in self.corpus.games()),
                       key=lambda g: (g[0], g[1]))
        counts = {"reports": 0, "sentences": 0, "games_without_report": 0}
        batch: list[tuple[Any, ...]] = []
        for date, game_id, game in games:
            report = game.files.get("espn_report")
            if report is None or not report.is_file():
                counts["games_without_report"] += 1
                continue
            info = game.info
            context = (game_id, date, info.get("season", game.season),
                       info.get("season_type", ""), info.get("team1", ""),
                       info.get("team2", ""))
            counts["reports"] += 1
            for n, (para, heading, sentence) in enumerate(_report_rows(report.read_text()), 1):
                batch.append(context + (para, n, heading or None, sentence))
            if len(batch) >= 20_000:
                conn.executemany(f"INSERT INTO report_sentences VALUES ({marks})", batch)
                conn.executemany(f"INSERT INTO report_fts VALUES ({marks})", batch)
                counts["sentences"] += len(batch)
                batch = []
        if batch:
            conn.executemany(f"INSERT INTO report_sentences VALUES ({marks})", batch)
            conn.executemany(f"INSERT INTO report_fts VALUES ({marks})", batch)
            counts["sentences"] += len(batch)
        conn.execute("CREATE INDEX ix_report_sentences_game_id_sent "
                     "ON report_sentences (game_id, sent)")
        conn.execute("INSERT INTO report_fts(report_fts) VALUES ('optimize')")
        conn.execute("ANALYZE report_sentences")
        conn.commit()
        self.notes["reports"] = counts

    def verify_build(self, out: Path) -> list[str]:
        problems = super().verify_build(out)
        path = Path(out) / TREE / TABLES / DB_NAME
        if not path.is_file():
            return problems
        conn = connect(path)
        try:
            row = conn.execute("SELECT text FROM report_sentences LIMIT 1").fetchone()
            if not row:
                problems.append("database table report_sentences is empty")
            else:
                word = next((w for w in re.findall(r"[A-Za-z]{4,}", row[0])), None)
                if word and not conn.execute(
                        "SELECT 1 FROM report_fts WHERE report_fts MATCH ? LIMIT 1",
                        (word,)).fetchone():
                    problems.append(f"full-text search for {word!r} found nothing")
        except sqlite3.Error as failure:
            problems.append(f"report tables in {path} cannot be read: {failure}")
        finally:
            conn.close()
        return problems

    def toolset(self) -> list[Any]:
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(["shell", ReportSqlTool], self.backend,
                             settings=getattr(self, "tool_settings", {}))

    def env_description(self) -> str:
        """The scoring-table description, with the report-search guide ahead of the per-table
        listing, the full-text index's internal tables left out of that listing, and the
        reports pointed to in the database rather than the shell."""
        cached = getattr(self, "_env_description", None)
        if cached is not None:
            return cached
        text = super().env_description()
        blocks = text.split("\n\n")
        blocks = [b for b in blocks
                  if not (b.startswith("### ") and _FTS_SHADOW.match(b[4:].split(" ", 1)[0]))]
        text = "\n\n".join(blocks)
        text = text.replace(
            "the `shell` is also how to read game reports and other original documents.",
            "game reports are in `report_sentences` / `report_fts` (below); the `shell` is for "
            "other original documents.")
        marker = "\nEach table's columns, size and an example row, as built:"
        at = text.find(marker)
        if at >= 0:
            text = text[:at] + "\n" + REPORT_GUIDE + "\n" + text[at:]
        else:
            text = REPORT_GUIDE + "\n\n" + text
        self._env_description = text
        return text


class ReportSqlTool(SqlTool):
    description = (
        "Run one read-only SQLite query over the corpus tables (games, events, event_players, "
        "goals, team_games, game_team_stats, game_player_stats, season_team_stats, "
        "season_player_stats, and the game reports as report_sentences with the full-text index "
        "report_fts — their columns are listed in the system prompt). Full SQLite: WITH/CTEs, "
        "JOINs, GROUP BY, HAVING, subqueries, and window functions such as LAG()/LEAD() OVER "
        "(PARTITION BY game_id ORDER BY seq) for 'the event before/after this one'. Full-text "
        "search: `SELECT date, team1, team2, game_id, text FROM report_fts WHERE report_fts MATCH "
        "'lights OR glass OR \"ice surface\"' ORDER BY rank LIMIT 30` (words are stemmed; quote "
        "phrases and anything with a hyphen or apostrophe; OR/AND/NOT in capitals; `word*` for a "
        "prefix; NEAR(a b, 8) for words close together). Regex helpers: `x REGEXP 'pat'` (true if "
        "the Python regex matches), `rx(x, 'pat')` (the first match, or NULL), `rx(x, 'pat', n)` "
        "(capture group n), `rx_count(x, 'pat')` (number of matches). LIKE is case-insensitive "
        "and faster than REGEXP. The query may span several lines. Returns the rows as "
        "tab-separated text with a header line; long results are cut, with the total row count "
        "reported — aggregate in SQL rather than reading raw rows."
    )

    def run(self, query: str = "", **kwargs: Any) -> Any:
        try:
            return super().run(query=query, **kwargs)
        except ToolError as failure:
            if "match" in (query or "").lower():
                raise ToolError(
                    f"{failure} — in a MATCH string put phrases and any word with a hyphen, "
                    f"apostrophe or other punctuation inside double quotes (\"four goal\"), "
                    f"write OR/AND/NOT in capitals, and use NEAR(a b, 8) rather than bare "
                    f"punctuation")
            raise


REPORT_GUIDE = """### Game reports: `report_sentences` and the full-text index `report_fts`
Every game's written report (the wire story: quotes, milestones, debuts, injuries and returns,
lineup changes, coaching moves, streaks, ceremonies, delays and other things the event log does not
record) is in the database, one row per sentence:

- `report_sentences`: `game_id`, `date`, `season`, `season_type`, `team1`, `team2`, `para` (the
  paragraph's number in the report), `sent` (the sentence's number), `heading` (the report section
  it sits under, NULL for the main story) and `text`. Read a whole report in order with
  `WHERE game_id = ? ORDER BY sent`, or the sentences around a hit with `sent BETWEEN n-3 AND n+3`.
- `report_fts`: the same rows and columns behind a full-text index — words are stemmed and accents
  folded ("flickered" finds "flicker", "Stutzle" finds "Stützle"). Query it with
  `WHERE report_fts MATCH '…' ORDER BY rank` (best match first) and a LIMIT; `bm25(report_fts)` is
  the score, `snippet(report_fts, 9, '[', ']', '…', 12)` a short excerpt of `text`. Join to `games`
  (or any table) on `game_id`, and filter by season or team in the same query.

To find which games a report mentions something in, search `report_fts` with several alternative
wordings joined by OR (the reports paraphrase: "pulled" / "replaced" / "chased", "delay" /
"stoppage" / "halted"), read the top-ranked hits, then confirm each candidate game by reading the
sentences around its hit. Ranked search returns the likeliest sentences first, so it does not flood
the way a broad grep does; when a query returns nothing useful, change the wording rather than
repeating it.
"""


# ── the stat sheets as numbers ────────────────────────────────────────────────

#: The four stat sheet tables, whose verbatim `stats` string becomes one numeric column per
#: statistic. Game sheets hold counts; season sheets hold per-game averages.
STAT_TABLES = ("game_player_stats", "game_team_stats", "season_player_stats", "season_team_stats")
#: A stat item: a number and its name, or a name and a bracketed group of items.
_STAT_NUMBER = re.compile(r"^(-?\d+(?:\.\d+)?)\s+(.+)$")
_STAT_GROUP = re.compile(r"^(.*?)\s*\[(.*)\]$", re.S)
STATS_INDEXES = (("game_player_stats", ("game_id",)), ("game_player_stats", ("player",)),
                 ("game_player_stats", ("team", "season")),
                 ("game_team_stats", ("game_id",)), ("game_team_stats", ("team", "season")),
                 ("season_team_stats", ("team",)), ("season_player_stats", ("player",)),
                 ("player_games", ("game_id",)), ("player_games", ("player",)),
                 ("player_games", ("team", "season")))


def _stat_items(text: str) -> list[str]:
    """`a; b [c; d]; e` split at the top level only."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == ";" and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def parse_stats(text: str | None, prefix: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...],
                                                                                   float | None]]:
    """(path, value) for every number in one stat string; nested groups extend the path. An item
    that is neither a number nor a group comes back with value None, so the build can report it."""
    for item in _stat_items(text or ""):
        m = _STAT_GROUP.match(item)
        if m:
            yield from parse_stats(m.group(2), prefix + (m.group(1).strip(),))
            continue
        m = _STAT_NUMBER.match(item)
        if m:
            yield prefix + (m.group(2).strip(),), float(m.group(1))
        else:
            yield prefix + (item,), None


def _snake(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "stat"


class StatTables(ReportTables):
    """The report tables, with the stat sheets parsed into numbers: one numeric column per
    statistic in every stat sheet table, an ordinal `period_num` and the opponent on the game
    sheets, each player's whole-game totals in `player_games`, and each team's whole-game totals
    added to `team_games`."""

    name = "sql_numeric_stats"

    def _write_db(self, tables: Path) -> None:
        super()._write_db(tables)
        conn = sqlite3.connect(str(tables / DB_NAME))
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        self._write_stats(conn)
        conn.execute("ANALYZE")
        conn.commit()
        conn.close()

    # ── build ─────────────────────────────────────────────────────────────────

    def _vocabulary(self, conn: sqlite3.Connection) -> dict[tuple[str, ...], str]:
        """Every statistic the sheets use, as path → column name, ordered top-level first and then
        by first appearance. A group whose only item is a total is named by the group alone."""
        seen: dict[tuple[str, ...], int] = {}
        children: dict[tuple[str, ...], set[str]] = {}
        unparsed: dict[str, int] = {}
        for table in STAT_TABLES:
            for (stats,) in conn.execute(f'SELECT stats FROM "{table}"'):
                for path, value in parse_stats(stats):
                    if value is None:
                        key = " / ".join(path)
                        unparsed[key] = unparsed.get(key, 0) + 1
                        continue
                    seen.setdefault(path, len(seen))
                    if len(path) > 1:
                        children.setdefault(path[:-1], set()).add(path[-1])
        paths = sorted(seen, key=lambda p: (len(p) > 1, p[0] if len(p) > 1 else "",
                                            seen[p]))
        taken = set()
        for table in STAT_TABLES + ("team_games",):
            taken.update(r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')
                         if r[1] != "stats")
        names: dict[tuple[str, ...], str] = {}
        for path in paths:
            parts = path
            if len(path) > 1 and children.get(path[:-1]) == {path[-1]} and \
                    path[:-1] not in seen:
                parts = path[:-1]
            name = _snake("_".join(parts))
            base, n = name, 2
            while name in taken:
                name, n = f"{base}_{n}", n + 1
            taken.add(name)
            names[path] = name
        self.notes["stat_columns"] = len(names)
        if unparsed:
            self.notes["stat_items_unparsed"] = sorted(unparsed.items(),
                                                       key=lambda kv: -kv[1])[:20]
        return names

    def _period_order(self, conn: sqlite3.Connection) -> dict[str, int | None]:
        """Period section label → ordinal: the numbered regular periods in order, then each
        numbered overtime after them; a section without a number (the shootout) has none."""
        rows: dict[str, int] = {}
        for (label, n) in conn.execute(
                "SELECT period, COUNT(*) FROM game_team_stats GROUP BY period"):
            if label:
                rows[label] = n
        numbered = {lab: _period_number(lab) for lab in rows}
        prefixes: dict[str, list[str]] = {}
        for lab, n in numbered.items():
            if n is not None:
                prefixes.setdefault(lab[: -len(str(n))], []).append(lab)
        # the regular periods are the sections every game has: the prefix with the most rows
        regular = max(prefixes, key=lambda p: sum(rows[lab] for lab in prefixes[p]),
                      default=None)
        reg_count = max((numbered[lab] for lab in prefixes.get(regular, [])), default=0)
        order: dict[str, int | None] = {}
        for lab, n in numbered.items():
            if n is None:
                order[lab] = None
            elif lab[: -len(str(n))] == regular:
                order[lab] = n
            else:
                order[lab] = reg_count + n
        self.notes["regular_periods"] = reg_count
        return order

    def _write_stats(self, conn: sqlite3.Connection) -> None:
        names = self._vocabulary(conn)
        stat_cols = list(names.values())
        periods = self._period_order(conn)
        counts: dict[str, Any] = {}
        for table in STAT_TABLES:
            game = table.startswith("game_")
            kind = "INTEGER" if game else "REAL"
            info = [r for r in conn.execute(f'PRAGMA table_info("{table}")')]
            context = [r[1] for r in info if r[1] != "stats"]
            ctx_decl = [f'"{r[1]}" {r[2] or "TEXT"}' for r in info if r[1] != "stats"]
            extra = ['"opp" TEXT', '"period_num" INTEGER'] if game else []
            decl = ", ".join(ctx_decl + extra + [f'"{c}" {kind} NOT NULL DEFAULT 0'
                                                for c in stat_cols])
            conn.execute(f'CREATE TABLE "{table}__n" ({decl})')
            at = {c: i for i, c in enumerate(context)}
            width = len(context) + len(extra) + len(stat_cols)
            insert = f'INSERT INTO "{table}__n" VALUES ({", ".join("?" for _ in range(width))})'
            index = {name: i for i, name in enumerate(stat_cols)}
            batch: list[tuple[Any, ...]] = []
            n = 0
            cols_sql = ", ".join(f'"{c}"' for c in context)
            for row in conn.execute(f'SELECT {cols_sql}, stats FROM "{table}"'):
                values = [0] * len(stat_cols)
                for path, value in parse_stats(row[-1]):
                    if value is None or path not in names:
                        continue
                    values[index[names[path]]] += int(value) if game and value.is_integer() \
                        else value
                ctx = list(row[:-1])
                if game:
                    team, t1, t2 = ctx[at["team"]], ctx[at["team1"]], ctx[at["team2"]]
                    opp = t2 if team == t1 else t1 if team == t2 else None
                    ctx += [opp, periods.get(ctx[at["period"]])]
                batch.append(tuple(ctx + values))
                if len(batch) >= 20_000:
                    conn.executemany(insert, batch)
                    n += len(batch)
                    batch = []
            if batch:
                conn.executemany(insert, batch)
                n += len(batch)
            conn.execute(f'DROP TABLE "{table}"')
            conn.execute(f'ALTER TABLE "{table}__n" RENAME TO "{table}"')
            counts[table] = n
        conn.commit()

        # Each player's whole game: every section summed (overtime included; the shootout section
        # only carries shootout counts, so it adds those and nothing else).
        sums = ", ".join(f'SUM("{c}") AS "{c}"' for c in stat_cols)
        conn.execute(
            "CREATE TABLE player_games AS SELECT game_id, date, season, season_type, team, opp, "
            "player, MAX(player_id) AS player_id, COUNT(*) AS sections, "
            f"{sums} FROM game_player_stats GROUP BY game_id, team, player "
            "ORDER BY date, game_id, team, player")
        counts["player_games"] = conn.execute("SELECT COUNT(*) FROM player_games").fetchone()[0]

        # Each team's whole game, beside its scoring ledger in `team_games`.
        for c in stat_cols:
            conn.execute(f'ALTER TABLE team_games ADD COLUMN "{c}" INTEGER')
        totals = ", ".join(f'SUM("{c}")' for c in stat_cols)
        rows = conn.execute(f"SELECT game_id, team, {totals} FROM game_team_stats "
                            "GROUP BY game_id, team").fetchall()
        sets = ", ".join(f'"{c}" = ?' for c in stat_cols)
        before = conn.total_changes
        conn.executemany(f"UPDATE team_games SET {sets} WHERE game_id = ? AND team = ?",
                         [tuple(r[2:]) + (r[0], r[1]) for r in rows])
        counts["team_games_filled"] = conn.total_changes - before
        counts["team_sheet_rows"] = len(rows)

        for table, cols in STATS_INDEXES:
            conn.execute(f'CREATE INDEX IF NOT EXISTS "ix_{table}_{"_".join(cols)}" '
                         f'ON "{table}" ({", ".join(cols)})')
        conn.commit()
        self.notes["stats"] = counts

    def verify_build(self, out: Path) -> list[str]:
        problems = super().verify_build(out)
        path = Path(out) / TREE / TABLES / DB_NAME
        if not path.is_file():
            return problems
        conn = connect(path)
        try:
            cols = {r[1] for r in conn.execute('PRAGMA table_info("player_games")')}
            if not cols:
                problems.append("database table player_games is missing")
            elif not conn.execute("SELECT 1 FROM player_games LIMIT 1").fetchone():
                problems.append("database table player_games is empty")
            if "stats" in {r[1] for r in conn.execute('PRAGMA table_info("game_player_stats")')}:
                problems.append("game_player_stats still holds verbatim stats")
        except sqlite3.Error as failure:
            problems.append(f"stat tables in {path} cannot be read: {failure}")
        finally:
            conn.close()
        return problems

    def toolset(self) -> list[Any]:
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(["shell", StatSqlTool], self.backend,
                             settings=getattr(self, "tool_settings", {}))

    # ── the description ──────────────────────────────────────────────────────

    def _stat_columns(self, conn: sqlite3.Connection) -> list[str]:
        """The stat columns, read back from the built table: everything after `period_num`."""
        cols = [r[1] for r in conn.execute('PRAGMA table_info("game_player_stats")')]
        return cols[cols.index("period_num") + 1:] if "period_num" in cols else []

    def env_description(self) -> str:
        """The report-table description, with the stat guide ahead of the per-table listing, the
        stat columns listed once (grouped by their prefix) rather than in every table, and the old
        advice to extract numbers from `stats` with rx replaced."""
        cached = getattr(self, "_env_description", None)
        if cached is not None:
            return cached
        text = super().env_description()
        root = Path(self.backend.corpus_root) if getattr(self, "backend", None) else None
        path = root / TABLES / DB_NAME if root is not None else None
        stat_cols: list[str] = []
        if path is not None and path.is_file():
            conn = connect(path)
            stat_cols = self._stat_columns(conn)
            conn.close()
        stat_set = set(stat_cols)
        blocks = text.split("\n\n")
        for i, block in enumerate(blocks):
            if not block.startswith("### "):
                continue
            lines = block.split("\n")
            if len(lines) < 2 or not lines[1].startswith("columns: "):
                continue
            cols = lines[1][len("columns: "):].split(", ")
            kept = [c for c in cols if c.split(" ")[0] not in stat_set]
            if len(kept) == len(cols):
                continue
            lines[1] = ("columns: " + ", ".join(kept) +
                        f", and the {len(cols) - len(kept)} stat columns")
            blocks[i] = "\n".join(lines[:2])
        text = "\n\n".join(blocks)
        text = text.replace(
            "- `game_team_stats` / `game_player_stats`: the game stat documents, one row per game, "
            "period section\n  and team (or player); `stats` holds that section's statistics "
            "verbatim (extract numbers with rx).\n- `season_team_stats` / `season_player_stats`: "
            "season documents (per-game averages by period\n  section), one row per entity and "
            "period section; `games_played` is the averaging denominator.",
            "- `game_team_stats` / `game_player_stats`, `player_games`, `team_games` and the "
            "season tables:\n  the stat sheets as numeric columns — see \"Stat sheets as "
            "numbers\" below.")
        text = text.replace("one query should filter, extract (`rx` with a capture group pulls "
                            "a name or number out\nof `text` or `stats`), and aggregate",
                            "one query should filter, extract (`rx` with a capture group pulls "
                            "a name or number out\nof `text`), and aggregate")
        marker = "\nEach table's columns, size and an example row, as built:"
        guide = STATS_GUIDE + "\n" + self._stat_listing(stat_cols)
        at = text.find(marker)
        if at >= 0:
            text = text[:at] + "\n" + guide + "\n" + text[at:]
        else:
            text = guide + "\n\n" + text
        self._env_description = text
        return text

    @staticmethod
    def _stat_listing(stat_cols: list[str]) -> str:
        """The stat column names, a prefix shared by three or more written once."""
        prefix_of: dict[str, str] = {}
        for depth in (4, 3, 2):
            heads: dict[str, list[str]] = {}
            for c in stat_cols:
                if c in prefix_of:
                    continue
                parts = c.split("_")
                if len(parts) > depth:
                    heads.setdefault("_".join(parts[:depth]), []).append(c)
            for head, members in heads.items():
                if len(members) >= 3:
                    for c in members:
                        prefix_of[c] = head
        lines, done = [], set()
        for c in stat_cols:
            head = prefix_of.get(c)
            if head is None:
                lines.append(f"`{c}`")
            elif head not in done:
                done.add(head)
                tails = [m[len(head) + 1:] for m in stat_cols if prefix_of.get(m) == head]
                lines.append(f"`{head}_*` ({', '.join(tails)})")
        return ("The stat columns (the same in every stat table): " + ", ".join(lines) + "."
                if stat_cols else "")


class StatSqlTool(ReportSqlTool):
    description = (
        "Run one read-only SQLite query over the corpus tables (games, events, event_players, "
        "goals, team_games, player_games, game_team_stats, game_player_stats, season_team_stats, "
        "season_player_stats, and the game reports as report_sentences with the full-text index "
        "report_fts — their columns are listed in the system prompt). Stat sheet values are "
        "numeric columns (0 when none was recorded): `SELECT player, SUM(goals + assists) FROM "
        "player_games WHERE season = '21-22' GROUP BY player`. Full SQLite: WITH/CTEs, "
        "JOINs, GROUP BY, HAVING, subqueries, and window functions such as LAG()/LEAD() OVER "
        "(PARTITION BY game_id ORDER BY seq) for 'the event before/after this one'. Full-text "
        "search: `SELECT date, team1, team2, game_id, text FROM report_fts WHERE report_fts MATCH "
        "'lights OR glass OR \"ice surface\"' ORDER BY rank LIMIT 30` (words are stemmed; quote "
        "phrases and anything with a hyphen or apostrophe; OR/AND/NOT in capitals; `word*` for a "
        "prefix; NEAR(a b, 8) for words close together). Regex helpers: `x REGEXP 'pat'` (true if "
        "the Python regex matches), `rx(x, 'pat')` (the first match, or NULL), `rx(x, 'pat', n)` "
        "(capture group n), `rx_count(x, 'pat')` (number of matches). LIKE is case-insensitive "
        "and faster than REGEXP. The query may span several lines. Returns the rows as "
        "tab-separated text with a header line; long results are cut, with the total row count "
        "reported — aggregate in SQL rather than reading raw rows."
    )


STATS_GUIDE = """### Stat sheets as numbers: `game_player_stats`, `game_team_stats`, `player_games`, `team_games`, season tables
Every statistic on the stat sheets is its own numeric column, the same set in every stat table
(listed below; a nested group such as shots or zones is flattened to `group_item`). A statistic the
sheet does not mention for that row is 0, never NULL, so arithmetic and SUM need no COALESCE.

- `game_player_stats` / `game_team_stats`: one row per game, period section and player (or team),
  with counts. `period` is the section label and `period_num` its order (regulation periods 1–3,
  overtimes after them, the shootout NULL — so `period_num <= 3` is regulation); `opp` is the
  other team. A player appears in a section only if he recorded something in it. Opponent's
  numbers for the same game and period: join on (game_id, period) with `b.team = a.opp`.
- `player_games`: one row per player per game — every section of that game summed (overtime and
  shootout counts included), with `sections` = how many sections he recorded something in. Season
  or career totals and per-game rates come from here: `SUM(goals + assists)` for points, `COUNT(*)`
  for games with a recorded stat line.
- `team_games` also carries every stat column for the team's whole game (all sections summed).
- `season_player_stats` / `season_team_stats`: the season documents — per-game averages per period
  section (rounded to 0.1, REAL) with `games_played`. For exact counts, sum the game tables instead.
Goaltending is in the same columns (`shots_on_goal_faced`, `saves`, `goals_allowed`), so which
goaltender faced shots in which period of a game is a filter on `game_player_stats`."""


# ─────────────────────────────────────────────────────────────────────────────
# Several independent calls in one turn
# ─────────────────────────────────────────────────────────────────────────────

#: How many calls of one reply run. Enough for a schema look plus a few probes, or both sides of a
#: comparison with its anchor; few enough that one turn's results stay readable together.
MAX_CALLS_PER_TURN = 4

#: Replaces the seed's "exactly ONE tool call" step, which is what this candidate changes.
ONE_CALL_STEP = "   - Execute exactly ONE tool call using the system's designated format.\n"
BATCH_STEP = f"""   - Make one tool call, or up to {MAX_CALLS_PER_TURN} tool calls in the same reply when none of them
     needs another's result: e.g. the columns of two tables, the fact the question states (a
     score, a date, a count) checked beside the main query, the same query for each side of a
     comparison, or a cheap version of each reading of an ambiguous term. All of them run this
     turn and each comes back as its own result. A call whose input depends on another call's
     output waits for the next turn.
"""


def _overflow_note(ran: int, skipped: list[dict]) -> str:
    """Appended to the last result when a reply carried more calls than run in one turn."""
    names = ", ".join(str(c.get("name")) for c in skipped) or "the rest"
    return (f"\n\nNote: you made {ran + len(skipped)} tool calls; at most {MAX_CALLS_PER_TURN} run "
            f"in one turn, so the first {ran} ran and {len(skipped)} ({names}) did not — make them "
            f"next turn if you still need them.")


class BatchLoop(QwenReactLoop):
    """The Qwen loop, except that up to `MAX_CALLS_PER_TURN` calls of one reply all run.

    Everything else is the base loop's: the final-turn warning, the reminders, the answer parsing,
    the skill placement. Each call's result goes back as its own `tool` message under the id the
    assistant message gave that call, which is the shape the chat template renders as consecutive
    `<tool_response>` blocks.
    """

    def _run(self, question: str, trajectory: list[Turn]) -> tuple[str, list[Turn]]:
        self.context.reset([{"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": question}])
        self._emit("request", {"system_prompt": self.system_prompt, "question": question,
                               "tools": self.schemas, "max_turns": self.max_turns,
                               "model": self.model, "generate": self.generate})
        answer = ""

        for turn in range(1, self.max_turns + 1):
            if turn == self.max_turns:
                self.context.add({"role": "user", "content": FINAL_TURN_WARNING, "turn": turn})
                trajectory.append(Turn(turn=turn, role="user", content=FINAL_TURN_WARNING,
                                       reason="the last turn"))
                self._emit("warning", trajectory[-1])

            status, messages, meta = self.context.fit()
            reply = self.call_server(_as_dicts(messages))
            content, calls = reply["content"], reply["calls"]

            if content == SERVER_UNAVAILABLE:
                trajectory.append(Turn(turn=turn, role="system", infrastructure=True,
                                       content="the model server could not be reached"))
                self._emit("infrastructure", trajectory[-1])
                return "", trajectory

            if content == SAID_NOTHING:
                trajectory.append(Turn(turn=turn, role="system", content="the model said nothing",
                                       reason="no content and no tool call"))
                self._emit("said_nothing", trajectory[-1])
                self.context.add({"role": "user", "content": NO_ACTION_REMINDER, "turn": turn})
                continue

            # Ids fixed once, so the assistant message and each tool reply name the same call.
            calls = [{**call, "id": call.get("id") or f"call_{turn}_{index}"}
                     for index, call in enumerate(calls, start=1)]
            record = Turn(turn=turn, role="assistant", content=content, usage=reply["usage"],
                          context=meta, context_status=status, tool_calls=calls,
                          finish_reason=reply["finish_reason"], reasoning=reply.get("reasoning", ""))
            self.context.add({"role": "assistant", "content": content, "turn": turn,
                              **({"reasoning_content": reply["reasoning"]}
                                 if reply.get("reasoning") else {}),
                              **({"tool_calls": _api_calls(calls)} if calls else {})})
            trajectory.append(record)
            self._emit("assistant", record)

            if calls:
                running, skipped = calls[:MAX_CALLS_PER_TURN], calls[MAX_CALLS_PER_TURN:]
                record["ignored_tool_calls"] = skipped
                for position, call in enumerate(running, start=1):
                    result = self._call_tool(call)
                    observation = result["output"]
                    if skipped and position == len(running):
                        observation += _overflow_note(len(running), skipped)
                        record["told_about_ignored"] = True
                    self.context.add({"role": "tool", "content": observation, "turn": turn,
                                      "tool_call_id": call["id"]})
                    record_tool = Turn(turn=turn, role="tool", call_index=position, **result)
                    body = self._activated_skill(call)
                    if body is not None:
                        record_tool["skill"] = call.get("arguments", {}).get("name")
                        record_tool["skill_loaded"] = self.context.extend_system(body)
                    trajectory.append(record_tool)
                    self._emit("tool", trajectory[-1])
                continue

            if reply["finish_reason"] == "length":
                trajectory.append(Turn(turn=turn, role="system", truncated=True,
                                       content="the reply hit the output token limit"))
                self._emit("truncated", trajectory[-1])
                self.context.add({"role": "user", "content": TRUNCATED_REMINDER, "turn": turn})
                continue

            if parsing.is_termination(content):
                answer = _answer_from(content)
                record["final"] = True
                break

            self.context.add({"role": "user", "content": NO_ACTION_REMINDER, "turn": turn})
            trajectory.append(Turn(turn=turn, role="user", content=NO_ACTION_REMINDER,
                                   reason="no tool call and no answer"))
            self._emit("reminder", trajectory[-1])
        else:
            trajectory.append(Turn(turn=self.max_turns, role="system",
                                   content="turn budget exhausted", exhausted=True))

        return answer, trajectory


assert ONE_CALL_STEP in SYSTEM_PROMPT, "the seed prompt's one-call step has changed"


class Candidate(RawFilesAgent):
    representation = StatTables
    system_prompt = SYSTEM_PROMPT.replace(
        "you reach it with a read-only shell.",
        "you reach it with a read-only SQL database built from those files and a read-only shell."
    ).replace(ONE_CALL_STEP, BATCH_STEP)

    #: The question's own wording as a test of the answer. Its author knew the answer, so "which
    #: player", "tied for", "how did it change", a stated score or date each say something true about
    #: it; a result that contradicts one of them comes from a wrong reading or a wrong filter.
    skills = {
        "presupposition_check": {
            "description": (
                "Activate on your first turn whenever the question asks which/who (one or several), "
                "for a most/least, a tie, a ranking, a change or sequence, a comparison or a "
                "record: turns what the question itself asserts into checks that your "
                "interpretation and your final answer must pass."),
            "body": """A question about a corpus is written by someone who already knows the answer, so its wording
carries facts about that answer. Use them to choose between readings and to catch a wrong result
before reporting it.

1. **List the presuppositions before searching.** Write down what the question asserts or implies:
   - Cardinality: "which player", "whose", "the team" mean exactly one; "which players", "tied",
     "two opponents", "the other two" fix or imply a count.
   - Answer type: a person, a team, a game, a number, a share, a record, an ordered sequence.
   - Extremes: "the most", "more than any other" mean a single leader unless a tie is stated;
     "tied for" means exactly that many share the top value.
   - Change: "how did X change from A to B" means something differs between the sides — sometimes
     the identity itself (a different player, opponent or team on each side), not only a number.
   - Stated facts: dates, scores, counts, names and orders given in the question are known-true
     anchors.
   - Scope: seasons, regular season or playoffs, regulation or overtime included, "available"
     games only, and every exclusion ("not counting ...", "excluding ...") is a filter to apply.
   - Ambiguous relations ("pairing", "against", "with", "after", "responsible"): write down each
     plausible reading.
2. **Reproduce the anchors first.** Locate the evidence for the facts the question states. If it
   does not reproduce a stated fact (the score, the count, the date, who did what), the
   definition or filter you are using is wrong; fix that before computing anything else.
3. **Choose a reading by testing it.** When a term has several readings, compute a cheap version of
   each and keep the one whose result satisfies the presuppositions — the asserted unique leader,
   the stated tie count, a change that actually happens, the stated number of items — and that
   makes every clause of the question meaningful.
4. **Audit the result before answering.** Check it against the list from step 1:
   - The number of items matches the cardinality. Many names for "which player", or one name for
     "which players" or "tied", means a filter is too loose or too strict.
   - The answer is the type asked for: a team is not an answer to "which opponent player".
   - A tie where none is asserted, or a single leader where a tie is asserted, means the counting
     rule is off: which events qualify, which games, regulation or not, the same occurrence
     counted twice.
   - "It did not change" as the answer to "how did it change" is almost always a wrong definition.
   - Every scope word and exclusion was applied, and every anchor was reproduced.
   - Implausible magnitudes — hundreds where a handful is implied, shares near 0% or 100% — usually
     mean double counting or a population wider than the question's.
   If a check fails, say which one, revise the reading or the filter, and recompute. Do not report
   a result that contradicts the question.
5. **Answer in the shape asked**: the entity type, the number of items, the order, with the
   figures that support it.""",
        },
    }

    def loop(self):
        """The batching loop for the Qwen-served family; any other family keeps its own loop."""
        family = FAMILIES.get(self.model_family)
        if family is not QwenReactLoop:
            return super().loop()
        return BatchLoop(model=self.model, client=self.client, tools=self.tools,
                         system_prompt=self.prompt(), generate=self.generate,
                         max_turns=self.max_turns,
                         on_event=self.log.event if self.log is not None else None,
                         **getattr(self, "loop_kwargs", {}))
