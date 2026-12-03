"""raw_files + flat tables: the corpus tree, unchanged, plus `tables/` — one TSV per kind of fact.

The seed's tree keeps every fact in a file per game, so anything spanning games (a season, a player's
appearances, every penalty in the footage) costs one read per game, and the turn budget runs out
first. This build lays the same facts out as joinable rows — a game, a team-half, a player-half, a
player-game, a video window — each carrying its league, season, date, teams and game id, so one
`awk`/`grep` over one file answers what took dozens of reads. Names and captions in the tables are
folded to plain ASCII so a search does not miss on an accent.

Every original file is still at its original path, so the corpus's own description stays true.

On top of that build, an `sql` tool: the same tables, and the game reports, loaded into a read-only
SQLite database the agent queries directly. Cross-game work — joins, per-group rates, game-state
splits — is one query rather than an awk one-liner that has to fit on one line, cannot keep an
intermediate file, and is debugged one refused or mis-split command at a time.

And a loop that spends the turn budget deliberately. Under the plain loop the agent could not see
how many turns it had left: answers that were right came by turn ~15, while a quarter of questions
searched to the last turn — where a final-turn tool call returned no answer at all — and those used
half of all tokens. Here every observation carries the turns left, a checkpoint at two thirds of the
budget asks for stock-taking and an answer if the evidence already supports one, an exact repeat of
an earlier call is not run again, and the last turn is offered no tools, so it can only answer.

And a conversation that does not carry every old output in full. Every turn re-sends everything
before it, and by turn 40 that is ~70k tokens, four fifths of the tool text coming from outputs over
5,000 characters — caption dumps and long query results the agent read once, drew its conclusion
from, and moved past. Here the model sees its three most recent tool outputs whole; an older output
longer than 4,000 characters is shown only up to its first 2,000, with a note saying how much is
hidden and that re-running the call brings it back (the repeat guard lets such a call run again).
The stored history, and so the trajectory, keeps everything; only the view sent to the model shrinks.

And a turn may carry several lookups. The plain loop runs only the first call of a reply and drops
the rest, so each independent fact — a query per game, a table query beside a recap read — costs a
turn, and every turn re-sends the whole conversation. Here up to `MAX_CALLS_PER_TURN` calls in one
reply all run, in order, each answered by its own observation, and the prompt says that independent
lookups belong in one reply while a call that needs another's output waits for the next turn. The
compaction above counts by what the model has had a turn to read: every output of the latest turn
stays whole, however many the batch held, so a batch is never cut before it has been seen.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Iterable, Iterator

from evosearch.harness import parsing
from evosearch.harness.context import ContextManager, content_of, role_of
from evosearch.harness.react import QwenReactLoop
from evosearch.harness.react.base import (FINAL_TURN_WARNING, NO_ACTION_REMINDER, SAID_NOTHING,
                                          SERVER_UNAVAILABLE, TRUNCATED_REMINDER, Reply, Turn,
                                          _answer_from, _api_calls, _as_dicts)
from evosearch.ingest.records import Record
from evosearch.representations.raw_files import RawFiles
from evosearch.representations.raw_files.agent import SYSTEM_PROMPT, RawFilesAgent
from evosearch.representations.raw_files.build import TREE
from evosearch.tools.base import Tool, ToolError
from evosearch.tools.registry import build_toolset

TABLES = "tables"
GUIDE = "README.txt"

# Letters Unicode does not decompose into a base letter plus an accent.
_UNDECOMPOSED = str.maketrans({"Ł": "L", "ł": "l", "Ø": "O", "ø": "o", "Đ": "D", "đ": "d",
                               "ß": "ss", "Æ": "AE", "æ": "ae", "Œ": "OE", "œ": "oe", "ı": "i",
                               "Þ": "Th", "þ": "th", "Ð": "D", "ð": "d"})


def fold(text: str) -> str:
    """Accent-free, single-line, tab-free text."""
    text = unicodedata.normalize("NFKD", (text or "").translate(_UNDECOMPOSED))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip()


_ITEM_SPLIT = re.compile(r",\s*(?![^()\[\]]*[)\]])")
_ITEM = re.compile(r"^(\d+(?:\.\d+)?)(?:/(\d+(?:\.\d+)?))?\s+([A-Za-z][A-Za-z ]*?)\s*(?:\((.*)\))?$")
_SUB = re.compile(r"^(\d+(?:\.\d+)?)\s+([A-Za-z][A-Za-z ]*)$")
_POSITIONS = re.compile(r"positions\s*\[([^\]]*)\]")
_ZONES = re.compile(r"Zones:\s*\[([^\]]*)\]")


def _num(s: str):
    v = float(s)
    return int(v) if v.is_integer() else v


def parse_stats(text: str) -> tuple[dict, str, str, str]:
    """`N label`, `a/b label` and `N label (M sub, P%)` items as columns; positions; goal and shot
    zones. `a/b label` gives `label_ok` = a (completed/won) and `label` = b (attempted)."""
    stats: dict = {}
    pos = _POSITIONS.search(text)
    zones = _ZONES.search(text)
    head = text
    for m in (pos, zones):
        if m:
            head = head.replace(m.group(0), "")
    for item in _ITEM_SPLIT.split(head):
        item = item.strip().rstrip(",").strip()
        m = _ITEM.match(item)
        if not m:
            continue
        a, b, label, paren = m.groups()
        key = label.strip().replace(" ", "_")
        if b is not None:
            stats[f"{key}_ok"] = _num(a)
            stats[key] = _num(b)
        else:
            stats[key] = _num(a)
        for sub in (paren or "").split(","):
            sm = _SUB.match(sub.strip())
            if sm:
                stats[f"{key}_{sm.group(2).strip().replace(' ', '_')}"] = _num(sm.group(1))
    goal_zones, shot_zones = [], []
    if zones:
        for part in zones.group(1).split(";"):
            if ":" not in part:
                continue
            zone, counts = part.rsplit(":", 1)
            for c in counts.split("/"):
                c = c.strip()
                if c.endswith("G"):
                    goal_zones.append(f"{zone.strip()}={c[:-1]}")
                elif c.endswith("S"):
                    shot_zones.append(f"{zone.strip()}={c[:-1]}")
    return stats, (pos.group(1).strip() if pos else ""), "; ".join(goal_zones), "; ".join(shot_zones)


def parse_stat_file(path: Path, player_level: bool) -> list[dict]:
    """One dict per (half, team[, player]) line of a game_stat_* file."""
    rows, half, team = [], "", ""
    if not path or not path.is_file():
        return rows
    for line in path.read_text(errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("# ") or s.lower().startswith("zone stat"):
            continue
        if s.startswith("### "):
            team = s[4:].strip()
            continue
        if s.startswith("## "):
            label = s[3:].strip()
            m = re.match(r"(\d+)", label)
            half = m.group(1) if m else label
            continue
        if ": " not in s:
            continue
        name, rest = s.split(": ", 1)
        stats, positions, gz, sz = parse_stats(rest)
        row = {"half": half, "stats": stats, "positions": positions, "goal_zones": gz,
               "shot_zones": sz}
        if player_level:
            row.update(team=team, player=name.strip())
        else:
            row.update(team=name.strip())
        rows.append(row)
    return rows


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return fold(str(v))


def write_tsv(path: Path, columns: list[str], rows: Iterable[dict]) -> int:
    n = 0
    with path.open("w") as f:
        f.write("\t".join(columns) + "\n")
        for r in rows:
            f.write("\t".join(_cell(r.get(c)) for c in columns) + "\n")
            n += 1
    return n


def _ordered_keys(rows: Iterable[dict], field: str) -> list[str]:
    seen: dict[str, None] = {}
    for r in rows:
        for k in r[field]:
            seen.setdefault(k, None)
    return list(seen)


def _link_tree(src: Path, dst: Path) -> None:
    """Every source file at its own path under `dst`: hard-linked where possible, else copied, so
    `find -type f` and `grep -r` see them as ordinary files."""
    for dirpath, dirnames, filenames in os.walk(src, followlinks=True):
        rel = Path(dirpath).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in filenames:
            s, d = Path(dirpath) / name, dst / rel / name
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)


class TabledFiles(RawFiles):
    """The corpus tree plus `tables/`: games, team halves, player halves, player games, players,
    teams and video-window captions, one row each, with a column guide."""

    name = "raw_files_tables"

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        yield from records
        self._lay_out(self.build_dir / TREE)

    def _lay_out(self, tree: Path) -> None:
        corpus = self.corpus
        if tree.exists():
            shutil.rmtree(tree)
        _link_tree(corpus.root, tree)
        out = tree / TABLES
        out.mkdir(parents=True, exist_ok=True)

        games, team_rows, player_rows, captions = [], [], [], []
        for game in sorted(corpus.games(), key=lambda g: (g.info.get("date", ""), g.game_id)):
            info = game.info
            home, away = info.get("team1", ""), info.get("team2", "")
            ctx = {"league": game.league, "season": game.season, "date": info.get("date", ""),
                   "game_id": game.game_id}
            hs, as_ = info.get("team1_score"), info.get("team2_score")

            def side(team: str):
                if team == home:
                    return "H", away, hs, as_
                if team == away:
                    return "A", home, as_, hs
                return "", "", None, None

            def result(gf, ga):
                if gf is None or ga is None:
                    return ""
                return "W" if gf > ga else ("L" if gf < ga else "D")

            trows = parse_stat_file(game.files.get("game_stat_team"), False)
            ht = {r["team"]: r["stats"].get("goals", 0) for r in trows if r["half"] == "1"}
            half_goals = {(r["team"], r["half"]): r["stats"].get("goals", 0) for r in trows}
            for r in trows:
                venue, opp, gf, ga = side(r["team"])
                team_rows.append({**ctx, "team": r["team"], "opponent": opp, "venue": venue,
                                  "half": r["half"], "stats": r["stats"],
                                  "goal_zones": r["goal_zones"], "shot_zones": r["shot_zones"]})

            prows = parse_stat_file(game.files.get("game_stat_player"), True)
            for r in prows:
                venue, opp, gf, ga = side(r["team"])
                player_rows.append({**ctx, "team": r["team"], "opponent": opp, "venue": venue,
                                    "result": result(gf, ga), "team_goals": gf, "opp_goals": ga,
                                    "half": r["half"],
                                    "team_half_goals": half_goals.get((r["team"], r["half"])),
                                    "opp_half_goals": half_goals.get((opp, r["half"])),
                                    "player": r["player"], "positions": r["positions"], "stats": r["stats"],
                                    "goal_zones": r["goal_zones"], "shot_zones": r["shot_zones"]})

            files = game.files
            games.append({**ctx, "season_type": info.get("season_type", ""), "home": home,
                          "away": away, "home_goals": hs, "away_goals": as_,
                          "ht_home_goals": ht.get(home, 0) if trows else None,
                          "ht_away_goals": ht.get(away, 0) if trows else None,
                          "result": {"W": "H", "L": "A", "D": "D"}.get(result(hs, as_), ""),
                          "has_video": "1" if "clips_metadata" in files else "0",
                          "has_report": "1" if "espn_report" in files else "0",
                          "dir": str(Path(files["game_info"]).parent.parent.relative_to(corpus.root))})

            clips = files.get("clips_metadata")
            if clips and Path(clips).is_file():
                windows = json.loads(Path(clips).read_text()).get("windows", {})
                ordered = sorted(windows.values(), key=lambda w: (
                    w.get("period") or 0, (w.get("video_window") or {}).get("start") or 0))
                for w in ordered:
                    meta = w.get("metadata") or {}
                    clock = meta.get("game_clock_window") or {}
                    texts = [e.get("caption", "") for e in (meta.get("events") or {}).values()]
                    status = w.get("caption_status", "")
                    text = " ".join(t for t in texts if t) or w.get("failure_reason", "")
                    captions.append({**ctx, "home": home, "away": away,
                                     "window_id": w.get("window_id", ""),
                                     "period": w.get("period", ""),
                                     "start_elapsed": clock.get("start_elapsed", ""),
                                     "end_elapsed": clock.get("end_elapsed", ""),
                                     "status": status, "caption": text})

        # Player games: the halves of one player in one game, summed.
        merged: dict[tuple, dict] = {}
        for r in player_rows:
            key = (r["game_id"], r["team"], r["player"])
            g = merged.get(key)
            if g is None:
                g = merged[key] = {k: r[k] for k in ("league", "season", "date", "game_id", "team",
                                                    "opponent", "venue", "result", "team_goals",
                                                    "opp_goals", "player")}
                g.update(halves=[], stats={}, positions_1h="", positions_2h="", goal_zones=[])
            g["halves"].append(r["half"])
            if r["half"] == "1":
                g["positions_1h"] = r["positions"]
            elif r["half"] == "2":
                g["positions_2h"] = r["positions"]
            if r["goal_zones"]:
                g["goal_zones"].append(f"h{r['half']}: {r['goal_zones']}")
            for k, v in r["stats"].items():
                g["stats"][k] = g["stats"].get(k, 0) + v
        player_games = []
        for g in merged.values():
            g["halves"] = "+".join(sorted(set(g["halves"])))
            g["goal_zones"] = " | ".join(g["goal_zones"])
            player_games.append(g)

        def flat(rows):
            for r in rows:
                yield {**{k: v for k, v in r.items() if k != "stats"}, **r.get("stats", {})}

        guide: list[str] = []
        counts = {}
        columns: dict[str, list[str]] = {}

        def table(fname, cols, rows, what):
            columns[fname] = cols
            counts[fname] = write_tsv(out / fname, cols, flat(rows))
            guide.append(f"{TABLES}/{fname} — {what} ({counts[fname]:,} rows)")
            guide.append("    " + " ".join(f"{i}:{c}" for i, c in enumerate(cols, 1)))

        table("games.tsv", ["league", "season", "date", "game_id", "season_type", "home", "away",
                            "home_goals", "away_goals", "ht_home_goals", "ht_away_goals",
                            "result", "has_video", "has_report", "dir"],
              games, "one row per game; result H/D/A; ht_* = first-half goals; dir = the "
                           "game's directory")
        tkeys = _ordered_keys(team_rows, "stats")
        table("team_halves.tsv", ["league", "season", "date", "game_id", "team", "opponent",
                                  "venue", "half"] + tkeys + ["goal_zones", "shot_zones"],
              team_rows, "one row per team per half (venue H/A)")
        pkeys = _ordered_keys(player_rows, "stats")
        table("player_halves.tsv", ["league", "season", "date", "game_id", "team", "opponent",
                                    "venue", "result", "team_goals", "opp_goals", "half",
                                    "team_half_goals", "opp_half_goals", "player",
                                    "positions"] + pkeys + ["goal_zones", "shot_zones"],
              player_rows, "one row per player per half they appear in a box score; result "
                           "W/D/L and team/opp_goals are full-time, *_half_goals are that half's")
        gkeys = [k for k in pkeys if any(k in g["stats"] for g in player_games)]
        table("player_games.tsv", ["league", "season", "date", "game_id", "team", "opponent",
                                   "venue", "result", "team_goals", "opp_goals", "player",
                                   "halves", "positions_1h", "positions_2h"] + gkeys
              + ["goal_zones"],
              player_games, "one row per player per game, halves summed; halves = 1, 2 or "
                                "1+2 (the halves they appear in); positions in listed order")

        players, teams = [], []
        for ent in corpus.season_players():
            i = ent.info
            players.append({"league": ent.id_league or "", "season": ent.season,
                            "player_id": ent.entity_id, "name": i.get("entity_name", ""),
                            "teams": "; ".join(t.get("team_name", "") for t in i.get("teams") or []),
                            "games_played": i.get("games_played", ""),
                            "dir": str(Path(ent._info_path).parent.parent.relative_to(corpus.root))})
        for ent in corpus.season_teams():
            i = ent.info
            teams.append({"league": ent.id_league or "", "season": ent.season,
                          "team_id": ent.entity_id, "name": i.get("entity_name", ""),
                          "games_played": i.get("games_played", ""),
                          "dir": str(Path(ent._info_path).parent.parent.relative_to(corpus.root))})
        table("players.tsv", ["league", "season", "player_id", "name", "teams", "games_played",
                              "dir"], players, "one row per player-season record")
        table("teams.tsv", ["league", "season", "team_id", "name", "games_played", "dir"], teams,
              "one row per team-season record")
        table("captions.tsv", ["league", "season", "date", "game_id", "home", "away", "window_id",
                               "period", "start_elapsed", "end_elapsed", "status", "caption"],
              captions, "one row per video window, in match order; caption is the window's "
                              "generated caption (or the failure reason when status is not ok); "
                              "consecutive windows overlap")

        pg = columns["player_games.tsv"]
        season, player = pg.index("season") + 1, pg.index("player") + 1
        # The example names a player from the data, preferring one whose name carries an accent.
        names = [r["player"] for r in player_games]
        accented = next((n for n in names if fold(n) != n), names[0] if names else "Name")
        example = next((r for r in player_games if r["player"] == accented), {})
        surname, raw_surname = fold(accented).split(" ")[-1], accented.split(" ")[-1]
        head = [
            "[Tables] `tables/` holds the same facts as the per-game files, flattened into "
            "tab-separated tables with a header row: every row carries its league, season, date "
            "(YYYY-MM-DD) and game_id, rows are in date order, and text is ASCII with accents "
            f"removed (search '{surname}', not '{raw_surname}'; player names are as the box "
            "scores write them, often an initial and a surname). For anything spanning several games — a "
            "season, a player's or a team's appearances, every caption mentioning something — "
            "query one table with one command instead of reading game files one by one, e.g. "
            f"`awk -F'\\t' '${season}==\"{example.get('season', '')}\" && ${player} ~ /{surname}/' "
            f"tables/player_games.tsv | cut -f3-{player + 3}` "
            "or `grep -i 'first phrase' tables/captions.tsv | grep -ic 'second phrase'`. Count rows with "
            "`wc -l` or `awk ... END{print n}` before printing many. Stat columns: `x_ok` = "
            "completed/won and `x` = attempted for items given as a/b; an empty cell is zero. "
            "Columns, numbered for awk:",
        ]
        (out / GUIDE).write_text("\n".join(head + guide) + "\n")
        self.notes["tables"] = counts

    def env_description(self) -> str:
        """The corpus's own description — every file it names is still at its path — followed by
        the tables' guide, read from the tree the shell runs in so it describes this build."""
        base = self.corpus_description("raw_files")
        root = getattr(getattr(self, "backend", None), "corpus_root", None)
        guide = Path(root) / TABLES / GUIDE if root else None
        if guide and guide.is_file():
            return base.rstrip() + "\n\n" + guide.read_text()
        return base


# ── the tables as a database ──────────────────────────────────────────────────

#: Tables whose numeric cells are per-half or per-game counts, where the TSV leaves a zero empty.
#: Filled with 0 so that AVG and comparisons count a player's or team's zero rather than skip it.
COUNT_TABLES = ("team_halves", "player_halves", "player_games")
REPORTS = "reports"

_INT = re.compile(r"^-?\d+$")
_REAL = re.compile(r"^-?\d+\.\d+$")
_CLOCK = re.compile(r"^(\d+):(\d\d)$")


def _seconds(clock: str):
    m = _CLOCK.match(clock or "")
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def _read_tsv(path: Path) -> tuple[list[str], list[list[str]]]:
    lines = path.read_text(errors="replace").split("\n")
    header = lines[0].split("\t")
    width = len(header)
    rows = []
    for line in lines[1:]:
        if not line:
            continue
        cells = line.split("\t")
        rows.append((cells + [""] * width)[:width])
    return header, rows


def _column_type(values: Iterable[str]) -> str:
    kind = "INTEGER"
    seen = False
    for v in values:
        if v == "":
            continue
        seen = True
        if _INT.match(v):
            continue
        if _REAL.match(v):
            kind = "REAL"
            continue
        return "TEXT"
    return kind if seen else "TEXT"


class _Database:
    """The tables of one tree, loaded once per process into a shared in-memory SQLite database.

    `master` holds the database open; every query gets its own read-only connection to it, so
    questions answered in parallel do not wait on each other."""

    def __init__(self, root: Path) -> None:
        self.root = root
        # Unique per instance: another copy of this module in the same process (a parent's, or a
        # re-import) keeps its own shared-cache database alive under any name derived from pid/root.
        self.uri = (f"file:evo_tables_{os.getpid()}_{abs(hash(str(root)))}_{uuid.uuid4().hex}"
                    "?mode=memory&cache=shared")
        self.master = sqlite3.connect(self.uri, uri=True, check_same_thread=False)
        #: table -> [(column, type)], and table -> row count, for the description.
        self.schema: dict[str, list[tuple[str, str]]] = {}
        self.counts: dict[str, int] = {}
        self._load()

    def _create(self, table: str, header: list[str], rows: list[list], types: list[str]) -> None:
        cols = ", ".join(f'"{c}" {t}' for c, t in zip(header, types))
        self.master.execute(f'CREATE TABLE "{table}" ({cols})')
        marks = ", ".join("?" for _ in header)
        self.master.executemany(f'INSERT INTO "{table}" VALUES ({marks})', rows)
        for key in ("game_id", "player", "team", "season"):
            if key in header:
                self.master.execute(f'CREATE INDEX "{table}_{key}" ON "{table}" ("{key}")')
        self.schema[table] = list(zip(header, types))
        self.counts[table] = len(rows)

    def _load(self) -> None:
        tables = self.root / TABLES
        for path in sorted(tables.glob("*.tsv")):
            table = path.stem
            header, raw = _read_tsv(path)
            # A header repeated case-insensitively is one column to SQLite; keep the first.
            keep, seen = [], set()
            for i, c in enumerate(header):
                if c.lower() not in seen:
                    seen.add(c.lower())
                    keep.append(i)
            header = [header[i] for i in keep]
            raw = [[r[i] for i in keep] for r in raw]
            types = [_column_type(r[i] for r in raw) for i in range(len(header))]
            fill = 0 if table in COUNT_TABLES else None
            rows = []
            for r in raw:
                out = []
                for v, t in zip(r, types):
                    if v == "":
                        out.append(fill if t != "TEXT" else None)
                    elif t == "INTEGER":
                        out.append(int(v))
                    elif t == "REAL":
                        out.append(float(v))
                    else:
                        out.append(v)
                rows.append(out)
            if "start_elapsed" in header and "end_elapsed" in header:
                a, b = header.index("start_elapsed"), header.index("end_elapsed")
                header = header + ["start_s", "end_s"]
                types = types + ["INTEGER", "INTEGER"]
                rows = [r + [_seconds(r[a]), _seconds(r[b])] for r in rows]
            self._create(table, header, rows, types)

        # The written recaps, one row per game that has one, beside that game's identity.
        if "games" in self.schema:
            cur = self.master.execute(
                "SELECT league, season, date, game_id, home, away, dir FROM games "
                "WHERE has_report = 1 ORDER BY date, game_id")
            rows = []
            for league, season, date, game_id, home, away, d in cur.fetchall():
                path = self.root / str(d) / "documents" / "espn_report.txt"
                if path.is_file():
                    rows.append([league, season, date, game_id, home, away,
                                 fold(path.read_text(errors="replace"))])
            types = ["TEXT", "TEXT", "TEXT", "INTEGER", "TEXT", "TEXT", "TEXT"]
            self._create(REPORTS, ["league", "season", "date", "game_id", "home", "away", "report"],
                         rows, types)
        self.master.commit()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.uri, uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA read_uncommitted = ON")
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                   getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
        conn.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed
                            else sqlite3.SQLITE_DENY)
        return conn


_DATABASES: dict[str, _Database] = {}
_DATABASES_LOCK = threading.Lock()


def database(root: Path) -> _Database:
    key = str(Path(root).resolve())
    with _DATABASES_LOCK:
        db = _DATABASES.get(key)
        if db is None:
            db = _DATABASES[key] = _Database(Path(root))
        return db


def _show(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v).replace("\t", " ").replace("\n", " ")


class SqlTool(Tool):
    name = "sql"
    description = (
        "Run one read-only SQLite query (SELECT, or WITH ... SELECT) over the corpus tables listed "
        "in the system prompt. Joins, GROUP BY / HAVING, subqueries, CTEs, CASE, window functions "
        "(ROW_NUMBER, LAG, SUM() OVER ...) and string functions all work, and the query may span "
        "several lines. Returns tab-separated rows under a header row, at most {max_rows} rows and "
        "{max_output_chars} characters — aggregate or LIMIT rather than printing everything. "
        "LIKE is case-insensitive; text is ASCII with accents removed."
    )
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "One SQL statement, e.g. \"SELECT season, COUNT(*) FROM games GROUP BY "
                        "season\". `SELECT * FROM <table> LIMIT 3` shows a table's columns."},
    ]
    DESCRIBED_SETTINGS = ("max_rows", "max_output_chars")
    MAX_ROWS = 200
    MAX_OUTPUT_CHARS = 20_000
    TIMEOUT = 30

    def run(self, query: str = "", **_) -> str:
        root = self.backend.corpus_root
        if root is None:
            raise ToolError("no corpus root is attached")
        query = (query or "").strip().rstrip(";").strip()
        if not query:
            raise ToolError("give a query to run")
        db = database(Path(root))
        max_rows = int(self.settings.get("max_rows", self.MAX_ROWS))
        limit = int(self.settings.get("max_output_chars", self.MAX_OUTPUT_CHARS))
        deadline = time.time() + float(self.settings.get("timeout", self.TIMEOUT))
        conn = db.connect()
        conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20_000)
        try:
            cur = conn.execute(query)
            header = [d[0] for d in (cur.description or [])]
            rows = cur.fetchmany(max_rows + 1)
        except sqlite3.Error as failure:
            text = str(failure)
            if "interrupted" in text:
                raise ToolError("the query ran longer than the time allowed — filter earlier, or "
                                "join on game_id / player / team, which are indexed")
            if "not authorized" in text:
                raise ToolError("only a read-only query is allowed: one SELECT (or WITH ... "
                                "SELECT); nothing that writes, and no PRAGMA or ATTACH")
            raise ToolError(f"SQL error: {text.rstrip('.')}. Tables: {', '.join(db.schema)}; "
                            f"their columns are listed in the system prompt")
        finally:
            conn.close()
        if not header:
            return "(the statement returned no columns)"
        more = len(rows) > max_rows
        rows = rows[:max_rows]
        lines = ["\t".join(header)] + ["\t".join(_show(v) for v in r) for r in rows]
        text = "\n".join(lines)
        notes = []
        if not rows:
            notes.append("(0 rows)")
        elif more:
            notes.append(f"(only the first {max_rows} rows are shown; more exist — aggregate, "
                         f"filter or add LIMIT/OFFSET)")
        else:
            notes.append(f"({len(rows)} rows)")
        if len(text) > limit:
            text = text[:limit]
            notes.append(f"(output cut at {limit:,} characters — select fewer columns or rows)")
        return text + "\n" + " ".join(notes)


class QueryableTables(TabledFiles):
    """The same build as `TabledFiles`, with its tables and the reports also reachable by SQL."""

    def toolset(self):
        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        database(Path(self.backend.corpus_root))
        return build_toolset(["shell", SqlTool], self.backend,
                             settings=getattr(self, "tool_settings", {}))

    def env_description(self) -> str:
        """The corpus's own description, followed by the database's tables and columns, read from
        the database loaded from this build's tree."""
        base = self.corpus_description("raw_files")
        root = getattr(getattr(self, "backend", None), "corpus_root", None)
        if not root or not (Path(root) / TABLES).is_dir():
            return base
        db = database(Path(root))
        what = {
            "games": "one row per game; home/away goals are full-time, ht_* first-half; result "
                     "H/D/A; has_video/has_report 1 or 0; dir is the game's directory",
            "team_halves": "one row per team per half (half 1 or 2); venue H/A",
            "player_halves": "one row per player per half they appear in a box score; result "
                             "W/D/L and team_goals/opp_goals are full-time, team_half_goals/"
                             "opp_half_goals are that half's",
            "player_games": "one row per player per game, halves summed; halves is '1', '2' or "
                            "'1+2' (the halves they appear in); positions in listed order",
            "players": "one row per player-season record (a mover has one per league)",
            "teams": "one row per team-season record",
            "captions": "one row per video window, in match order; caption is the window's "
                        "generated caption (or the failure reason when status is not ok); "
                        "start_s/end_s are seconds elapsed within the period; consecutive windows "
                        "overlap, so one play can appear in two rows",
            REPORTS: "the written recap of each game that has one",
        }
        leagues = [r[0] for r in db.master.execute("SELECT DISTINCT league FROM games ORDER BY 1")]
        seasons = [r[0] for r in db.master.execute("SELECT DISTINCT season FROM games ORDER BY 1")]
        lines = [
            "[Database] The `sql` tool queries a read-only SQLite database holding the files' "
            f"facts as tables. Every row carries league ({', '.join(repr(x) for x in leagues)}), "
            f"season ({', '.join(repr(x) for x in seasons)}), date (YYYY-MM-DD) and game_id, so "
            "tables join on game_id (plus team or player). "
            "Text is ASCII with accents removed; player names are as the box scores write them, "
            "often an initial and a surname, so match them with LIKE '%surname%'. In stat columns "
            "`x_ok` is completed/won and `x` attempted for items given as a/b, and a stat the box "
            "score omits is 0. For anything spanning games — a season, a player's or club's "
            "appearances, every caption or report mentioning something — use one query instead "
            "of reading game files one by one; use the shell to read a single file in full. The "
            "same tables are also at tables/<name>.tsv.",
            "Tables (rows) and columns:",
        ]
        for table, cols in db.schema.items():
            lines.append(f"{table} ({db.counts[table]:,} rows) — {what.get(table, '')}".rstrip(" —"))
            lines.append("    " + ", ".join(c if t == "TEXT" else f"{c}:{t[:3].lower()}"
                                            for c, t in cols))
        lines.append("Column types: names marked :int or :rea are numbers; the rest are text.")
        return base.rstrip() + "\n\n" + "\n".join(lines) + "\n"


SQL_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "The\ncorpus is ordinary files in ordinary directories, and you reach it with a read-only shell.",
    "The\ncorpus is ordinary files in ordinary directories, and you reach it with a read-only shell "
    "and with\na read-only SQL database that holds the same facts as tables.").replace(
    "You must read at least one file before providing a final answer.",
    "You must read at least one file or query result before providing a final answer.")


# ── spending the turn budget ──────────────────────────────────────────────────

_FALLBACK = (
    "5. **Fallback**: If no information is found after exhaustive search, output exactly:\n"
    "   `<answer>I cannot find the answer in the provided documents or videos.</answer>` — the "
    "`<answer>`\n   tags are required so the loop terminates cleanly.")
_COMMIT = (
    "5. **Commit to the Best-Supported Answer**: When your evidence is partial, answer with what it\n"
    "   supports — a specific best estimate, naming what it rests on — rather than declining. Only if\n"
    "   nothing relevant was found at all, output exactly:\n"
    "   `<answer>I cannot find the answer in the provided documents or videos.</answer>` — the "
    "`<answer>`\n   tags are required so the loop terminates cleanly.")
assert _FALLBACK in SQL_SYSTEM_PROMPT, "the seed prompt's fallback rule changed"

#: How many calls of one reply are run. More are not run, and the model is told which.
MAX_CALLS_PER_TURN = 4

_ONE_CALL = "   - Execute exactly ONE tool call using the system's designated format.\n"
_BATCHED_CALLS = (
    "   - Make the tool call(s) for this step using the system's designated format. When you need\n"
    "     several lookups that do not depend on each other's output, make them all in this one reply\n"
    f"     (up to {MAX_CALLS_PER_TURN}): they run in order and each returns its own Observation. A call\n"
    "     that needs another call's result waits for the next turn.\n")
assert _ONE_CALL in SQL_SYSTEM_PROMPT, "the seed prompt's one-call rule changed"

BUDGET_SECTION = """
# Research Budget
- You have {max_turns} turns for this question; every reply that calls tools uses one, however many
  calls it makes, and the last observation of each turn ends with how many are left. On the last
  turn no tool can be called, so whatever you have then is your answer.
- Most questions that get answered are answered in 10-20 turns. Plan for that: get the identifying
  facts first (which games, players, windows), then pull what you need in as few, broad queries as
  you can, rather than many narrow variations of the same search. Lookups that are independent —
  the same query for several games or players, a table query beside a file read — go in one reply.
- When a search comes back empty or unhelpful twice, change the approach (another source, another
  table, another way of identifying the event) rather than rephrasing the same search again.
- Answer as soon as the evidence supports an answer; do not spend turns re-confirming it.
- Only the outputs of your latest turn (and at least your three most recent outputs) stay in full
  view; an older long output shrinks to its beginning. When an output holds facts you will need
  later (ids, names, counts, totals), note them briefly as you read it; if you do need its rows
  again, run the call again.
"""

BUDGET_PROMPT = (SQL_SYSTEM_PROMPT.replace(_FALLBACK, _COMMIT).replace(_ONE_CALL, _BATCHED_CALLS)
                 .rstrip() + "\n" + BUDGET_SECTION)

#: What the model reads on the last turn instead of the base warning — which allowed a tool call to
#: be made on it, and that call then ended the question with no answer at all.
LAST_TURN = (
    "This is your last turn, and no tool can be called on it. Give your final answer now, inside "
    "<answer></answer>, from the evidence you already have. If it is partial, give your best "
    "specific answer and what it rests on. Only if you found nothing relevant at all, say exactly "
    "<answer>I cannot find the answer in the provided documents or videos.</answer>")

#: Said when the last turn's reply still carried no answer.
ANSWER_NOW = "Reply with your final answer only, inside <answer></answer>, in a few sentences."


def _usage_sum(a: dict, b: dict) -> dict:
    out = dict(a or {})
    for k, v in (b or {}).items():
        if isinstance(v, int):
            out[k] = (out.get(k) or 0) + v
    return out


# ── keeping old outputs short ─────────────────────────────────────────────────

class CompactingContext(ContextManager):
    """The default context, except that the view sent to the model shows only the most recent tool
    outputs in full: every output of the latest turn, and at least the last `KEEP_RECENT`. An older
    output over `LONG` characters is cut to its first `HEAD` characters (at a line boundary) and a
    note saying what was hidden. The stored history is untouched."""

    KEEP_RECENT = 3
    LONG = 4000
    HEAD = 2000

    def _old_tool_positions(self, messages: list) -> set[int]:
        tools = [i for i, m in enumerate(messages) if role_of(m) == "tool"]
        if len(tools) <= self.KEEP_RECENT:
            return set()
        latest = messages[tools[-1]].get("turn") if isinstance(messages[tools[-1]], dict) else None
        old = tools[:-self.KEEP_RECENT]
        return {i for i in old
                if latest is None or not isinstance(messages[i], dict)
                or messages[i].get("turn") != latest}

    def is_compacted(self, call_id, turn: int | None = None) -> bool:
        """Whether, once turn `turn` has added its output, the model will see only part of the
        output of the call `call_id`: a long output from an earlier turn that will no longer be
        among the last `KEEP_RECENT`."""
        tools = [i for i, m in enumerate(self.messages) if role_of(m) == "tool"]
        for pos, i in enumerate(tools):
            m = self.messages[i]
            if not isinstance(m, dict) or m.get("tool_call_id") != call_id:
                continue
            if len(content_of(m)) <= self.LONG or (turn is not None and m.get("turn") == turn):
                return False
            # Every output after it, and at least the one this turn is about to add.
            return len(tools) - pos >= self.KEEP_RECENT
        return False

    def _compact(self, message: dict) -> dict:
        text = content_of(message)
        head = text[:self.HEAD]
        cut = head.rfind("\n")
        if cut > self.HEAD // 2:
            head = head[:cut]
        hidden = len(text) - len(head)
        turn = message.get("turn")
        note = (f"\n… [{hidden:,} more characters of this older output (turn {turn}) are no longer "
                "shown. Use what you noted from it; to see its rows again, run the call again.]")
        return dict(message, content=head + note)

    def view(self) -> list:
        old = self._old_tool_positions(self.messages)
        return [self._compact(m) if i in old and isinstance(m, dict) and len(content_of(m)) > self.LONG
                else m for i, m in enumerate(self.messages)]

    def fit(self):
        stored = self.messages
        self.messages = self.view()
        try:
            return super().fit()
        finally:
            self.messages = stored


class BudgetedLoop(QwenReactLoop):
    """The Qwen loop, with the budget visible and the last turn reserved for the answer.

    Five things change, and only these. Each turn's last observation ends with the turns left. At
    the checkpoint turn it also asks the model to take stock and answer if it can. A call identical
    to one already run this question is not run again; the model is pointed back at the earlier
    output — unless that output has since been compacted out of view, when it runs again. The last
    turn is sent with no tools, so it cannot be spent on a search. And every call of a reply runs,
    up to `MAX_CALLS_PER_TURN`, each answered by its own tool message."""

    CHECKPOINT_FRACTION = 2 / 3

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._turn = 0
        #: call -> (turn it ran on, the id its output is filed under)
        self._seen: dict[str, tuple[int, str]] = {}
        self.checkpoint = max(2, int(round(self.max_turns * self.CHECKPOINT_FRACTION)))

    def _run(self, question, trajectory):
        """The base loop, except that a reply's calls all run, up to `MAX_CALLS_PER_TURN`."""
        self._turn = 0
        self._seen = {}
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

            # Every call gets an id unique within the question, so each result is attached to the
            # call it answers and the repeat guard can ask about that one output.
            for index, call in enumerate(calls, start=1):
                if not call.get("id"):
                    call["id"] = f"call_{turn}_{index}"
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
                batch, dropped = calls[:MAX_CALLS_PER_TURN], calls[MAX_CALLS_PER_TURN:]
                record["ignored_tool_calls"] = dropped
                for index, call in enumerate(batch, start=1):
                    result = self._call_tool(call)
                    observation = str(result.get("output", ""))
                    if index == len(batch):
                        if dropped:
                            observation += (
                                f"\n\nNote: you made {len(calls)} tool calls; at most "
                                f"{MAX_CALLS_PER_TURN} run per turn, so the last {len(dropped)} "
                                "did not — make them next turn if you still need them.")
                            record["told_about_ignored"] = True
                        observation += self._budget_note()
                    self.context.add({"role": "tool", "content": observation, "turn": turn,
                                      "tool_call_id": call["id"]})
                    record_tool = Turn(turn=turn, role="tool", **result)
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

    # ── the observation carries the budget ────────────────────────────────────

    def _budget_note(self) -> str:
        left = self.max_turns - self._turn
        if left <= 1:
            return (f"\n\n[Turn {self._turn} of {self.max_turns}. Next turn is the last: no tool can "
                    f"be called on it, so it must be your answer.]")
        if self._turn == self.checkpoint:
            return (f"\n\n[Checkpoint — turn {self._turn} of {self.max_turns}, {left} turns left. "
                    "Before any further call, take stock: what does your evidence so far establish, "
                    "and what single fact is still missing? If what you have already supports an "
                    "answer, even an approximate or partial one, give it now. Otherwise spend the "
                    "remaining turns only on that missing fact, and answer well before the budget "
                    "ends.]")
        if left <= 4:
            return (f"\n\n[Turn {self._turn} of {self.max_turns}: {left} left. Unless one more call "
                    "is essential, answer now.]")
        return f"\n\n[Turn {self._turn} of {self.max_turns}: {left} left.]"

    def _call_tool(self, call: dict) -> dict:
        arguments = call.get("arguments", {}) or {}
        key = json.dumps([call.get("name", ""), arguments], sort_keys=True, default=str)
        seen = self._seen.get(key)
        compacted = getattr(self.context, "is_compacted", None)
        if seen is not None and compacted is not None and compacted(seen[1], self._turn):
            seen = None
        if seen is not None:
            earlier = seen[0]
            result = {"tool": call.get("name", ""), "arguments": arguments, "repeated": earlier,
                      "output": (f"Not run: this exact call was already made on turn {earlier}, "
                                 "and its output is above. Use that output, or change the call.")}
        else:
            self._seen[key] = (self._turn, call.get("id") or "")
            result = super()._call_tool(call)
        return result

    # ── the last turn can only answer ─────────────────────────────────────────

    def call_server(self, messages: list[dict]) -> Reply:
        self._turn += 1
        if self._turn < self.max_turns:
            return super().call_server(messages)

        messages = [dict(m, content=LAST_TURN)
                    if m.get("role") == "user" and m.get("content") == FINAL_TURN_WARNING else m
                    for m in messages]
        reply = self._without_tools(messages)
        if reply["content"] in (SERVER_UNAVAILABLE, SAID_NOTHING):
            return reply
        # An answer ends the question even if the reply ran to the length limit after it, which
        # the loop would otherwise record as a truncation and leave unanswered.
        if self._answered(reply):
            reply["finish_reason"] = "stop"
            return reply
        # No answer in it: whatever text it wrote is the answer; if it wrote none, ask once more.
        if reply["content"].strip():
            reply["content"] = f"<answer>{reply['content'].strip()}</answer>"
            reply["finish_reason"] = "stop"
            return reply
        again = self._without_tools(messages + [{"role": "user", "content": ANSWER_NOW}])
        if again["content"] in (SERVER_UNAVAILABLE, SAID_NOTHING):
            again = Reply(content="", usage={})
        content = again["content"].strip()
        if content and not self._answered(again):
            content = f"<answer>{content}</answer>"
        return Reply(content=content, calls=[], finish_reason="stop" if content else "length",
                     usage=_usage_sum(reply["usage"], again.get("usage")),
                     reasoning=reply.get("reasoning", ""))

    def _without_tools(self, messages: list[dict]) -> Reply:
        schemas, self.schemas = self.schemas, []
        try:
            reply = super().call_server(messages)
        finally:
            self.schemas = schemas
        # Should the server still parse a call out of the text, it is not run on the last turn.
        reply["calls"] = []
        return reply

    @staticmethod
    def _answered(reply: Reply) -> bool:
        return parsing.is_termination(reply.get("content") or "")


class Candidate(RawFilesAgent):
    representation = QueryableTables
    system_prompt = BUDGET_PROMPT

    def prompt(self) -> str:
        return super().prompt().replace("{max_turns}", str(self.max_turns))

    def loop(self) -> BudgetedLoop:
        return BudgetedLoop(model=self.model, client=self.client, tools=self.tools,
                            system_prompt=self.prompt(), generate=self.generate,
                            max_turns=self.max_turns,
                            on_event=self.log.event if self.log is not None else None,
                            **{"context": CompactingContext(model=self.model),
                               **getattr(self, "loop_kwargs", {})})
