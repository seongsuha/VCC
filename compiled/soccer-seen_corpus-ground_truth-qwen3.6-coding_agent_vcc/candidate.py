"""raw_files + flat tables: the corpus tree as it was, plus analysis-ready TSV tables beside it.

Most questions that the seed misses span many games ("across 2021-22 to 2023-24...", "which club...",
"per 90 minutes while leading..."). Answering them from the tree means walking hundreds of nested JSON
files and per-half text box scores with a shell that has no loops, and the seed spends its turns
fighting `jq` and `sed` until the budget runs out.

This build keeps the original tree unchanged (so single-game reading works as before) and writes
`tables/`: one tab-separated file per kind of fact, one row per fact, every row carrying its game,
league, season, date and teams. A cross-game question becomes one `awk` pass over one file.

Everything in the tables is parsed from the corpus at build time. Stat column names are whatever
labels the box scores use; goals are marked where the recorded score changes, not by matching words.

The tables are queried with SQL. Each TSV is loaded, once per process, into a read-only SQLite
database whose tables and columns carry the files' own names, so an analysis is one query with
named columns, joins between tables and CTEs, instead of an `awk` one-liner over column numbers.

Every caption is also split into who did what. The players it names are found by the game's own
box-score roster and lifted out into slots (`p1`, `p2`, `p3`, in order of first mention, each with
its team and position), leaving a name-free `template` such as `{1} and {2} challenged for the
ball, and {2} won the ball`. The distinct templates are a table of their own, so the wordings the
footage uses can be looked up rather than guessed, and "who was fouled / booked / beaten" becomes a
filter on `template` and a read of one slot instead of cutting names out of free text with SQL
string functions.

A give-up is not accepted while research can still continue. The model sometimes plans a search
in its reasoning and then writes the no-answer fallback as its first reply, before reading anything;
the loop used to take that as final. Now an answer given before any tool has run, or the fallback
given while turns remain, is withheld and the turn ends with a nudge to make the planned call or try
a route not yet used (each bounce still costs a turn). The answer-only last turn asks for the
best-supported answer from the evidence gathered instead of offering the fallback.

Season and record questions are answered from the games that have box scores, not from the games
that have footage. Every game has box scores but only about a third have video, and the agent kept
counting a season's goals or a club's results from `goals` / `events`, which quietly drops the
rest. The build now also writes match sheets: `team_games` and `player_games`, the per-half box
scores added up per game (one row per team, or per player, per game, for every game). Each row
carries that side's final and half-time score, result and points, plus the opponent's figures
in `team_games` and whether a player appeared in each half in `player_games`. The prompt says
which tables cover which games and to pick by the scope the question names.

The footage is also cut into phases and possessions at build time. Questions about moves ("before
the opponents won the ball", "without a stoppage", "straight from a goal kick", "won it back within
five seconds") used to cost the agent dozens of turns paging through event windows by clock. Every
event now carries its `seq` in the game, its ball-in-play `phase` and its `poss` (one side's spell on
the ball), and `possessions` has a row per possession: how it began, how the other side lost the
ball, how it ended, its timing, opponent touches and players, and how its phase restarted. Nothing
names a kind of event: each wording's behaviour is learned from the footage (the pause after it,
whether it follows a stoppage, whether the same side acts just before and after it) and published
in `templates` as its `ball_effect`.

Goals are also traced back to the people who made them. The footage credits an assist inside a
caption, and which clauses do that is learned from the footage (a clause whose last-named player
scores the next goal of the phase nearly every time). `goal_chains` has one row per goal with its
scorer (or own-goal scorer), the credited assister, the final pass to the scorer, the pass to the
assister just before the assist (the second assist), each with the wording of what that player did,
and how the move and its phase began. `goal_involvements` lists the same one player per row, so "what
did X do on each goal" or "how did his role progress" is one query. The possession column that used
to be called `role` (hold / win / contest) is now `ball_effect`: questions about a player's role in
a goal were being answered with it.

Every goal also carries the move that made it, readable in one row. A possession ends at any
opponent touch, so a goal scored a second after a defender's failed interception was a one-event
"possession" that began with the defender, and the agent described the recovery, the route and the
trigger of such goals from the wrong event. The scoring move now runs back through opponent spells
that never had the ball under control (no wording made by the side on the ball, a few seconds at
most) to the event in which the scoring side won the ball, or to its own restart. `goal_chains`
gives how it began (`move_from`, the player who won the ball and the wording), its length, and
`build_up`: the move's events as text, from the ball being won (or from what earned the restart)
to the goal, opponent touches marked. Winning the ball that began a move is a goal involvement
of its own (`won_ball`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

from evosearch.harness import parsing
from evosearch.harness.react.base import FINAL_TURN_WARNING, NO_ACTION_REMINDER
from evosearch.ingest.records import Record
from evosearch.representations.raw_files import RawFiles
from evosearch.representations.raw_files.agent import SYSTEM_PROMPT, RawFilesAgent
from evosearch.representations.raw_files.build import TREE
from evosearch.tools.base import Tool, ToolError
from evosearch.tools.registry import build_toolset

TABLES = "tables"

# ── parsing the box-score text ────────────────────────────────────────────────

_NUM = r"\d+(?:\.\d+)?"
_PIECE = re.compile(rf"^(?P<a>{_NUM})(?:/(?P<b>{_NUM}))? (?P<label>[^()]+?)(?: \((?P<inner>[^)]*)\))?$")
_INNER = re.compile(rf"^(?P<n>{_NUM})(?P<pct>%)?(?: (?P<label>.+))?$")


def _snake(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _split_top(text: str) -> list[str]:
    """Split on ', ' outside parentheses and brackets."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(text):
        c = text[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        if depth == 0 and text.startswith(", ", i):
            out.append("".join(cur))
            cur = []
            i += 2
            continue
        cur.append(c)
        i += 1
    if cur:
        out.append("".join(cur))
    return [p.strip() for p in out if p.strip()]


def parse_stat_line(rest: str) -> tuple[dict[str, str], str, str]:
    """`13/14 passes (92.9%, 1 long), positions [CB], Zones: [...]` → (stats, positions, zones).

    `a/b label` gives `label` = b and `label_succ` = a; `N label` gives `label` = N; each part in
    the parentheses gives `label_<part>` (a percentage gives `label_pct`).
    """
    stats: dict[str, str] = {}
    positions = zones = ""
    for piece in _split_top(rest):
        if piece.startswith("positions ["):
            positions = piece[len("positions ["):].rstrip("]").strip()
            continue
        if piece.startswith("Zones:"):
            zones = piece[len("Zones:"):].strip().lstrip("[").rstrip("]").strip()
            continue
        m = _PIECE.match(piece)
        if not m:
            continue
        label = _snake(m["label"])
        if m["b"] is not None:
            stats[label] = m["b"]
            stats[label + "_succ"] = m["a"]
        else:
            stats[label] = m["a"]
        for part in (m["inner"] or "").split(", "):
            im = _INNER.match(part.strip())
            if not im:
                continue
            if im["pct"]:
                stats[label + "_pct"] = im["n"]
            elif im["label"]:
                stats[label + "_" + _snake(im["label"])] = im["n"]
    return stats, positions, zones


def parse_game_stats(text: str, team_level: bool) -> list[dict]:
    """A game box score → rows of {half, team, name, stats, positions, zones}."""
    rows, half, team = [], "", ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("# "):
            continue
        if line.startswith("## "):
            h = line[3:].strip().lower()
            half = "1H" if h.startswith("1") else "2H" if h.startswith("2") else _snake(h)
            continue
        if line.startswith("### "):
            team = line[4:].strip()
            continue
        if ": " not in line or not half:
            continue
        name, rest = line.split(": ", 1)
        if name.startswith("Zone stat"):
            continue
        stats, positions, zones = parse_stat_line(rest)
        rows.append({"half": half, "team": name if team_level else team,
                     "name": name, "stats": stats, "positions": positions, "zones": zones})
    return rows


def parse_season_stats(text: str) -> tuple[str, str, str, list[dict]]:
    """A season record → (name, team, games_played, rows of {half, stats, positions, zones})."""
    name = team = games = ""
    rows, half = [], ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# "):
            title = line.split(" - ", 1)[-1].strip()
            m = re.match(r"^(.*)\(([^()]*)\)$", title)
            name, team = (m[1].strip(), m[2].strip()) if m else (title, "")
            continue
        if line.startswith("## "):
            h = line[3:].strip()
            gm = re.match(r"games played:\s*(\d+)", h)
            if gm:
                games = gm[1]
                continue
            hl = h.lower()
            half = "1H" if hl.startswith("1") else "2H" if hl.startswith("2") else _snake(hl)
            continue
        if line.startswith("Zone stat") or not half:
            continue
        stats, positions, zones = parse_stat_line(line)
        rows.append({"half": half, "stats": stats, "positions": positions, "zones": zones})
    return name, team, games, rows


# ── writing ────────────────────────────────────────────────────────────────────


def _clean(value) -> str:
    return str("" if value is None else value).replace("\t", " ").replace("\n", " ").strip()


def _stat_columns(counter: Counter) -> list[str]:
    """Stat columns in order of how often they occur, each total before its parts."""
    return [c for c, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))]


def _open(path: Path, columns: list[str], doc: dict[str, str]) -> dict:
    fh = open(path, "w", encoding="utf-8")
    fh.write("\t".join(columns) + "\n")
    return {"path": path, "columns": columns, "doc": doc, "rows": 0, "fh": fh}


def _row(table: dict, values: list) -> None:
    table["fh"].write("\t".join(_clean(v) for v in values) + "\n")
    table["rows"] += 1


def _mirror(src: Path, dst: Path) -> None:
    """The source tree as real directories and real files (hard links where possible), so `find`
    and `grep -r` behave exactly as they do on the corpus itself."""
    link_ok = True
    for dirpath, dirnames, filenames in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        target = dst / rel
        target.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            s, d = Path(dirpath) / name, target / name
            if d.exists():
                continue
            if link_ok:
                try:
                    os.link(s, d)
                    continue
                except OSError:
                    link_ok = False
            shutil.copyfile(s, d)


_LOG = re.compile(r"^\[(?P<half>\w+) (?P<clock>[\d:]+)\] \[(?P<team>[^\]]*)\] ?(?P<text>.*)$")
_SCORE_SUFFIX = re.compile(r"\s*\(Score: [^()]*\)\.?\s*$")

#: Players lifted out of one caption into slots.
SLOTS = 3


class Slotter:
    """One game's captions → (template, [(player, team, position), ...]).

    The names it looks for are the game's box-score roster, longest first so a full name wins over
    a name it contains. A parenthesised tag right after a name is taken as that player's position
    when it is one of the box scores' position labels, and dropped when it is a team name; the
    template keeps neither. A player whose caption shows no position gets the positions the box
    score lists for him in that half. Team names left in the text become `{team}` (the event's
    team) or `{opponent}`.
    """

    def __init__(self, roster: dict[str, str], positions: dict[tuple[str, str], str],
                 pos_labels: set[str], teams: list[str]) -> None:
        self.roster = roster
        self.positions = positions
        self.pos_labels = pos_labels
        self.teams = sorted((t for t in teams if t), key=len, reverse=True)
        names = sorted(roster, key=len, reverse=True)
        self.rx = (re.compile(r"(?<!\w)(?P<name>" + "|".join(re.escape(n) for n in names)
                              + r")(?!\w)(?: \((?P<tag>[^()]*)\))?") if names else None)

    def __call__(self, caption: str, half: str, team: str, opponent: str) -> tuple[str, list]:
        slots: list[str] = []
        shown: dict[str, str] = {}

        def lift(m: re.Match) -> str:
            name, tag, rest = m["name"], m["tag"], ""
            if tag is not None:
                if tag in self.pos_labels:
                    shown.setdefault(name, tag)
                elif tag not in self.teams:
                    rest = f" ({tag})"
            if name not in slots:
                slots.append(name)
            return "{%d}%s" % (slots.index(name) + 1, rest)

        text = self.rx.sub(lift, caption) if self.rx else caption
        for t in self.teams:
            if t in (team, opponent):
                text = text.replace(t, "{team}" if t == team else "{opponent}")
        players = [(n, self.roster.get(n, ""), shown.get(n) or self.positions.get((half, n), ""))
                   for n in slots[:SLOTS]]
        return text, players


def build_tables(root: Path, out: Path) -> dict:
    """Read the corpus at `root`; write `out/*.tsv` and `out/README.txt`. Returns row counts."""
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root / "metadata.json").read_text())
    games_meta = meta.get("games", {})

    # Game facts first; everything else is keyed to them.
    games: dict[str, dict] = {}
    for gid, entry in games_meta.items():
        info_path = root / entry.get("game_info", "")
        if not info_path.is_file():
            continue
        info = json.loads(info_path.read_text())
        gdir = info_path.parent.parent
        games[gid] = {
            "info": info, "dir": str(gdir.relative_to(root)),
            "video": (gdir / "clips" / "clips_metadata.json").is_file(),
            "report": (gdir / "documents" / "espn_report.txt").is_file(),
            "stat_player": gdir / "documents" / "game_stat_player.txt",
            "stat_team": gdir / "documents" / "game_stat_team.txt",
        }
    order = sorted(games, key=lambda g: (games[g]["info"].get("date", ""), g))

    def ctx(gid: str) -> list:
        i = games[gid]["info"]
        return [gid, i.get("league", ""), i.get("season", ""), i.get("date", "")]

    def side(gid: str, team: str) -> tuple[str, str]:
        i = games[gid]["info"]
        if team == i.get("team1"):
            return "home", i.get("team2", "")
        if team == i.get("team2"):
            return "away", i.get("team1", "")
        return "", ""

    # ── box scores: two passes, the first to learn which stat labels exist ──
    parsed_p, parsed_t = {}, {}
    p_cols, t_cols = Counter(), Counter()
    for gid in order:
        g = games[gid]
        if g["stat_player"].is_file():
            parsed_p[gid] = parse_game_stats(g["stat_player"].read_text(), team_level=False)
            for r in parsed_p[gid]:
                p_cols.update(r["stats"].keys())
        if g["stat_team"].is_file():
            parsed_t[gid] = parse_game_stats(g["stat_team"].read_text(), team_level=True)
            for r in parsed_t[gid]:
                t_cols.update(r["stats"].keys())
    p_cols_l, t_cols_l = _stat_columns(p_cols), _stat_columns(t_cols)

    ht: dict[str, list[int]] = {}
    for gid, rows in parsed_t.items():
        i = games[gid]["info"]
        h = [0, 0]
        for r in rows:
            if r["half"] == "1H" and "goals" in r["stats"]:
                if r["team"] == i.get("team1"):
                    h[0] += int(float(r["stats"]["goals"]))
                elif r["team"] == i.get("team2"):
                    h[1] += int(float(r["stats"]["goals"]))
        ht[gid] = h

    stat_doc = ("one column per box-score label (0 when the box score does not list it); "
                "`X` is the count, for `a/b X` it is b and `X_succ` is a; `X_<part>` are the parts in "
                "its parentheses, `X_pct` a percentage")
    base_doc = {"game_id": "game id (its directory is in games.tsv)", "league": "EPL or LaLiga",
                "season": "e.g. 22-23", "date": "YYYY-MM-DD"}

    tp = _open(out / "player_halves.tsv",
                ["game_id", "league", "season", "date", "team", "opponent", "venue", "half",
                 "player", "positions", *p_cols_l, "zones"],
                {**base_doc, "venue": "home/away of `team`", "half": "1H or 2H",
                 "player": "name as in the box score", "positions": "positions played that half",
                 "<stats>": stat_doc, "zones": "zone breakdown, G/S/P = goals/shots/passes"})
    for gid in order:
        for r in parsed_p.get(gid, []):
            venue, opp = side(gid, r["team"])
            _row(tp, [*ctx(gid), r["team"], opp, venue, r["half"], r["name"], r["positions"],
                      *[r["stats"].get(c, 0) for c in p_cols_l], r["zones"]])
    tp["fh"].close()

    tt = _open(out / "team_halves.tsv",
                ["game_id", "league", "season", "date", "team", "opponent", "venue", "half",
                 *t_cols_l, "zones"],
                {**base_doc, "venue": "home/away of `team`", "half": "1H or 2H",
                 "<stats>": stat_doc, "zones": "zone breakdown, G/S/P = goals/shots/passes"})
    for gid in order:
        for r in parsed_t.get(gid, []):
            venue, opp = side(gid, r["team"])
            _row(tt, [*ctx(gid), r["team"], opp, venue, r["half"],
                      *[r["stats"].get(c, 0) for c in t_cols_l], r["zones"]])
    tt["fh"].close()

    # Each game's roster (name → team, (half, name) → positions) and every position label the box
    # scores use: what the captions' names and parenthesised tags are recognised by.
    rosters: dict[str, tuple[dict, dict]] = {}
    pos_labels: set[str] = set()
    for gid, rows in parsed_p.items():
        team_of, pos_of = {}, {}
        for r in rows:
            team_of.setdefault(r["name"], r["team"])
            pos_of[(r["half"], r["name"])] = r["positions"]
            pos_labels.update(p.strip() for p in r["positions"].split(",") if p.strip())
        rosters[gid] = (team_of, pos_of)
    del parsed_p, parsed_t

    # ── play-by-play from the clips: one row per event, each counted once ──
    ev_cols = ["game_id", "league", "season", "date", "home", "away", "half", "clock", "t",
               "team", "opponent", "venue", "home_score", "away_score", "state", "goal_for",
               "event_id", "caption", "template",
               *[f"p{k}{part}" for k in range(1, SLOTS + 1) for part in ("", "_team", "_pos")]]
    slot_doc = {
        "template": "the caption with each player it names replaced by {1}, {2}, {3} in order of "
                    "first mention (the same number every time that player recurs) and team names "
                    "by {team} (this row's team) or {opponent}; the distinct ones are in templates",
        "p1": "the player in {1} of template, as named in the box scores ('' when none)",
        "p1_team": "p1's team", "p1_pos": "p1's position: as the caption shows it, else the "
                   "positions the box score lists for him that half",
        "p2": "the player in {2}, likewise p2_team, p2_pos", "p3": "the player in {3}, likewise"}
    ev_doc = {"(all)": "one row per event, ONLY for the games with footage (has_video = 1), not "
                       "every game", **base_doc, "home": "home team", "away": "away team", "half": "1H or 2H",
              "clock": "match clock MM:SS from kick-off (2nd half starts 45:00)",
              "t": "the same clock in seconds",
              "team": "team of the player making the event", "opponent": "the other team",
              "venue": "home/away of `team`",
              "home_score": "home goals BEFORE this event", "away_score": "away goals BEFORE this event",
              "state": "`team`'s game state before the event: leading, level or trailing",
              "goal_for": "the team whose score went up at this event (the goal), else empty",
              "event_id": "event id in clips_metadata.json",
              "caption": "what happened, without the score suffix", **slot_doc}
    te = _open(out / "events.tsv", ev_cols, ev_doc)
    tg = _open(out / "goals.tsv", ev_cols,
                {"(all)": "the rows of events.tsv where goal_for is set — every goal in the footage, so "
                         "ONLY the goals of the games with video, not every goal of a season"})
    video_ht: dict[str, list[int]] = {}
    templates: dict[str, list] = {}
    for gid in order:
        g = games[gid]
        if not g["video"]:
            continue
        i = g["info"]
        home, away = i.get("team1", ""), i.get("team2", "")
        try:
            data = json.loads((root / g["dir"] / "clips" / "clips_metadata.json").read_text())
        except (OSError, ValueError):
            continue
        seen: dict[str, tuple] = {}
        n = 0
        for wid, w in (data.get("windows") or {}).items():
            m = w.get("metadata") or {}
            logs = (m.get("game_logs") or "").split("\n")
            events = list((m.get("events") or {}).items())
            for k, (eid, e) in enumerate(events):
                if eid in seen:
                    continue
                lm = _LOG.match(logs[k].strip()) if len(logs) == len(events) else None
                period = w.get("period") or (w.get("video_window") or {}).get("period")
                half = lm["half"] if lm else (f"{period}H" if period else "")
                minute, second = int(e.get("minute") or 0), int(e.get("second") or 0)
                clock = lm["clock"] if lm else f"{minute:02d}:{second:02d}"
                team = lm["team"] if lm else ""
                score = e.get("score") or {}
                caption = _SCORE_SUFFIX.sub("", e.get("caption") or "")
                if caption and not caption.endswith("."):
                    caption += "."
                seen[eid] = (half, minute * 60 + second, n, clock, team,
                             score.get(home), score.get(away), caption)
                n += 1
        rows = sorted(seen.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2]))
        slotter = Slotter(*rosters.get(gid, ({}, {})), pos_labels, [home, away])
        hs = as_ = 0
        last_1h = None
        for eid, (half, t, _, clock, team, sh, sa, caption) in rows:
            goal_for = ""
            if isinstance(sh, int) and isinstance(sa, int):
                if sh > hs and sa == as_:
                    goal_for = home
                elif sa > as_ and sh == hs:
                    goal_for = away
            venue, opp = ("home", away) if team == home else ("away", home) if team == away else ("", "")
            mine, theirs = (hs, as_) if venue == "home" else (as_, hs) if venue == "away" else (None, None)
            state = "" if mine is None else "leading" if mine > theirs else "trailing" if mine < theirs else "level"
            template, players = slotter(caption, half, team, opp)
            players += [("", "", "")] * (SLOTS - len(players))
            seen_tpl = templates.setdefault(template, [0, set(), caption])
            seen_tpl[0] += 1
            seen_tpl[1].add(gid)
            row = [*ctx(gid), home, away, half, clock, t, team, opp, venue, hs, as_, state, goal_for,
                   eid, caption, template, *[v for p in players for v in p]]
            _row(te, row)
            if goal_for:
                _row(tg, row)
            if isinstance(sh, int) and isinstance(sa, int):
                hs, as_ = sh, sa
            if half == "1H":
                last_1h = [hs, as_]
        if last_1h is not None:
            video_ht[gid] = last_1h
    te["fh"].close()
    tg["fh"].close()

    tposs, learned = build_possessions(out, te, tg)
    goal_tables = build_goal_chains(out)

    ttp = _open(out / "templates.tsv", ["template", "n", "n_games", *LEARNED_COLUMNS, "example"],
                 {"template": "one distinct event wording, as in events.template",
                  "n": "how many events have it", "n_games": "in how many games",
                  **LEARNED_DOC, "example": "one caption with this wording"})
    for tpl, (cnt, gids, example) in sorted(templates.items(), key=lambda kv: (-kv[1][0], kv[0])):
        _row(ttp, [tpl, cnt, len(gids), *learned.get(tpl, [""] * len(LEARNED_COLUMNS)), example])
    ttp["fh"].close()
    del templates

    # ── games ──
    tgm = _open(out / "games.tsv",
                 ["game_id", "league", "season", "date", "season_type", "home", "away",
                  "home_score", "away_score", "ht_home", "ht_away", "result", "has_video",
                  "has_report", "has_stats", "dir"],
                 {**base_doc, "home": "home team (team1)", "away": "away team (team2)",
                  "home_score": "final", "away_score": "final",
                  "ht_home": "half-time score, from the footage when there is video, else from the "
                             "team box score's 1st-half goals; empty when neither exists",
                  "ht_away": "as ht_home",
                  "result": "H, D or A from the final score",
                  "has_video": "1 when clips/clips_metadata.json exists (events.tsv covers it)",
                  "has_report": "1 when documents/espn_report.txt exists",
                  "has_stats": "1 when the game box scores exist",
                  "dir": "the game's directory"})
    for gid in order:
        g, i = games[gid], games[gid]["info"]
        h1, a1 = video_ht.get(gid) or ht.get(gid) or ["", ""]
        hsc, asc = i.get("team1_score"), i.get("team2_score")
        res = ""
        if isinstance(hsc, int) and isinstance(asc, int):
            res = "H" if hsc > asc else "A" if asc > hsc else "D"
        _row(tgm, [*ctx(gid), i.get("season_type", ""), i.get("team1", ""), i.get("team2", ""),
                   hsc, asc, h1, a1, res, int(g["video"]), int(g["report"]),
                   int(gid in ht), g["dir"]])
    tgm["fh"].close()

    # ── season records: players and teams ──
    ent_rows, sp_rows, st_rows = [], [], []
    sp_cols, st_cols = Counter(), Counter()
    for kind, section in (("player", "season_players"), ("team", "season_teams")):
        for league, ents in (meta.get(section) or {}).items():
            for eid, seasons in ents.items():
                for season, files in seasons.items():
                    einfo = root / files.get("entity_info", "")
                    info = json.loads(einfo.read_text()) if einfo.is_file() else {}
                    teams = "; ".join(t.get("team_name", "") for t in info.get("teams") or [])
                    ent_rows.append([kind, league, season, eid, info.get("entity_name", ""), teams,
                                     info.get("games_played", ""), str(einfo.parent.parent.relative_to(root))])
                    sfile = root / files.get(f"season_stat_{kind}", "")
                    if not sfile.is_file():
                        continue
                    name, team, gp, rows = parse_season_stats(sfile.read_text())
                    for r in rows:
                        (sp_cols if kind == "player" else st_cols).update(r["stats"].keys())
                        (sp_rows if kind == "player" else st_rows).append(
                            [league, season, eid, info.get("entity_name", "") or name, team or teams,
                             gp, r["half"], r["positions"], r["stats"], r["zones"]])
    tent = _open(out / "entities.tsv",
                  ["kind", "league", "season", "id", "name", "teams", "games_played", "dir"],
                  {"kind": "player or team", "teams": "teams that season in that league, `; `-separated",
                   "dir": "its directory"})
    for r in sorted(ent_rows, key=lambda r: (r[0], r[1], r[2], r[4])):
        _row(tent, r)
    tent["fh"].close()
    tables = [tgm, *build_game_tables(out), te, tg, *goal_tables, tposs, ttp, tp, tt, tent]
    for fname, rows, cols, label in (("season_players.tsv", sp_rows, sp_cols, "player"),
                                     ("season_teams.tsv", st_rows, st_cols, "team")):
        cl = _stat_columns(cols)
        tbl = _open(out / fname,
                     ["league", "season", "id", "name", "team", "games_played", "half", "positions",
                      *cl, "zones"],
                     {"id": f"{label} id (entities.tsv)", "half": "1H or 2H",
                      "<stats>": "per-game AVERAGES for that half over the season; " + stat_doc})
        for r in rows:
            _row(tbl, [*r[:8], *[r[8].get(c, 0) for c in cl], r[9]])
        tbl["fh"].close()
        tables.append(tbl)

    _write_readme(out, tables)
    return {t["path"].name: t["rows"] for t in tables}


# ── phases and possessions: the footage cut where play stops and where the ball changes side ──

#: A wording stops play when at least half of its events are followed by this long a pause before
#: the next event (or by the end of the half).
STOP_GAP_S = 10
#: Below this many uses a wording's shares are too thin, and the single event decides instead.
MIN_USES = 20
#: The actor's side also made the previous event at least this often: the actor had the ball.
HOLD_PREV = 0.6
#: The actor's side made the next event at least this often: the ball stays with (or goes to) it;
#: at most LOSE_NEXT: it goes to the other side.
KEEP_NEXT, LOSE_NEXT = 0.75, 0.25

LEARNED_COLUMNS = ["ball_effect", "after", "prev_same", "next_same", "stop_share", "restart_share"]
LEARNED_DOC = {
    "ball_effect": "learned from how this wording sits in the footage: `hold` = made by the side "
                   "on the ball (its side also made the event before), `win` = the actor's side "
                   "comes away with the ball, `contest` = a challenge either side may come out of; "
                   "it says nothing about a player's part in a goal (see goal_chains)",
    "after": "who has the ball after it: `keep` (the actor's side), `lose` (the other side), "
             "`open` (decided by the events that follow)",
    "prev_same": "share of its events whose previous event was by the same side",
    "next_same": "share of its events whose next event was by the same side",
    "stop_share": f"share followed by a pause of {STOP_GAP_S}+ s or the end of the half (>= 0.5: stops play)",
    "restart_share": "share that came straight after play had stopped (>= 0.5: restarts play)"}

SEGMENT_COLUMNS = ["seq", "phase", "restart", "stop", "phase_t", "poss", "poss_team", "poss_t",
                   "ball_effect"]
SEGMENT_DOC = {
    "seq": "order of the event within its game (1, 2, ...): the events just before/after one are "
           "seq - k / seq + k",
    "phase": "ball-in-play phase within the game (1, 2, ...): a new phase begins each time play "
             "restarts after a stoppage, so 'without a stoppage in between' / 'before the ball went "
             "dead' / 'in the play that followed a corner' = the same phase",
    "restart": "1 when this event restarts play (the first event of its phase)",
    "stop": "1 when play stops after this event (the last event of its phase)",
    "phase_t": "seconds since this phase's first event",
    "poss": "possession within the game (1, 2, ...): a spell of one side on the ball, from the "
            "event where it gets the ball until the other side gets it or play stops; see possessions",
    "poss_team": "the side on the ball in that possession; an event whose `team` differs from it is an "
                 "opponent's touch that did not win the ball",
    "poss_t": "seconds since this possession's first event",
    "ball_effect": "this wording's learned effect on possession (templates.ball_effect): hold, win "
                   "or contest; it says nothing about a player's part in a goal (see goal_chains)"}


def _learned_roles(tpl: list[str], team: list[str], t: list[int], first: list[bool],
                   last: list[bool]) -> tuple[list[bool], list[bool], dict[str, list]]:
    """Where play stops and restarts, and each wording's role, learned from the footage itself:
    the pause after a wording, whether it follows a stoppage, and whether the same side acts just
    before and just after it."""
    n = len(tpl)
    stop_n: Counter = Counter()
    stop_k: Counter = Counter()
    for i in range(n):
        stop_n[tpl[i]] += 1
        if last[i] or t[i + 1] - t[i] >= STOP_GAP_S:
            stop_k[tpl[i]] += 1
    ends = [last[i] or (stop_k[tpl[i]] / stop_n[tpl[i]] >= 0.5 if stop_n[tpl[i]] >= MIN_USES
                        else t[i + 1] - t[i] >= STOP_GAP_S) for i in range(n)]
    rs_k: Counter = Counter()
    for i in range(n):
        if first[i] or ends[i - 1]:
            rs_k[tpl[i]] += 1
    starts = [first[i] or ends[i - 1]
              or (stop_n[tpl[i]] >= MIN_USES and rs_k[tpl[i]] / stop_n[tpl[i]] >= 0.5) for i in range(n)]
    for i in range(1, n):
        if starts[i] and not first[i]:
            ends[i - 1] = True
    nx_n: Counter = Counter()
    nx_k: Counter = Counter()
    pv_n: Counter = Counter()
    pv_k: Counter = Counter()
    for i in range(n):
        if not team[i]:
            continue
        if not ends[i]:
            nx_n[tpl[i]] += 1
            nx_k[tpl[i]] += team[i + 1] == team[i]
        if not starts[i]:
            pv_n[tpl[i]] += 1
            pv_k[tpl[i]] += team[i - 1] == team[i]
    learned = {}
    for w, uses in stop_n.items():
        p = pv_k[w] / pv_n[w] if pv_n[w] >= MIN_USES else None
        q = nx_k[w] / nx_n[w] if nx_n[w] >= MIN_USES else None
        role = ("" if p is None and q is None else "hold" if p is not None and p >= HOLD_PREV
                else "win" if q is not None and q >= KEEP_NEXT else "contest")
        after = ("" if q is None else "open" if role == "contest" else
                 "keep" if q >= KEEP_NEXT else "lose" if q <= LOSE_NEXT else "open")
        learned[w] = [role, after, "" if p is None else round(p, 2), "" if q is None else round(q, 2),
                      round(stop_k[w] / uses, 2), round(rs_k[w] / uses, 2)]
    return starts, ends, learned


def build_possessions(out: Path, te: dict, tg: dict) -> tuple[dict, dict[str, list]]:
    """Cut the footage into phases (play between two stoppages) and possessions (one side's spell
    on the ball), add both to every row of events.tsv / goals.tsv, and write possessions.tsv.

    Nothing here names a kind of event. Each wording's behaviour is learned from the footage: the
    pause after it (does play stop?), whether it comes straight after a stoppage (does it restart
    play?), and whether the same side acts just before it (the actor had the ball) and just after it
    (the ball stayed). A challenge either side can come out of goes to the side that is on the ball
    at the next unambiguous event."""
    path = out / "events.tsv"
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        col = {c: k for k, c in enumerate(header)}
        keep = ["game_id", "league", "season", "date", "half", "clock", "t", "team", "opponent",
                "venue", "home_score", "away_score", "goal_for", "template",
                *[f"p{k}{part}" for k in range(1, SLOTS + 1) for part in ("", "_team")]]
        cols = {c: [] for c in keep}
        for line in fh:
            r = line.rstrip("\n").split("\t")
            for c in keep:
                v = r[col[c]] if col[c] < len(r) else ""
                cols[c].append(int(v or 0) if c == "t" else sys.intern(v))
    gid, half, t, team, tpl = cols["game_id"], cols["half"], cols["t"], cols["team"], cols["template"]
    n = len(gid)
    first = [i == 0 or gid[i - 1] != gid[i] or half[i - 1] != half[i] for i in range(n)]
    last = [i == n - 1 or first[i + 1] for i in range(n)]
    starts, ends, learned = _learned_roles(tpl, team, t, first, last)

    def role(i: int) -> str:
        if starts[i]:
            return "hold"
        if not team[i]:
            return "contest"
        r = learned[tpl[i]][0]
        if r:
            return r
        return "hold" if team[i - 1] == team[i] else "contest"

    roles = [role(i) for i in range(n)]
    # The side on the ball at the next unambiguous event of the same phase.
    holder_next: list[str] = [""] * n
    nxt = ""
    for i in range(n - 1, -1, -1):
        if ends[i]:
            nxt = ""
        holder_next[i] = nxt
        if roles[i] != "contest" and team[i]:
            nxt = team[i]

    seq, phase, poss, pteam = [0] * n, [0] * n, [0] * n, [""] * n
    phase_t0, poss_t0 = [0] * n, [0] * n
    s = ph = po = 0
    cur = pending = ""
    t_ph = t_po = 0
    for i in range(n):
        if i == 0 or gid[i - 1] != gid[i]:
            s = ph = po = 0
            cur = pending = ""
        s += 1
        new = False
        if starts[i]:
            ph += 1
            t_ph = t[i]
            cur, pending, new = team[i], "", True
        elif pending and pending != cur:
            cur, new = pending, True
        owner = (cols["goal_for"][i] or
                 (team[i] if roles[i] != "contest" else
                  team[i] if team[i] and team[i] == holder_next[i] else cur))
        if owner and owner != cur:
            cur, new = owner, True
        if new:
            po += 1
            t_po = t[i]
        seq[i], phase[i], poss[i], pteam[i] = s, ph, po, cur
        phase_t0[i], poss_t0[i] = t_ph, t_po
        after = learned.get(tpl[i], [""] * 2)[1] if roles[i] == "hold" else ""
        if roles[i] == "win" or after == "keep":
            pending = team[i]
        elif after == "lose":
            pending = cols["opponent"][i]
        else:
            pending = holder_next[i] or cur

    # ── events.tsv and goals.tsv, each row with its phase and possession ──
    tmp = out / "events.tsv.tmp"
    goals_fh = open(out / "goals.tsv", "w", encoding="utf-8")
    new_header = header + SEGMENT_COLUMNS
    goals_fh.write("\t".join(new_header) + "\n")
    gcol = col["goal_for"]
    with open(path, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
        src.readline()
        dst.write("\t".join(new_header) + "\n")
        for i, line in enumerate(src):
            r = line.rstrip("\n").split("\t")
            extra = [seq[i], phase[i], int(starts[i]), int(ends[i]), t[i] - phase_t0[i], poss[i],
                     pteam[i], t[i] - poss_t0[i], roles[i]]
            text = "\t".join(r + [_clean(v) for v in extra]) + "\n"
            dst.write(text)
            if gcol < len(r) and r[gcol]:
                goals_fh.write(text)
    goals_fh.close()
    os.replace(tmp, path)
    te["columns"], tg["columns"] = new_header, new_header
    te["doc"] = {**te["doc"], **SEGMENT_DOC}

    # ── possessions.tsv: one row per possession ──
    pcols = ["game_id", "league", "season", "date", "half", "phase", "poss", "team", "opponent",
             "venue", "state", "clock", "t_start", "t_end", "duration", "seq_first", "seq_last",
             "n_events", "n_opp", "restart", "start_template", "start_player", "prev_end_template",
             "prev_end_player", "end_template", "end_player", "outcome", "goal_for", "goal_by",
             "players", "phase_restart", "phase_restart_team", "phase_t0", "phase_stop", "phase_t1"]
    tposs = _open(out / "possessions.tsv", pcols, {
        "(all)": "one row per possession in the footage (ONLY the games with video): a spell of one "
                 "side on the ball, inferred from the order of the events; its events are the rows of "
                 "events with the same game_id and poss",
        "team": "the side on the ball", "venue": "home/away of `team`",
        "state": "`team`'s game state at its first event: leading, level or trailing",
        "clock": "match clock of its first event", "t_start": "t of its first event",
        "t_end": "t of its last event", "duration": "t_end - t_start, seconds",
        "seq_first": "events.seq of its first event", "seq_last": "events.seq of its last event",
        "n_events": "events in it", "n_opp": "events in it made by the opponent (touches that did "
                                             "not win the ball); 0 = no opponent touch at all",
        "restart": "1 when it began with the restart of play (its phase's first event)",
        "start_template": "template of its first event (how it began: a restart, or e.g. the "
                          "interception or the first touch after the other side lost the ball)",
        "start_player": "p1 of its first event",
        "prev_end_template": "template of the last event of the possession before it in the same "
                             "phase (how the other side lost the ball); '' when it began a phase",
        "prev_end_player": "p1 of that event (the player who lost the ball)",
        "end_template": "template of its last event", "end_player": "p1 of its last event",
        "outcome": "goal (a goal was scored in it), stopped (play stopped at its end: out of play, "
                   "foul, offside...), lost (the other side got the ball in open play)",
        "goal_for": "the side the goal counted for, when outcome = goal",
        "goal_by": "p1 of the goal event (the scorer, or the own-goal scorer)",
        "players": "`team`'s players named in it, in order of first involvement, `; `-separated",
        "phase_restart": "template of its phase's first event: how play had (re)started, e.g. the "
                         "kick-off, throw-in, corner, free kick or goal kick wording",
        "phase_restart_team": "the side that restarted play",
        "phase_t0": "t of the phase's first event", "phase_stop": "template of the phase's last event",
        "phase_t1": "t of the phase's last event"})
    phase_first: dict[tuple[str, int], int] = {}
    phase_last: dict[tuple[str, int], int] = {}
    for i in range(n):
        phase_first.setdefault((gid[i], phase[i]), i)
        phase_last[(gid[i], phase[i])] = i
    i = 0
    prev_end = None
    while i < n:
        j = i
        while j + 1 < n and gid[j + 1] == gid[i] and poss[j + 1] == poss[i]:
            j += 1
        side = pteam[i]
        opp = (cols["opponent"][i] if team[i] == side else team[i]) if side else ""
        home_side = (cols["venue"][i] == "home") == (team[i] == side)
        hs, as_ = cols["home_score"][i], cols["away_score"][i]
        state = ""
        if side and hs.isdigit() and as_.isdigit() and cols["venue"][i]:
            mine, theirs = (int(hs), int(as_)) if home_side else (int(as_), int(hs))
            state = "leading" if mine > theirs else "trailing" if mine < theirs else "level"
        players: list[str] = []
        goal_for = goal_by = ""
        for k in range(i, j + 1):
            for slot in range(1, SLOTS + 1):
                p = cols[f"p{slot}"][k]
                if p and cols[f"p{slot}_team"][k] == side and p not in players:
                    players.append(p)
            if cols["goal_for"][k] and not goal_for:
                goal_for, goal_by = cols["goal_for"][k], cols["p1"][k]
        key = (gid[i], phase[i])
        pf, pl = phase_first[key], phase_last[key]
        begins = pf == i
        if begins:
            prev_end = None
        outcome = "goal" if goal_for else "stopped" if pl == j else "lost"
        venue = ("home" if home_side else "away") if cols["venue"][i] and side else ""
        _row(tposs, [gid[i], cols["league"][i], cols["season"][i], cols["date"][i], half[i],
                     phase[i], poss[i], side, opp, venue, state, cols["clock"][i], t[i], t[j],
                     t[j] - t[i], seq[i], seq[j], j - i + 1,
                     sum(1 for k in range(i, j + 1) if team[k] and team[k] != side),
                     int(begins), tpl[i], cols["p1"][i],
                     tpl[prev_end] if prev_end is not None else "",
                     cols["p1"][prev_end] if prev_end is not None else "",
                     tpl[j], cols["p1"][j], outcome, goal_for, goal_by, "; ".join(players),
                     tpl[pf], team[pf], t[pf], tpl[pl], t[pl]])
        prev_end = j
        i = j + 1
    tposs["fh"].close()
    return tposs, learned


# ── goal chains: who scored, who assisted, who made the pass before the assist ──

_SLOT_REF = re.compile(r"\{(\d)\}")
_CLAUSE_SPLIT = re.compile(r", |\. |; ")
#: A clause is checked against the next goal of its phase at most this many events ahead.
CREDIT_REACH = 4
#: A clause credits a goal when its last-named player scores that next goal this often, over at
#: least this many uses.
CREDIT_SHARE, CREDIT_MIN = 0.9, 10
#: How far back from a goal (events, same phase) its assist and final pass are looked for, and how
#: far back from the assist the pass to the assister is.
GOAL_REACH, SECOND_REACH = 12, 8
#: A scoring move runs back through an opponent spell that lasted at most this long and in which
#: the opponent made no wording of a side on the ball: the opponent touched it but never had it.
BRIDGE_S = 5
#: `build_up` shows a move of more events than this as its first BUILD_HEAD and last BUILD_TAIL.
BUILD_MAX, BUILD_HEAD, BUILD_TAIL = 14, 3, 10
#: Winning the ball is a part in the goal (`won_ball`) when the goal came at most this long after.
WON_BALL_S = 20


def _clauses(template: str) -> list[tuple[str, list[int]]]:
    """Each clause of a template that names a player: (the clause with its slot numbers blanked,
    the slot numbers in order)."""
    out = []
    for clause in _CLAUSE_SPLIT.split(template.rstrip(".")):
        nums = [int(x) for x in _SLOT_REF.findall(clause)]
        if nums:
            out.append((_SLOT_REF.sub("{}", clause), nums))
    return out


def _game_rows(path: Path, keep: list[str]) -> Iterator[list[dict]]:
    """events.tsv one game at a time, each row a dict of the `keep` columns."""
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx = [(c, header.index(c)) for c in keep]
        game, cur = None, []
        for line in fh:
            r = line.rstrip("\n").split("\t")
            row = {c: (r[k] if k < len(r) else "") for c, k in idx}
            if row["game_id"] != game and cur:
                yield cur
                cur = []
            game = row["game_id"]
            cur.append(row)
        if cur:
            yield cur


def _next_goal(ev: list[dict], i: int):
    for j in range(i + 1, min(len(ev), i + 1 + CREDIT_REACH)):
        if ev[j]["phase"] != ev[i]["phase"]:
            return None
        if ev[j]["goal_for"]:
            return ev[j]
    return None


def learn_credit_clauses(path: Path, keep: list[str]) -> set[str]:
    """The clauses with which the footage credits a goal to someone: those whose last-named player
    scores the next goal of the phase (within CREDIT_REACH events) nearly every time they occur."""
    uses: Counter = Counter()
    hits: Counter = Counter()
    for ev in _game_rows(path, keep):
        for i, e in enumerate(ev):
            found = {(g, tuple(ns)) for g, ns in _clauses(e["template"])}
            if not found:
                continue
            nxt = _next_goal(ev, i)
            for generic, nums in found:
                last = e[f"p{nums[-1]}"]
                if not last:
                    continue
                uses[generic] += 1
                hits[generic] += nxt is not None and nxt["p1"] == last
    return {g for g in uses if uses[g] >= CREDIT_MIN and hits[g] / uses[g] >= CREDIT_SHARE}


def _credited(e: dict, credit: set[str], scorer: str) -> int:
    """The slot of the player an event credits with the assist for `scorer`'s goal, else 0: the
    first player its crediting clause names besides the scorer, or the event's actor."""
    for generic, nums in _clauses(e["template"]):
        if generic in credit and e[f"p{nums[-1]}"] == scorer:
            slot = nums[0] if len(nums) > 1 else 1
            return slot if e[f"p{slot}"] and e[f"p{slot}"] != scorer else 0
    return 0


def _scoring_move(ev: list[dict], g: int, side: str) -> dict:
    """The move that produced the goal at `ev[g]`: back through the phase while the ball is
    `side`'s, and through opponent spells in which the opponent never had it under control (none
    of its own events is a wording of the side on the ball, and the spell is at most BRIDGE_S
    long). Returns where the move starts, how it began, who won the ball, and its build-up text."""
    ph = ev[g]["phase"]
    start = i = g
    while i > 0 and ev[i - 1]["phase"] == ph:
        j = i - 1
        if ev[j]["poss_team"] == side:
            start = i = j
            continue
        k = j
        while k > 0 and ev[k - 1]["phase"] == ph and ev[k - 1]["poss"] == ev[j]["poss"]:
            k -= 1
        spell = ev[k:j + 1]
        held = any(x["team"] and x["team"] != side and x["ball_effect"] == "hold" for x in spell)
        if held or int(ev[j]["t"]) - int(ev[k]["t"]) > BRIDGE_S:
            break
        i = k
    won = ev[start - 1] if start > 0 and ev[start - 1]["phase"] == ph else None
    move = {"start": start, "from": "won" if won is not None else "restart",
            "won_player": "", "won_template": "", "won_at": -1, "won_slot": 0, "lines": []}
    if won is not None:
        for at in (start - 1, start):
            e = ev[at]
            slot = next((k for k in range(1, SLOTS + 1)
                         if e[f"p{k}"] and e[f"p{k}_team"] == side), 0)
            if slot:
                move.update(won_player=e[f"p{slot}"], won_template=e["template"], won_at=at,
                            won_slot=slot)
                break
        first = won
    else:
        first = ev[start]
        # What earned the restart: the end of the previous phase of the same half, unless that
        # phase ended in a goal.
        p = start - 1
        if (p >= 0 and ev[p]["game_id"] == ev[start]["game_id"] and ev[p]["half"] == ev[start]["half"]
                and not ev[p]["goal_for"]):
            q = p - 1 if p > 0 and ev[p - 1]["phase"] == ev[p]["phase"] else p
            move["lines"] = [f"{ev[x]['clock']} [before the restart] {ev[x]['caption']}"
                             for x in range(q, p + 1)]
    body = ([won] if won is not None else []) + ev[start:g + 1]

    def line(e: dict) -> str:
        mark = "[opp] " if e["team"] and e["team"] != side else ""
        return f"{e['clock']} {mark}{e['caption']}"

    if len(body) > BUILD_MAX:
        cut = len(body) - BUILD_HEAD - BUILD_TAIL
        shown = ([line(e) for e in body[:BUILD_HEAD]] + [f"... ({cut} more events) ..."]
                 + [line(e) for e in body[-BUILD_TAIL:]])
    else:
        shown = [line(e) for e in body]
    move["lines"] += shown
    move["t"] = int(ev[g]["t"]) - int(first["t"])
    in_move = ev[start:g + 1]
    move["events"] = len(in_move)
    move["passes"] = sum(1 for x in in_move if x["p1"] and x["p1_team"] == side
                         and x["p2"] and x["p2_team"] == side and x["p2"] != x["p1"])
    move["opp"] = sum(1 for x in in_move if x["team"] and x["team"] != side)
    return move


def build_goal_chains(out: Path) -> list[dict]:
    """`goal_chains.tsv` (one row per goal in the footage, with the scorer, the credited assist,
    the final pass to the scorer and the pass to the assister before the assist, and how the move
    and its phase began) and `goal_involvements.tsv` (the same, one player's part per row)."""
    path = out / "events.tsv"
    keep = ["game_id", "league", "season", "date", "home", "away", "half", "clock", "t", "team",
            "opponent", "home_score", "away_score", "goal_for", "caption", "template",
            *[f"p{k}{part}" for k in range(1, SLOTS + 1) for part in ("", "_team", "_pos")],
            "seq", "phase", "phase_t", "poss", "poss_team", "poss_t", "ball_effect"]
    credit = learn_credit_clauses(path, keep)
    _, poss_rows = _read_tsv(out / "possessions.tsv")
    possessions = {(r["game_id"], r["poss"]): r for r in poss_rows}
    del poss_rows

    who = ["player", "pos", "template", "caption", "seq"]
    gcols = ["game_id", "league", "season", "date", "half", "clock", "t", "seq", "goal_no", "team",
             "opponent", "venue", "for_before", "against_before", "state_before", "for_after",
             "against_after", "own_goal", *[f"scorer_{c}" for c in who],
             *[f"assist_{c}" for c in who], *[f"final_pass_{c}" for c in who],
             *[f"second_assist_{c}" for c in who],
             "phase", "phase_restart", "phase_restart_team", "phase_t", "poss", "poss_start",
             "poss_start_player", "poss_prev_end", "poss_prev_end_player", "poss_t", "poss_events",
             "poss_team_passes", "poss_opp", "players", "move_from", "move_won_player",
             "move_won_template", "move_seq", "move_t", "move_events", "move_passes", "move_opp",
             "build_up"]
    role_doc = ("`_player` (as in the box scores), `_pos` (his position), `_template` (the wording "
                "of what he did: delivery, body part, placement...), `_caption`, `_seq` (events.seq)")
    tgc = _open(out / "goal_chains.tsv", gcols, {
        "(all)": "one row per goal in the footage (ONLY the games with video): who scored it, who "
                 "made it and how the move began. Use it for 'what did X do on each goal', a "
                 "player's part or role in goals, assister-scorer pairs, how goals were set up "
                 "or finished",
        "goal_no": "the goal's number in its game (1, 2, ...)",
        "team": "the side the goal counted for", "venue": "home/away of `team`",
        "for_before": "`team`'s goals before it", "against_before": "the opponent's",
        "state_before": "`team` was leading, level or trailing before it",
        "for_after": "`team`'s goals after it", "against_after": "the opponent's",
        "own_goal": "1 when the scorer is the opponent's player (an own goal)",
        "<scorer_*>": "the scorer (or own-goal scorer) and the goal event: " + role_doc,
        "<assist_*>": "the assist the footage credits for this goal (a pass, a cross, or a duel "
                      "won), '' when none is credited: " + role_doc,
        "<final_pass_*>": "the last event before the goal, in the same phase, in which a "
                          "team-mate played the ball to the scorer (usually the credited assist; "
                          "also filled when no assist is credited)",
        "<second_assist_*>": "the pass to the credited assister just before the assist (the "
                             "penultimate pass); '' when there is no credited assist or the "
                             "assister did not get the ball from a team-mate",
        "phase_restart": "how play had (re)started before this goal: the template of its "
                         "phase's first event (kick-off, throw-in, corner, free kick, goal kick...)",
        "phase_restart_team": "the side that restarted play",
        "phase_t": "seconds from that restart to the goal",
        "poss_start": "template of the first event of the scoring possession, which ends at ANY "
                      "opponent touch, so it can be a brief spell after a defender's failed "
                      "interception: for how the move began use move_*",
        "poss_start_player": "p1 of that event",
        "poss_prev_end": "template of the last event of the possession before, in the same phase; "
                         "'' when the possession began the phase",
        "poss_prev_end_player": "p1 of that event",
        "poss_t": "seconds from the start of the scoring possession to the goal",
        "poss_events": "events in the scoring possession up to and including the goal",
        "poss_team_passes": "events in it in which a `team` player played the ball to a team-mate",
        "poss_opp": "events in it made by the opponent (touches that did not win the ball)",
        "players": "`team`'s players named in the scoring possession, in order, `; `-separated",
        "move_from": "how the scoring move began: `won` (`team` won the ball from the opponent "
                     "in open play) or `restart` (`team`'s own restart of play began it: see "
                     "phase_restart). The move runs back through opponent touches that never "
                     f"controlled the ball (no pass or carry of theirs, at most {BRIDGE_S} s)",
        "move_won_player": "when move_from = won, the `team` player who won the ball",
        "move_won_template": "the wording of the event in which he won it (a tackle, an "
                             "interception, a duel, or an opponent's pass that went to him)",
        "move_seq": "events.seq of the move's first `team` event",
        "move_t": "seconds from the ball being won (or the restart) to the goal",
        "move_events": "events from the move's first `team` event to the goal",
        "move_passes": "passes between `team` players in the move",
        "move_opp": "opponent touches inside the move (that did not win the ball)",
        "build_up": "the scoring move as text, ` | `-separated `clock caption` lines: from the "
                    "event in which the ball was won (or from what stopped play before the "
                    "restart, marked [before the restart]) to the goal; [opp] marks the "
                    f"opponent's events; a move of more than {BUILD_MAX} events shows its first "
                    f"{BUILD_HEAD} and last {BUILD_TAIL}. Read it for how a goal was created: "
                    "the recovery, the route, the delivery and the finish"})
    tgi = _open(out / "goal_involvements.tsv",
                ["game_id", "league", "season", "date", "half", "clock", "t", "goal_no", "team",
                 "opponent", "for_after", "against_after", "scorer", "player", "player_team",
                 "player_pos", "involvement", "template", "caption", "seq"], {
        "(all)": "one row per player's direct part in a goal in the footage (ONLY the games with "
                 "video); the same goal has a row per person involved. A player's goal "
                 "involvements in order are `WHERE player = ... ORDER BY date, t`",
        "team": "the side the goal counted for", "scorer": "who scored it",
        "player": "the player this row is about", "player_team": "his side",
        "involvement": "scorer, own_goal (scored into his own net), assist (the credited assist), "
                       "second_assist (the pass to the assister before the assist), "
                       "final_pass (the last pass to the scorer when no assist is credited), or "
                       f"won_ball (won the ball that began the scoring move, at most "
                       f"{WON_BALL_S} s before the goal; see goal_chains.move_*)",
        "template": "the wording of what he did", "caption": "the event", "seq": "events.seq"})

    def part(e: dict | None, slot: int) -> list:
        if e is None:
            return [""] * len(who)
        return [e[f"p{slot}"], e[f"p{slot}_pos"], e["template"], e["caption"], e["seq"]]

    def involve(goal: list, e: dict, slot: int, kind: str) -> None:
        _row(tgi, [*goal, e[f"p{slot}"], e[f"p{slot}_team"], e[f"p{slot}_pos"], kind,
                   e["template"], e["caption"], e["seq"]])

    for ev in _game_rows(path, keep):
        goal_no = 0
        for g, e in enumerate(ev):
            if not e["goal_for"]:
                continue
            goal_no += 1
            side = e["goal_for"]
            home_side = side == e["home"]
            opp = e["away"] if home_side else e["home"]
            hs, as_ = int(e["home_score"] or 0), int(e["away_score"] or 0)
            fb, ab = (hs, as_) if home_side else (as_, hs)
            scorer = e["p1"]
            own = bool(scorer) and e["p1_team"] != side
            assist = final = second = None
            a_slot = b = 0
            i = g - 1
            while i >= 0 and ev[i]["phase"] == e["phase"] and g - i <= GOAL_REACH and not own:
                x = ev[i]
                if assist is None:
                    a_slot = _credited(x, credit, scorer)
                    if a_slot:
                        assist, b = x, i
                if (final is None and x["p1"] and x["p1"] != scorer and x["p1_team"] == side
                        and x["p2"] == scorer):
                    final = x
                if assist is not None and final is not None:
                    break
                i -= 1
            if assist is not None:
                assister = assist[f"p{a_slot}"]
                i = b - 1
                while i >= 0 and ev[i]["phase"] == e["phase"] and b - i <= SECOND_REACH:
                    x = ev[i]
                    if x["p1"] == assister:
                        i -= 1
                        continue
                    if x["p1"] and x["p1_team"] == side:
                        if x["p2"] == assister:
                            second = x
                        break
                    if x["poss"] != assist["poss"]:
                        break
                    i -= 1
            ps = possessions.get((e["game_id"], e["poss"]), {})
            in_poss = [x for x in ev[:g + 1] if x["poss"] == e["poss"]]
            passes = sum(1 for x in in_poss if x["p1"] and x["p1_team"] == side
                         and x["p2"] and x["p2_team"] == side and x["p2"] != x["p1"])
            n_opp = sum(1 for x in in_poss if x["team"] and x["team"] != side)
            players: list[str] = []
            for x in in_poss:
                for k in range(1, SLOTS + 1):
                    if x[f"p{k}"] and x[f"p{k}_team"] == side and x[f"p{k}"] not in players:
                        players.append(x[f"p{k}"])
            move = _scoring_move(ev, g, side)
            when = [e["game_id"], e["league"], e["season"], e["date"], e["half"], e["clock"], e["t"]]
            _row(tgc, [*when, e["seq"], goal_no, side, opp, ("home" if home_side else "away"),
                       fb, ab, "leading" if fb > ab else "trailing" if fb < ab else "level",
                       fb + 1, ab, int(own), *part(e, 1),
                       *part(assist, a_slot), *part(final, 1), *part(second, 1),
                       e["phase"], ps.get("phase_restart", ""), ps.get("phase_restart_team", ""),
                       e["phase_t"], e["poss"], ps.get("start_template", ""),
                       ps.get("start_player", ""), ps.get("prev_end_template", ""),
                       ps.get("prev_end_player", ""), e["poss_t"], len(in_poss), passes, n_opp,
                       "; ".join(players), move["from"], move["won_player"],
                       move["won_template"], ev[move["start"]]["seq"], move["t"], move["events"],
                       move["passes"], move["opp"], " | ".join(move["lines"])])
            goal = [*when, goal_no, side, opp, fb + 1, ab, scorer]
            if scorer:
                involve(goal, e, 1, "own_goal" if own else "scorer")
            if assist is not None:
                involve(goal, assist, a_slot, "assist")
            elif final is not None:
                involve(goal, final, 1, "final_pass")
            if second is not None:
                involve(goal, second, 1, "second_assist")
            if move["won_player"] and move["t"] <= WON_BALL_S:
                involve(goal, ev[move["won_at"]], move["won_slot"], "won_ball")
    tgc["fh"].close()
    tgi["fh"].close()
    return [tgc, tgi]


# ── match sheets: the box scores per game, with each side's result ─────────────

_ZONE_PART = re.compile(rf"({_NUM})([A-Za-z]+)")


def _read_tsv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        rows = [dict(zip(header, line.rstrip("\n").split("\t"))) for line in fh]
    return header, rows


def _num(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _fmt(value: float):
    return int(value) if float(value).is_integer() else round(value, 2)


def _zone_letters(texts: Iterable[str]) -> list[str]:
    """The order the zone breakdowns write their letters in, read off the fullest one."""
    best: list[str] = []
    for text in texts:
        for piece in (text or "").split("; "):
            letters = [letter for _, letter in _ZONE_PART.findall(piece.rsplit(": ", 1)[-1])]
            if len(letters) > len(best):
                best = letters
    return best


def _sum_zones(texts: Iterable[str], order: list[str]) -> str:
    """`Zone: 1S/11P; ...` strings added zone by zone and letter by letter, in the same format."""
    total: dict[str, dict[str, float]] = {}
    rank = {letter: k for k, letter in enumerate(order)}
    for text in texts:
        for piece in (text or "").split("; "):
            if ": " not in piece:
                continue
            zone, counts = piece.rsplit(": ", 1)
            for n, letter in _ZONE_PART.findall(counts):
                z = total.setdefault(zone.strip(), {})
                z[letter] = z.get(letter, 0.0) + float(n)
    return "; ".join(f"{zone}: " + "/".join(f"{_fmt(parts[letter])}{letter}" for letter in
                                            sorted(parts, key=lambda x: rank.get(x, len(rank))))
                     for zone, parts in sorted(total.items()))


def _game_stats(halves: list[dict], stat_cols: list[str]) -> list:
    """Stat columns summed over the halves; a `X_pct` is recomputed from the sums of `X_succ`
    and `X` (a percentage cannot be added)."""
    tot = {c: sum(_num(h.get(c)) for h in halves) for c in stat_cols if not c.endswith("_pct")}
    out = []
    for c in stat_cols:
        if c.endswith("_pct"):
            base = c[:-4]
            whole, succ = tot.get(base), tot.get(base + "_succ")
            out.append(round(100 * succ / whole, 1) if whole and succ is not None else "")
        else:
            out.append(_fmt(tot[c]))
    return out


def build_game_tables(out: Path) -> list:
    """`team_games.tsv` and `player_games.tsv`: the per-half box scores added up per game, each row
    carrying that side's score, result and points, so a whole-game or season question over every
    game is one query without summing halves or working out who won."""
    _, games = _read_tsv(out / "games.tsv")
    t_header, t_rows = _read_tsv(out / "team_halves.tsv")
    p_header, p_rows = _read_tsv(out / "player_halves.tsv")
    t_stats = t_header[t_header.index("half") + 1: t_header.index("zones")]
    p_stats = p_header[p_header.index("positions") + 1: p_header.index("zones")]
    letters = _zone_letters(r["zones"] for r in t_rows)

    def outcome(gid: str, team: str) -> list:
        g = by_id[gid]
        mine, theirs = ("home", "away") if team == g["home"] else ("away", "home")
        gf, ga = g[f"{mine}_score"], g[f"{theirs}_score"]
        hf, ha = g[f"ht_{mine}"], g[f"ht_{theirs}"]
        res = pts = ""
        if gf != "" and ga != "":
            d = int(gf) - int(ga)
            res, pts = ("W", 3) if d > 0 else ("L", 0) if d < 0 else ("D", 1)
        return [mine, gf, ga, hf, ha, res, pts, g["has_video"]]

    by_id = {g["game_id"]: g for g in games}
    base = ["game_id", "league", "season", "date", "team", "opponent", "venue", "goals_for",
            "goals_against", "ht_for", "ht_against", "result", "points", "has_video"]
    base_doc = {"team": "the side this row is about", "opponent": "the other side",
                "venue": "home/away of `team`",
                "goals_for": "`team`'s final score (game_info)", "goals_against": "opponent's final score",
                "ht_for": "`team`'s half-time score (as in games.tsv)", "ht_against": "opponent's",
                "result": "`team`'s result: W, D or L", "points": "`team`'s league points: 3, 1 or 0",
                "has_video": "1 when the game also has footage (rows in events.tsv)"}
    sum_doc = ("box-score columns as in team_halves/player_halves, ADDED over the game's halves "
               "(`X_pct` recomputed from the summed `X_succ`/`X`)")

    # ── one row per team per game, its opponent's figures beside its own ──
    halves: dict[tuple[str, str], list[dict]] = {}
    for r in t_rows:
        halves.setdefault((r["game_id"], r["team"]), []).append(r)
    lineups: dict[tuple[str, str], list[str]] = {}
    for r in p_rows:
        if r["half"] == "1H" and r["positions"]:
            lineups.setdefault((r["game_id"], r["team"]), []).append(r["positions"].split(",")[0].strip())
    tg = _open(out / "team_games.tsv",
               [*base, "positions_1h", *t_stats, *[f"opp_{c}" for c in t_stats], "zones"],
               {"(all)": "one row per team per game, for EVERY game (box scores exist for all of "
                         "them, with or without footage); the same game appears once per side",
                **base_doc,
                "positions_1h": "first position of each player the box score lists for `team` in "
                                "the 1st half (starters, plus anyone who came on before half-time)",
                "<stats>": sum_doc, "opp_<stats>": "the same, for the opponent in that game",
                "zones": "`team`'s zone breakdown summed over the game, G/S/P = goals/shots/passes"})
    for g in games:
        gid = g["game_id"]
        for team, opp in ((g["home"], g["away"]), (g["away"], g["home"])):
            mine, theirs = halves.get((gid, team), []), halves.get((gid, opp), [])
            if not mine:
                continue
            _row(tg, [gid, g["league"], g["season"], g["date"], team, opp, *outcome(gid, team),
                      ", ".join(lineups.get((gid, team), [])),
                      *_game_stats(mine, t_stats), *_game_stats(theirs, t_stats),
                      _sum_zones((h["zones"] for h in mine), letters)])
    tg["fh"].close()

    # ── one row per player per game ──
    per_player: dict[tuple[str, str, str], list[dict]] = {}
    for r in p_rows:
        per_player.setdefault((r["game_id"], r["team"], r["player"]), []).append(r)
    pg = _open(out / "player_games.tsv",
               [*base[:6], "player", "in_1h", "in_2h", "first_position", "positions", *base[6:],
                *p_stats, "zones"],
               {"(all)": "one row per player per game he appears in the box score, for EVERY game; "
                         "venue to has_video describe the player's side, as in team_games",
                "team": "the player's side",
                "in_1h": "1 when he is in the 1st-half box score (started, or came on before half-time)",
                "in_2h": "1 when he is in the 2nd-half box score; in_1h = 0 and in_2h = 1 means he "
                         "came on at or after half-time",
                "first_position": "the first position listed in the first half he played",
                "positions": "every position he was listed at in the game, in order",
                "<stats>": sum_doc, "zones": "his zone breakdown summed over the game"})
    for (gid, team, player), hs in per_player.items():
        if gid not in by_id:
            continue
        g = by_id[gid]
        hs = sorted(hs, key=lambda h: h["half"])
        seen_pos: list[str] = []
        for h in hs:
            for p in h["positions"].split(","):
                if p.strip() and p.strip() not in seen_pos:
                    seen_pos.append(p.strip())
        opp = g["away"] if team == g["home"] else g["home"]
        halves_in = {h["half"] for h in hs}
        _row(pg, [gid, g["league"], g["season"], g["date"], team, opp, player,
                  int("1H" in halves_in), int("2H" in halves_in), seen_pos[0] if seen_pos else "",
                  ", ".join(seen_pos), *outcome(gid, team), *_game_stats(hs, p_stats),
                  _sum_zones((h["zones"] for h in hs), letters)])
    pg["fh"].close()
    return [tg, pg]


def _write_readme(out: Path, tables: list) -> None:
    lines = [
        "[Tables] `tables/` holds the corpus flattened into tab-separated files, built from the files "
        "described below. Line 1 of each is its header; every row is one fact and carries its "
        "game_id, league, season and date, so one `awk -F'\\t'` pass over one file answers a question "
        "that spans many games. Columns are listed below as number:name, the numbers awk uses.",
        "",
    ]
    for t in tables:
        lines.append(f"tables/{t['path'].name} — {t['rows']:,} rows")
        named = [c for c in t["columns"] if c in t["doc"]]
        lines.append("    columns: " + " ".join(f"{k}:{c}" for k, c in enumerate(t["columns"], 1)))
        for c in named:
            lines.append(f"    {c}: {t['doc'][c]}")
        for k, v in t["doc"].items():
            if k.startswith("<") or k.startswith("("):
                lines.append(f"    {k}: {v}")
        lines.append("")
    (out / "README.txt").write_text("\n".join(lines))


# ── the representation ─────────────────────────────────────────────────────────


class RawFilesTables(RawFiles):
    """The corpus tree unchanged, plus `tables/`: the same facts as flat, one-row-per-fact TSVs,
    with every caption split into a name-free template and the players it names."""

    name = "raw_files_tables_event_slots_match_sheets_possessions_goal_chains_goal_moves"

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        for _ in records:
            pass
        root = Path(self.corpus.root)
        tree = Path(self.build_dir) / TREE
        _mirror(root, tree)
        counts = build_tables(root, tree / TABLES)
        self.notes["tables"] = counts
        yield from ()

    def env_description(self) -> str:
        base = self.corpus_description("raw_files")
        readme = Path(self.backend.corpus_root) / TABLES / "README.txt"
        if not readme.is_file():
            return base
        return base.strip() + "\n\n" + readme.read_text().strip()


# ── SQL over the tables ────────────────────────────────────────────────────────

_INT = re.compile(r"^-?\d+$")
_REAL = re.compile(r"^-?(?:\d+\.?\d*|\.\d+)$")

_DBS: dict[str, sqlite3.Connection] = {}
_DB_LOCK = threading.Lock()


def _regexp(pattern, value) -> bool:
    if value is None or pattern is None:
        return False
    return re.search(pattern, str(value)) is not None


def _tsv_rows(path: Path, width: int) -> Iterator[list[str]]:
    with open(path, encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            r = line.rstrip("\n").split("\t")
            yield r + [""] * (width - len(r)) if len(r) < width else r[:width]


def load_tables(tables_dir: Path) -> sqlite3.Connection:
    """Every `*.tsv` in `tables_dir` as a table of the same name, in one in-memory database.
    Two streaming passes per file: one to learn each column's type, one to insert."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.create_function("REGEXP", 2, _regexp, deterministic=True)
    for path in sorted(tables_dir.glob("*.tsv")):
        table = path.stem
        with open(path, encoding="utf-8") as fh:
            header = fh.readline().rstrip("\n").split("\t")
        width = len(header)
        kinds = ["INTEGER"] * width
        seen = [False] * width
        for r in _tsv_rows(path, width):
            for k, v in enumerate(r):
                if v == "" or kinds[k] == "TEXT":
                    continue
                seen[k] = True
                if kinds[k] == "INTEGER" and _INT.match(v):
                    continue
                kinds[k] = "REAL" if _REAL.match(v) else "TEXT"
        types = ["TEXT" if c == "id" or c.endswith("_id") or not seen[k] else kinds[k]
                 for k, c in enumerate(header)]
        cols = ", ".join(f'"{c}" {t}' for c, t in zip(header, types))
        conn.execute(f'CREATE TABLE "{table}" ({cols})')
        numeric = [k for k, t in enumerate(types) if t != "TEXT"]

        def rows():
            for r in _tsv_rows(path, width):
                for k in numeric:
                    if r[k] == "":
                        r[k] = None
                yield r

        conn.executemany(f'INSERT INTO "{table}" VALUES ({", ".join("?" * width)})', rows())
        for c in ("game_id", "player", "team", "name", "template", "p1", "p2"):
            if c in header:
                conn.execute(f'CREATE INDEX "ix_{table}_{c}" ON "{table}" ("{c}")')
    conn.commit()
    conn.execute("PRAGMA query_only = ON")
    return conn


def tables_db(tables_dir: Path) -> sqlite3.Connection:
    key = str(tables_dir.resolve())
    with _DB_LOCK:
        if key not in _DBS:
            _DBS[key] = load_tables(tables_dir)
        return _DBS[key]


def schema_text(conn: sqlite3.Connection) -> str:
    lines = []
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
        n = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        lines.append(f"{table} ({n:,} rows): " + ", ".join(f"{c[1]} {c[2]}" for c in cols))
    return "\n".join(lines)


class SqlTool(Tool):
    """One read-only SQLite query over the tables."""

    name = "sql"
    description = (
        "Run one read-only SQLite query over the corpus tables and get the result as tab-separated "
        "rows with a header. Every file `tables/<name>.tsv` is a table `<name>` with the file's own "
        "column names (listed with their types in the corpus description). Supports joins, GROUP BY, "
        "CTEs (WITH ...), window functions, CASE, and `x REGEXP 'pattern'` (Python regex, "
        "case-sensitive; LIKE is case-insensitive for ASCII). The query may span several lines. "
        "Numeric columns are numbers, so arithmetic and comparisons work directly; use `1.0*a/b` for "
        "a ratio. Empty numeric cells are NULL, empty text cells are ''. At most {max_rows} rows are "
        "returned: aggregate, or add ORDER BY and LIMIT.")
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "a single SELECT (or WITH ... SELECT) statement"},
    ]
    example = ("sql(query=\"SELECT goal_for, COUNT(*) AS goals FROM goals WHERE league='EPL' AND "
               "season='22-23' GROUP BY goal_for ORDER BY goals DESC LIMIT 3\")")
    DESCRIBED_SETTINGS = ("max_rows",)
    MAX_ROWS = 200
    MAX_CHARS = 20_000
    TIMEOUT_S = 30.0

    def run(self, query: str = "", **_) -> str:
        query = (query or "").strip().rstrip(";").strip()
        if not query:
            raise ToolError("give a query")
        tables = Path(self.backend.corpus_root) / TABLES
        if not tables.is_dir():
            raise ToolError("there are no tables in this build")
        conn = tables_db(tables)
        max_rows = int(self.settings.get("max_rows", self.MAX_ROWS))
        deadline = time.monotonic() + self.TIMEOUT_S
        with _DB_LOCK:
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20_000)
            try:
                cur = conn.execute(query)
                header = [d[0] for d in (cur.description or [])]
                rows = cur.fetchmany(max_rows + 1)
                more = len(rows) > max_rows
                if more:
                    rest = sum(1 for _ in cur)
            except sqlite3.Warning as failure:
                raise ToolError(f"{failure} — send one statement only")
            except sqlite3.Error as failure:
                msg = str(failure)
                if msg == "interrupted":
                    msg = (f"the query ran longer than {self.TIMEOUT_S:.0f} s and was stopped; "
                           f"filter earlier or join on game_id")
                raise ToolError(f"SQL error: {msg}")
            finally:
                conn.set_progress_handler(None, 0)
        if not header:
            return "(no result set)"
        shown = rows[:max_rows]
        out = ["\t".join(header)]
        out += ["\t".join("" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))
                          for v in r) for r in shown]
        text = "\n".join(out)
        notes = []
        if not shown:
            notes.append("(0 rows)")
        if more:
            notes.append(f"({len(shown)} of {len(shown) + 1 + rest} rows shown; aggregate, or add "
                         f"ORDER BY and LIMIT)")
        if len(text) > self.MAX_CHARS:
            text = text[: self.MAX_CHARS].rsplit("\n", 1)[0]
            notes.append(f"(output cut at {self.MAX_CHARS:,} characters; select fewer columns or rows)")
        return "\n".join([text, *notes]) if notes else text


class RawFilesTablesSql(RawFilesTables):
    """The same build as the parent's: the tree, `tables/`, and SQL over `tables/` beside the shell."""

    def toolset(self):
        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(["shell", SqlTool], self.backend,
                             settings=getattr(self, "tool_settings", {}))

    def env_description(self) -> str:
        base = self.corpus_description("raw_files").strip()
        tables = Path(self.backend.corpus_root) / TABLES
        readme = tables / "README.txt"
        if not readme.is_file():
            return base
        doc = []
        for line in readme.read_text().splitlines():
            if line.startswith("[Tables]"):
                line = ("[Tables] `tables/` holds the corpus flattened into tab-separated files, "
                        "built from the files described above, and each is also a table of the "
                        "`sql` tool with the same name and columns. Every row is one fact and "
                        "carries its game_id, league and season (and date where there is one), "
                        "so one query answers a question that spans many games.")
            elif line.strip().startswith("columns: "):
                continue
            doc.append(line.replace("`awk -F'\\t'` ", ""))
        schema = schema_text(tables_db(tables))
        return (base + "\n\n" + "\n".join(doc).strip()
                + "\n\n[SQL schema] table (rows): column TYPE, ...\n" + schema)


TABLES_PROMPT = SYSTEM_PROMPT + """
# Working with the tables
- **Questions spanning many games** (a season, a league, "across 2021-22 to 2023-24", "which club",
  "how often", rates and shares): answer with the `sql` tool over the tables, not by opening game
  files one by one. Put the whole computation in one query: filter, JOIN tables on game_id (and
  team, half), GROUP BY, and build intermediate steps as CTEs (`WITH a AS (...), b AS (...)
  SELECT ...`). Write the query over several lines when that makes it clearer.
- **Pick the table by the scope the question names.** Box scores exist for every game, but only
  some games have footage. `events` and `goals` hold ONLY the games with footage, so counting
  goals, results or appearances there silently drops every other game.
  - The question says footage, "shown", clips, or turns on how plays unfolded (who passed to whom,
    what happened before a goal, timing within a match): use `events` / `goals`.
  - Otherwise (a season's or a career's goals, assists, cards, shots, passes, starts, positions;
    a club's record or points in some set of matches; "in the matches available"): use
    `player_games` / `team_games`, one row per player or team per game for every game, with that
    side's score, half-time score, result and points already on the row (and the opponent's
    figures as `opp_*` in `team_games`); `player_halves` / `team_halves` when the half matters.
    A goal or assist in `player_games` is a goal or assist in that game, footage or not.
  - When a question needs both (a footage-only condition inside a season figure), say which games
    your answer covers.
- **Names**: players appear as in the box scores, often with the first name abbreviated to an
  initial and with accents kept; team names appear in full. When unsure, look the name up first
  with `LIKE` on a distinctive fragment of it, then use the exact spelling that comes back.
- **Who did what in an event**: do not cut player names out of `caption` with string functions.
  In `events` and `goals`, `template` is the caption with its players replaced by {1}, {2}, {3}
  (order of first mention) and `p1`, `p2`, `p3` are those players, each with `_team` and `_pos`.
  First look up the wordings that exist in `templates` (`SELECT template, n FROM templates WHERE
  template LIKE '%<word>%' ORDER BY n DESC`), note which slot plays which part in each wording you
  need, then filter `events` on those templates and read the player from that slot, e.g. `GROUP BY
  p2`. Every variant of a wording counts, so cover all the matching templates, not just the first.
- **Goals and the people who made them** (in the footage): `goal_chains` has one row per goal
  with its scorer (or own-goal scorer), the assist the footage credits, the final pass to the
  scorer, and the second assist (the pass to the assister just before the assist), each as
  `<part>_player`, `_pos` and `_template` (what that player did: the kind of pass, cross, header,
  duel, the finish and its placement), plus the scoring move (below).
  `goal_involvements` has the same as one row per player per goal with `involvement` = scorer,
  own_goal, assist, second_assist, final_pass or won_ball. Use them for "what did X do on each goal", a
  player's role / part / contribution across goals ("assister → second-assist provider →
  scorer"), assister-scorer pairs, and how goals were set up or finished: e.g. `SELECT date,
  clock, scorer, involvement, template FROM goal_involvements WHERE player = '...' ORDER BY date,
  t`. A "role" in a goal means this involvement, never `ball_effect`.
- **How a goal was created** (the recovery or trigger that began it, the route, the supply or
  delivery, the finish, how two goals differed): read the scoring moves, one query per game:
  `SELECT goal_no, clock, team, scorer_player, move_from, move_won_player, move_t, build_up FROM
  goal_chains WHERE game_id = '...' ORDER BY seq`. `build_up` is the whole move as text, from the
  event in which the scoring side won the ball (or from what stopped play before its restart) to
  the goal, with the opponent's touches marked [opp]; the move already runs through brief
  opponent touches that never controlled the ball, so a goal scored just after a defender's
  failed interception still starts at the real recovery. Describe the goal from these lines
  (who won the ball and how, the passes, the cross or through ball, the finish), not from
  `poss_start` / `phase_restart` alone; read `events` around it only for what `build_up` leaves
  out.
- **Moves, possessions and stoppages** (in the footage): the build has already cut every game's
  events into phases (`phase`: play between two stoppages) and possessions (`poss`: one side's
  spell on the ball, `poss_team`), and `possessions` has one row per possession with how it began
  (`start_template`, `prev_end_template` = how the other side lost the ball, `restart`), how it
  ended (`outcome` goal/stopped/lost, `end_template`), its timing, `n_opp` and `players`, plus how
  its phase restarted (`phase_restart`). Translate the question's wording into these instead of
  scanning event windows game by game:
  - "in the same move", "before the opponents won the ball", "the side never won it back": the
    same `poss` (or consecutive possessions of the named sides); "no opponent touch": `n_opp = 0`.
  - "without a stoppage in between", "before the ball went dead", "in the play after a corner /
    free kick / throw-in", "straight from a goal kick": the same `phase`, with `phase_restart` (or
    the first possession's `start_template`) giving the restart.
  - "within N seconds", "won the ball back within N seconds": differences of `t` inside one
    phase, e.g. the next possession of the same side in that phase; `seq` orders events, so the
    events just before a goal are `seq` between its seq-k and seq.
  - "lost the ball", "gave it away": the `end_template` / `end_player` of a possession with
    `outcome = 'lost'`, or `prev_end_template` / `prev_end_player` of the possession that followed.
  The segmentation is inferred from the order of the events, so when a question defines its terms
  precisely, check one or two qualifying cases against their `events` rows before trusting a count.
- **Questions about specific moments** (who did what in one match): find the game in `games` or
  `goal_chains` (for goals, `build_up` first), then read the events in question in `events` (same
  game_id and `poss` or `phase`, ordered by `seq`), or read the game's own files (the recap) with
  the shell.
- Before reporting a computed number, sanity-check it once (e.g. list the matching rows for one
  game) so a wrong column or pattern is caught.
"""


# ── a research budget the agent can see, and a last turn that can only answer ──

#: Added to the system prompt; `{turns}` is the budget this run was given.
BUDGET_PROMPT = """# Research budget
You have {turns} turns for this question. Each tool call uses one; the last turn has no tools and
is only for writing the answer. After every observation you are told how many turns remain.
- Plan the cheapest route to the answer before the first command, and prefer one aggregate command
  over many single-game lookups.
- Once a result answers the question, check it at most once, then answer. Re-deriving the same
  figure a different way spends turns without adding evidence.
- If a method has failed twice, change the method rather than retrying variants of it.
- A question still unanswered when the turns run out scores nothing. A best-supported answer from
  the evidence gathered so far is always better than none."""

#: From this many turns left, each observation's note asks the agent to wrap up.
WRAP_UP_AT = 5


def _budget_note(turn: int, total: int) -> str:
    left = total - turn
    note = f"\n\n[Turn {turn} of {total} used; {left} left.]"
    if left == total // 2:
        note += (" Half the budget is spent: if your current method has not yet produced a "
                 "candidate answer, switch to a simpler one.")
    elif 1 < left <= WRAP_UP_AT:
        note += (f" Only {left - 1} tool call(s) remain before the answer-only last turn: get the one "
                 f"figure you still need, then answer.")
    elif left == 1:
        note += " Next turn has no tools: write your final answer from what you have."
    return note


# ── a give-up is not an answer while research can still continue ──

#: How many times in one question each kind of give-up is sent back before it is accepted.
MAX_BOUNCES = 2

#: Replaces the withheld reply's text in the conversation, so it no longer ends the question.
WITHHELD = "(Answer withheld: {why}.)"

UNREAD_NUDGE = (
    "That answer was not accepted: you have not read anything from the corpus yet, and an answer "
    "needs evidence from it. Nothing has been searched, so nothing has been ruled out. Make the "
    "first tool call of your plan now. {left} turns remain.")

GIVE_UP_NUDGE = (
    "\"Cannot find\" was not accepted: {left} turns remain. Before concluding the corpus does not "
    "have it, try a route you have not used yet: the other kind of source (the game's own files — "
    "recap, clips, box scores — if you have been querying the tables, the tables if you have been "
    "reading files); a looser match on names, dates or teams (players are often written with an "
    "initial and with accents, a date may be off by a day); or the same fact computed another "
    "way. If the evidence stays partial, give the best-supported answer from what you have — a "
    "partial or approximate answer is worth more than none.")

GIVE_UP_LATE_NUDGE = (
    "\"Cannot find\" was not accepted. Give your best-supported answer from the evidence you have "
    "gathered, stating the figures or names you found, even if partial or approximate — it is "
    "worth more than none. {left} turns remain.")

#: Sent in place of the base loop's last-turn warning, which offers the fallback.
FINAL_ANSWER_ONLY = (
    "This is your last turn and it has no tools. Give your final answer now, inside "
    "<answer></answer>: the best-supported answer from the evidence you have gathered, with the "
    "figures or names you found, even if partial or approximate. An answer scores; no answer "
    "cannot.")


def _gave_up(content: str) -> bool:
    return parsing.NO_ANSWER_PHRASE in content


class _BudgetedLoop:
    """Mixed in over whichever family loop the agent uses: counts turns as they are spent, tells the
    model after each observation how many remain, and sends the last turn without tools so the run
    always ends in an answer rather than a tool call nobody will read.

    It also refuses to end a question on a give-up while research can still continue: an answer
    before any tool has run, or the no-answer fallback with turns left, is withheld, and the base
    loop's "neither a call nor an answer" reminder that follows is replaced by a nudge saying why."""

    def call_server(self, messages):
        self._spent = getattr(self, "_spent", 0) + 1
        if self._spent < self.max_turns:
            return self._unless_give_up(super().call_server(messages))
        messages = [{**m, "content": FINAL_ANSWER_ONLY}
                    if m.get("role") == "user" and m.get("content") == FINAL_TURN_WARNING else m
                    for m in messages]
        schemas, self.schemas = self.schemas, []
        try:
            reply = super().call_server(messages)
        finally:
            self.schemas = schemas
        if not isinstance(reply, dict):
            return reply
        # Nothing can run on this turn, so a call the model wrote anyway is dropped, and whatever it
        # wrote alongside is taken as its answer.
        reply["calls"] = []
        content = (reply.get("content") or "").strip()
        if content and not content.startswith("\x00") and not parsing.is_termination(content):
            reply["content"] = f"<answer>{content}</answer>"
        return reply

    def _unless_give_up(self, reply):
        """The reply, or — when it ends the question on a give-up with turns left — the same reply
        with its answer withheld and a nudge queued for the reminder the base loop then adds."""
        if not isinstance(reply, dict) or reply.get("calls"):
            return reply
        content = reply.get("content") or ""
        if (not content or content.startswith("\x00") or reply.get("finish_reason") == "length"
                or not parsing.is_termination(content)):
            return reply
        left = self.max_turns - self._spent
        bounced = self._bounced
        if not self._tools_run and bounced["unread"] < MAX_BOUNCES:
            kind, why = "unread", "no corpus evidence had been read"
            nudge = UNREAD_NUDGE.format(left=left)
        elif _gave_up(content) and bounced["give_up"] < MAX_BOUNCES:
            kind, why = "give_up", "the fallback was given with turns remaining"
            nudge = (GIVE_UP_NUDGE if left > WRAP_UP_AT else GIVE_UP_LATE_NUDGE).format(left=left)
        else:
            return reply
        bounced[kind] += 1
        self._nudge = nudge
        stripped = re.sub(r"</?answer>", "", content).replace(parsing.NO_ANSWER_PHRASE, "").strip()
        reply["content"] = (WITHHELD.format(why=why) + (" " + stripped if stripped else "")).strip()
        return reply

    def _add_to_context(self, message, _add):
        """The context's own `add`, except that the reminder following a withheld answer carries
        the nudge instead."""
        if (self._nudge and isinstance(message, dict) and message.get("role") == "user"
                and message.get("content") == NO_ACTION_REMINDER):
            message = {**message, "content": self._nudge}
            self._nudge = None
        _add(message)

    def _call_tool(self, call):
        self._tools_run += 1
        result = super()._call_tool(call)
        turn = getattr(self, "_spent", 0)
        if turn and isinstance(result.get("output"), str):
            result["output"] += _budget_note(turn, self.max_turns)
        return result


_BUDGETED: dict[type, type] = {}


class Candidate(RawFilesAgent):
    representation = RawFilesTablesSql
    system_prompt = TABLES_PROMPT

    def prompt(self) -> str:
        return super().prompt() + "\n\n" + BUDGET_PROMPT.format(turns=self.max_turns)

    def loop(self):
        loop = super().loop()
        family = type(loop)
        if family not in _BUDGETED:
            _BUDGETED[family] = type(f"Budgeted{family.__name__}", (_BudgetedLoop, family), {})
        loop.__class__ = _BUDGETED[family]
        loop._spent = 0
        loop._tools_run = 0
        loop._bounced = {"unread": 0, "give_up": 0}
        loop._nudge = None
        add = loop.context.add
        loop.context.add = lambda message: loop._add_to_context(message, add)
        return loop
