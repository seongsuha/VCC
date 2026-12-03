"""raw_files + flat tables + SQL, for the NBA corpus: the corpus tree as it was, plus analysis-ready
tables beside it, queried with SQL.

Most hard questions span many games ("across 2018-19 to 2022-23...", "which team...", "how often
in clutch time..."). Answering them from the tree means walking thousands of nested JSON files and
per-period text box scores with a shell that has no loops. This build keeps the original tree
unchanged (so single-game reading works as before) and writes `tables/`: one tab-separated file per
kind of fact, one row per fact, every row carrying its game, season, date and teams. Each file is
also a table of a read-only SQLite database built at the same time, so an analysis is one query
with named columns, joins and CTEs.

Everything in the tables is parsed from the corpus at build time. Stat column names are whatever
labels the box scores use; baskets are marked where the recorded score changes.

Every play-by-play caption is split into who did what. The captions follow one grammar (`<player>
(#n) performed <action> from <zone> with a <shot type> using a <move> during a <play type>
involving a <drive> with the <hand> hand while <contested> guarded by <defender>`, or `<scorer>
assisted by <passer>`), so each event row carries those parts as columns, the players as slots
`p1` (the actor) and `p2` (the passer or the defender, `p2_role`), and a name-free `template`.

The game is cut into possessions at build time: which side has the ball follows from what each
action means (a shot, free throw, turnover or drawn foul is made by the side on the ball; a
rebound or steal wins it; a made basket or a turnover ends the possession, and the free throws and
assist notes on the same clock belong to it). `possessions` has one row per possession: how it
began (after the opponent scored, a defensive rebound, a steal, a dead-ball turnover...), who won
the ball, how it ended and its points. Every basket is traced back to the people who made it:
`scoring_plays` has one row per score with its scorer, the credited assist, the defender on the
shot, the shot's description, the score and lead before and after (lead change, tie, scoring run)
and how its possession began (second-chance, off a turnover, the rebound or steal that won the
ball) with the possession as readable text; `score_involvements` lists the same one player per row.

Season and record questions are answered from the box scores: `team_games` and `player_games` add
the per-period box scores up per game, with each side's result, margin, quarter scores and the
game's flow (largest lead, largest deficit, longest run, lead changes).

A give-up is not accepted while research can still continue, the research budget is visible to the
agent on every turn, and the last turn can only answer.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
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
#: The tables as one SQLite file, written once at build time beside `tables/` (a hidden directory
#: of the tree, so the shell's listings stay as they were).
SQL_DIR, SQL_FILE = ".sql", "tables.sqlite"

# ── parsing the box-score text ────────────────────────────────────────────────

_NUM = r"\d+(?:\.\d+)?"
_PIECE = re.compile(rf"^(?P<a>{_NUM})(?:/(?P<b>{_NUM}))? (?P<label>[^()]+?)(?: \((?P<inner>[^)]*)\))?$")
_INNER = re.compile(rf"^(?P<n>{_NUM})(?P<pct>%)?(?: (?P<label>.+))?$")
_PERIOD = re.compile(r"(\d+)")

#: The box scores' own labels, in the order a reader expects them; any other label follows.
STAT_ORDER = ["points", "rebounds", "assists", "steals", "blocks", "turnovers", "fouls",
              "field_goals_made", "field_goals_attempted", "two_pointers_made",
              "two_pointers_attempted", "three_pointers_made", "three_pointers_attempted",
              "free_throws_made", "free_throws_attempted"]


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


def parse_stat_line(rest: str) -> dict[str, str]:
    """`8 points, 2 rebounds, 3 field goals made` → {label: count}.

    `a/b label` gives `label` = b and `label_succ` = a; each part in parentheses gives
    `label_<part>` (a percentage gives `label_pct`)."""
    stats: dict[str, str] = {}
    for piece in _split_top(rest):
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
    return stats


def _period_of(header: str) -> int:
    m = _PERIOD.search(header)
    return int(m[1]) if m else 0


def parse_game_stats(text: str, team_level: bool) -> list[dict]:
    """A game box score → rows of {period, team, name, stats}."""
    rows, period, team = [], 0, ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("# "):
            continue
        if line.startswith("## "):
            period = _period_of(line[3:])
            continue
        if line.startswith("### "):
            team = line[4:].strip()
            continue
        if ": " not in line or not period:
            continue
        name, rest = line.split(": ", 1)
        rows.append({"period": period, "team": name if team_level else team, "name": name.strip(),
                     "stats": parse_stat_line(rest)})
    return rows


def parse_season_stats(text: str) -> tuple[str, str, str, list[dict]]:
    """A season record → (name, team, games_played, rows of {period, stats})."""
    name = team = games = ""
    rows, period = [], 0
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
            period = _period_of(h)
            continue
        if not period:
            continue
        rows.append({"period": period, "stats": parse_stat_line(line)})
    return name, team, games, rows


# ── writing ────────────────────────────────────────────────────────────────────


def _clean(value) -> str:
    return str("" if value is None else value).replace("\t", " ").replace("\n", " ").strip()


def _stat_columns(counter: Counter) -> list[str]:
    known = [c for c in STAT_ORDER if c in counter]
    rest = [c for c, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])) if c not in known]
    return known + rest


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


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _fmt(value: float):
    return int(value) if float(value).is_integer() else round(value, 2)


# ── where a game was played: the recap's dateline ──────────────────────────────

#: Dateline city → the nicknames of the teams whose home it is. A dateline naming no team's city
#: (the 2020 bubble at Lake Buena Vista, games abroad) is a neutral site.
CITY_TEAMS = {
    "LOS ANGELES": ("Lakers", "Clippers"), "NEW YORK": ("Knicks", "Nets"), "BROOKLYN": ("Nets",),
    "BOSTON": ("Celtics",), "PHOENIX": ("Suns",), "PHILADELPHIA": ("76ers",), "CHICAGO": ("Bulls",),
    "MILWAUKEE": ("Bucks",), "WASHINGTON": ("Wizards",), "MIAMI": ("Heat",),
    "PORTLAND": ("Trail Blazers",), "MINNEAPOLIS": ("Timberwolves",), "DENVER": ("Nuggets",),
    "HOUSTON": ("Rockets",), "CLEVELAND": ("Cavaliers",), "DETROIT": ("Pistons",),
    "INDIANAPOLIS": ("Pacers",), "ATLANTA": ("Hawks",), "NEW ORLEANS": ("Pelicans",),
    "MEMPHIS": ("Grizzlies",), "DALLAS": ("Mavericks",), "OKLAHOMA CITY": ("Thunder",),
    "OKAHOMA CITY": ("Thunder",), "ORLANDO": ("Magic",), "SALT LAKE CITY": ("Jazz",),
    "CHARLOTTE": ("Hornets",), "SAN FRANCISCO": ("Warriors",), "SAN FRANCSICO": ("Warriors",),
    "OAKLAND": ("Warriors",), "SAN ANTONIO": ("Spurs",), "TORONTO": ("Raptors",),
    "TAMPA": ("Raptors",), "SACRAMENTO": ("Kings",),
}
_DATELINE = re.compile(r"^\s*([A-Za-z][A-Za-z .,'\-]{1,40}?)\s+--")


def site_and_home(report: str, team1: str, team2: str) -> tuple[str, str, bool]:
    """(dateline city, home team or '', neutral site)."""
    m = _DATELINE.match(report or "")
    if not m:
        return "", "", False
    site = re.split(r"[,.]", m[1].strip())[0].strip().upper()
    site = re.sub(r"\s+", " ", site)
    nicks = CITY_TEAMS.get(site, ())
    hits = [t for t in (team1, team2) if t and any(t.endswith(n) for n in nicks)]
    if len(hits) == 1:
        return site, hits[0], False
    return site, "", not hits


# ── the play-by-play: one game's events, ordered, with who did what ────────────

_LOG = re.compile(r"^\[(?P<q>\w+) (?P<clock>\d+:\d+(?:\.\d+)?)\] \[(?P<team>[^\]]*)\] ?"
                  r"(?P<name>.+?) \(#\w+\) (?P<rest>.*)$")
_SCORE_SUFFIX = re.compile(r"\s*\(Score: [^()]*\)\.?\s*$")
_CAPTION = re.compile(
    r"^(?P<actor>.+?) \(#(?P<num>\w+)\) (?:performed (?P<action>.+?)|assisted by (?P<assister>.+?))"
    r"(?: from (?P<zone>.+?))?(?: with an? (?P<shot_type>.+?))?(?: using an? (?P<move>.+?))?"
    r"(?: during an? (?P<play_type>.+?))?(?: involving an? (?P<drive>.+?))?"
    r"(?: with the (?P<hand>\w+) hand)?(?: while (?P<contest>contested|uncontested))?"
    r"(?: guarded by (?P<defender>.+?))?$")
DESCRIPTORS = ["zone", "shot_type", "move", "play_type", "drive", "hand", "contest"]

#: Seconds in a period: four 12-minute quarters, then 5-minute overtimes.
QUARTER_S, OT_S = 720, 300


def period_len(p: int) -> int:
    return QUARTER_S if p <= 4 else OT_S


def elapsed(p: int, remaining: int) -> int:
    start = (p - 1) * QUARTER_S if p <= 5 else 4 * QUARTER_S + (p - 5) * OT_S
    return start + period_len(p) - remaining


def _clock_s(clock: str) -> int | None:
    m = re.match(r"^(\d+):(\d+)", clock or "")
    return int(m[1]) * 60 + int(m[2]) if m else None


def ball_role(action: str | None) -> str:
    """What an action says about the ball. `shot`, `ft`, `drawn` (a shooting foul drawn by the
    actor), `turnover` and `assist` are made by the side on the ball; `rebound` and `steal` win it;
    `error` is the footage's tag on a defender of the side that conceded a basket; `other` (fouls
    committed, technicals) says nothing about who has it."""
    if action is None:
        return "assist"
    a = action.lower()
    if re.match(r"^[23] pt (made|missed)\b", a) or a.startswith("and one"):
        return "shot"
    if a.startswith("free throw"):
        return "ft"
    if re.match(r"^\d point foul$", a):
        return "drawn"
    if "turnover" in a:
        return "turnover"
    if "rebound" in a:
        return "rebound"
    if "steal" in a:
        return "steal"
    if a.startswith("error"):
        return "error"
    return "other"


#: Within one instant of video, the play itself comes before its notes (the assist, the defender's
#: error tag) and those before everything else; otherwise the footage's own order is kept.
_ORDER = {"shot": 0, "drawn": 0, "turnover": 0, "assist": 1, "error": 1}


def read_game_events(path: Path, roster: dict[str, str]) -> list[dict]:
    """One game's events, each once, in order, with its period, clock, team and parsed caption."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    seen: dict[str, dict] = {}
    for w in (data.get("windows") or {}).values():
        m = w.get("metadata") or {}
        logs = []
        for line in (m.get("game_logs") or "").split("\n"):
            lm = _LOG.match(line.strip())
            if lm:
                logs.append([lm, False])
        period = int(w.get("period") or (w.get("video_window") or {}).get("period") or 0)
        wclock = (m.get("game_clock_window") or {}).get("end_remaining", "")
        for eid, e in (m.get("events") or {}).items():
            if eid in seen:
                continue
            caption = _SCORE_SUFFIX.sub("", e.get("caption") or "").strip().rstrip(".")
            cm = _CAPTION.match(caption)
            if cm:
                parts = cm.groupdict()
            else:
                actor = caption.split(" (#", 1)[0] if " (#" in caption else ""
                rest = caption.split(") ", 1)[1] if ") " in caption else caption
                parts = {k: None for k in ("num", "assister", "defender", *DESCRIPTORS)}
                parts.update(actor=actor, action=rest.removeprefix("performed "))
            action = parts["action"]
            head = action if action is not None else "assisted by " + (parts["assister"] or "")
            hit = None
            for entry in logs:
                lm = entry[0]
                if not entry[1] and lm["name"] == parts["actor"] and lm["rest"].startswith(head):
                    hit, entry[1] = lm, True
                    break
            seen[eid] = {
                "event_id": eid, "period": period, "second": float(e.get("second") or 0.0),
                "order": len(seen), "clock": hit["clock"] if hit else "", "wclock": wclock,
                "team": (hit["team"] if hit else "") or roster.get(parts["actor"] or "", ""),
                "score": e.get("score") or {}, "caption": caption, "parts": parts,
                "action": action if action is not None else "assisted by",
                "role": ball_role(action),
            }
    ev = sorted(seen.values(), key=lambda r: (r["period"], r["second"], _ORDER.get(r["role"], 2),
                                              r["order"]))
    last_clock, last_p = "", None
    for r in ev:
        if r["period"] != last_p:
            last_clock, last_p = "", r["period"]
        if not r["clock"]:
            r["clock"] = last_clock or r["wclock"] or "0:00"
        last_clock = r["clock"]
    return ev


# ── one game: events, possessions, scoring plays, and the flow of the score ────

#: `build_up` shows at most this many events: the first BUILD_HEAD and the last BUILD_TAIL.
BUILD_MAX, BUILD_HEAD, BUILD_TAIL = 10, 3, 6
#: Winning the ball is a part in the basket (`won_ball`) when the score came at most this many
#: game seconds after (one shot clock).
WON_BALL_S = 24
#: Clutch time, as the league defines it: the last five minutes of the 4th quarter or of an
#: overtime with the score within five points.
CLUTCH_S, CLUTCH_MARGIN = 300, 5

EV_COLUMNS = [
    "game_id", "season", "date", "season_type", "team1", "team2", "period", "clock", "clock_s", "t",
    "team", "opponent", "venue", "team1_score", "team2_score", "state", "margin", "clutch",
    "score_for", "points", "event_id", "caption", "template", "action", "role", "made", "three",
    *DESCRIPTORS, "p1", "p1_team", "p2", "p2_team", "p2_role", "rebound", "seq", "poss",
    "poss_team", "poss_t"]
EV_DOC = {
    "(all)": "one row per play-by-play event, for EVERY game (the footage covers every game and "
             "is close to the complete play-by-play; box-score totals are the official counts)",
    "team1": "team1 of game_info (NOT the home side: see venue / games.home_team)",
    "team2": "team2 of game_info",
    "period": "1-4 = quarters, 5 = first overtime, 6 = second, ...",
    "clock": "game clock as shown, M:SS REMAINING in the period",
    "clock_s": "the same, in seconds remaining (e.g. clock_s <= 120 = the last two minutes)",
    "t": "seconds elapsed since tip-off (quarters 720 s, overtimes 300 s): orders events across "
         "periods",
    "team": "the actor's team", "opponent": "the other team",
    "venue": "home / away / neutral of `team` ('' when the site is unknown)",
    "team1_score": "team1's points BEFORE this event", "team2_score": "team2's points BEFORE",
    "state": "`team` leading, level or trailing before the event",
    "margin": "`team`'s points minus the opponent's, before the event",
    "clutch": "1 in clutch time: period >= 4, clock_s <= 300 and |margin| <= 5 before the event",
    "score_for": "the team whose score went up at this event (a basket or free throw), else ''",
    "points": "by how much it went up (1, 2 or 3; 0 when no score)",
    "event_id": "event id in clips_metadata.json",
    "caption": "what happened, without the score suffix",
    "template": "the caption with the actor replaced by {1}, the other named player by {2} and "
                "the jersey number dropped; the distinct ones are in templates",
    "action": "what the actor did: '2 PT Made', '3 PT Missed', 'And One' (a made 2 with a foul), "
              "'And One (3 PT)', 'Free Throw Made', 'Rebound', 'Steal', 'Turnover', 'Foul' "
              "(committed by the actor), '2 Point Foul' (a shooting foul DRAWN by the actor), "
              "'Technical Foul', 'Error leading to goal' (tag on a defender of the side that "
              "conceded a basket), 'assisted by' (the assist note: p1 scored, p2 passed)... "
              "every value is in vocab",
    "role": "what the action means for the ball: shot (a field-goal attempt), ft, drawn, "
            "turnover, assist, rebound, steal, error, other",
    "made": "1 for a made shot or free throw, 0 for a missed one, '' otherwise",
    "three": "1 for a 3-point attempt",
    "zone": "shot zone (Restricted Area, Wing, Corner, Point, Low Post, High Post, ...)",
    "shot_type": "Jumper, Lay up, Dunk, Floater, Hook, Tip in, Reverse, Alley oop, ...",
    "move": "the move before the shot (Step back, Fadeaway, Fake shot, Spin move, ...)",
    "play_type": "the play the shot came from (Catch and shoot, Pick'n'Roll, Transition, "
                 "Isolation, Cut, Post, Putbacks, Hand offs, ...)",
    "drive": "Drives Left / Drives Right", "hand": "Right, Left or Both",
    "contest": "contested or uncontested",
    "p1": "the actor, as named in the box scores", "p1_team": "p1's team",
    "p2": "the other player named: the passer of an assist note, or the defender guarding the "
          "shot", "p2_team": "p2's team", "p2_role": "assisted_by or guarded_by",
    "rebound": "for a rebound: offensive (same side as the last missed attempt) or defensive",
    "seq": "order of the event within its game (1, 2, ...): the events just before/after one are "
           "seq - k / seq + k",
    "poss": "possession within the game (1, 2, ...): one side's spell with the ball; see "
            "possessions",
    "poss_team": "the side with the ball in that possession; a row whose `team` differs is the "
                 "defense's (a foul, a block's rebound, an error tag)",
    "poss_t": "game seconds since this possession's first event"}


def _state(mine: int, theirs: int) -> str:
    return "leading" if mine > theirs else "trailing" if mine < theirs else "level"


def process_game(gid: str, g: dict, ev: list[dict], w: dict, acc: dict) -> dict:
    """Write one game's rows of events, possessions, scoring_plays and score_involvements, and
    return the flow of its score per team."""
    i_ = g["info"]
    t1, t2 = i_.get("team1", ""), i_.get("team2", "")
    ctx = [gid, i_.get("season", ""), i_.get("date", ""), i_.get("season_type", "")]
    home, neutral = g["home"], g["neutral"]

    def venue(team: str) -> str:
        if not team:
            return ""
        if home:
            return "home" if team == home else "away"
        return "neutral" if neutral else ""

    def other(team: str) -> str:
        return t2 if team == t1 else t1 if team == t2 else ""

    n = len(ev)
    # ── score, state and who did what ──
    s1 = s2 = 0
    last_try: dict[int, tuple[str, bool]] = {}
    for k, e in enumerate(ev):
        p = e["parts"]
        e["seq"] = k + 1
        e["opponent"] = other(e["team"])
        e["s1"], e["s2"] = s1, s2
        sc = e["score"]
        a, b = sc.get(t1), sc.get(t2)
        e["score_for"], e["points"] = "", 0
        if isinstance(a, int) and isinstance(b, int) and a >= s1 and b >= s2 and (a, b) != (s1, s2):
            if a > s1 and b == s2:
                e["score_for"], e["points"] = t1, a - s1
            elif b > s2 and a == s1:
                e["score_for"], e["points"] = t2, b - s2
            s1, s2 = a, b
        cs = _clock_s(e["clock"])
        e["clock_s"] = cs if cs is not None else ""
        e["t"] = elapsed(e["period"], cs) if cs is not None else ""
        mine, theirs = (e["s1"], e["s2"]) if e["team"] == t1 else (e["s2"], e["s1"])
        known = e["team"] in (t1, t2) and e["team"] != ""
        e["state"] = _state(mine, theirs) if known else ""
        e["margin"] = mine - theirs if known else ""
        e["clutch"] = int(known and e["period"] >= 4 and cs is not None and cs <= CLUTCH_S
                          and abs(mine - theirs) <= CLUTCH_MARGIN)
        role, action = e["role"], e["action"]
        e["made"] = (1 if ("Made" in action or action.startswith("And One")) else 0) \
            if role in ("shot", "ft") else ""
        e["three"] = int(role == "shot" and "3 PT" in action)
        actor = p["actor"] or ""
        p2, p2_role = (p["assister"], "assisted_by") if p.get("assister") else \
            (p["defender"], "guarded_by") if p.get("defender") else ("", "")
        e["p1"], e["p1_team"] = actor, e["team"]
        e["p2"], e["p2_role"] = p2 or "", p2_role
        e["p2_team"] = (e["team"] if p2_role == "assisted_by" else e["opponent"]) if p2 else ""
        tpl = e["caption"]
        if actor and tpl.startswith(actor):
            tpl = "{1}" + re.sub(r"^ \(#\w+\)", "", tpl[len(actor):])
        if p2 and tpl.endswith(p2):
            tpl = tpl[: -len(p2)] + "{2}"
        e["template"] = tpl
        e["rebound"] = ""
        if role == "rebound" and e["team"]:
            lt = last_try.get(e["period"])
            if lt is not None:
                e["rebound"] = "offensive" if lt[0] == e["team"] else "defensive"
        if role in ("shot", "ft") and e["team"]:
            last_try[e["period"]] = (e["team"], e["made"] == 1)
        # vocabulary and wordings
        tp = acc["templates"].setdefault(tpl, [0, 0, "", action, role, e["caption"]])
        tp[0] += 1
        if tp[2] != gid:
            tp[1] += 1
            tp[2] = gid
        acc["vocab"][("action", action)] += 1
        for d in DESCRIPTORS:
            if p.get(d):
                acc["vocab"][(d, p[d])] += 1

    # ── possessions ──
    informative = ("shot", "ft", "drawn", "turnover", "assist", "rebound", "steal")
    next_owner = [""] * n
    nxt, nxt_p = "", None
    for k in range(n - 1, -1, -1):
        if ev[k]["period"] != nxt_p:
            nxt, nxt_p = "", ev[k]["period"]
        next_owner[k] = nxt
        if ev[k]["role"] in informative and ev[k]["team"]:
            nxt = ev[k]["team"]
    cur, closed, close_key, poss, t0, prev_p = "", False, None, 0, 0, None
    for k, e in enumerate(ev):
        if e["period"] != prev_p:
            cur, closed, prev_p = "", False, e["period"]
        same_instant = closed and close_key == (e["period"], e["clock"])
        if e["role"] in informative and e["team"]:
            owner = e["team"]
        elif cur and (not closed or same_instant):
            owner = cur
        else:
            owner = next_owner[k] or other(cur) or e["opponent"] or e["team"]
        if owner != cur or (closed and not same_instant) or k == 0 or ev[k - 1]["period"] != e["period"]:
            poss += 1
            cur, closed = owner, False
            t0 = e["t"] if e["t"] != "" else 0
        e["poss"], e["poss_team"] = poss, cur
        e["poss_t"] = (e["t"] - t0) if e["t"] != "" else ""
        if (e["points"] and e["score_for"] == cur) or (e["role"] == "turnover" and e["team"] == cur):
            closed, close_key = True, (e["period"], e["clock"])

    # ── events.tsv ──
    for e in ev:
        p = e["parts"]
        _row(w["events"], [*ctx, t1, t2, e["period"], e["clock"], e["clock_s"], e["t"], e["team"],
                           e["opponent"], venue(e["team"]), e["s1"], e["s2"], e["state"],
                           e["margin"], e["clutch"], e["score_for"], e["points"], e["event_id"],
                           e["caption"], e["template"], e["action"], e["role"], e["made"],
                           e["three"], *[p.get(d) or "" for d in DESCRIPTORS], e["p1"],
                           e["p1_team"], e["p2"], e["p2_team"], e["p2_role"], e["rebound"],
                           e["seq"], e["poss"], e["poss_team"], e["poss_t"]])

    # ── possessions.tsv ──
    spans: list[tuple[int, int]] = []
    k = 0
    while k < n:
        j = k
        while j + 1 < n and ev[j + 1]["poss"] == ev[k]["poss"]:
            j += 1
        spans.append((k, j))
        k = j + 1
    poss_info: dict[int, dict] = {}
    poss_count: Counter = Counter()
    prev = None
    for k, j in spans:
        side = ev[k]["poss_team"]
        opp = other(side)
        body = ev[k:j + 1]
        mine = [x for x in body if x["team"] == side]
        pts = sum(x["points"] for x in body if x["score_for"] == side)
        first_period = prev is None or ev[prev[0]]["period"] != ev[k]["period"]
        pe = None if first_period else prev
        prev_out = poss_info[ev[pe[0]]["poss"]]["outcome"] if pe else ""
        lead = next((x for x in body if x["role"] in informative and x["team"] == side), body[0])
        if first_period:
            how = "period_start"
        elif lead["role"] == "steal":
            how = "steal"
        elif lead["role"] == "rebound" and lead["rebound"] != "offensive":
            how = "def_rebound"
        elif prev_out == "score":
            how = "after_score"
        elif prev_out == "turnover":
            how = "after_turnover"
        elif prev_out == "miss":
            how = "after_miss"
        else:
            how = "other"
        won = lead if how in ("steal", "def_rebound") else None
        lost = None
        if pe:
            lost = next((x for x in reversed(ev[pe[0]:pe[1] + 1])
                         if x["team"] == ev[pe[0]]["poss_team"] and x["role"] in informative), None)
        last_inf = next((x for x in reversed(mine) if x["role"] in informative), None)
        if pts:
            outcome = "score"
        elif any(x["role"] == "turnover" for x in mine):
            outcome = "turnover"
        elif last_inf is not None and last_inf["role"] in ("shot", "ft") and last_inf["made"] == 0:
            outcome = "miss"
        elif j == n - 1 or ev[j + 1]["period"] != ev[j]["period"]:
            outcome = "period_end"
        else:
            outcome = "other"
        prev_t = ev[pe[1]]["t"] if pe and ev[pe[1]]["t"] != "" else None
        t_start, t_end = ev[k]["t"], ev[j]["t"]
        secs = (t_end - prev_t) if (prev_t is not None and t_end != "") else ""
        players: list[str] = []
        for x in body:
            for name, team in ((x["p1"], x["p1_team"]), (x["p2"], x["p2_team"])):
                if name and team == side and name not in players:
                    players.append(name)
        s_mine, s_theirs = (ev[k]["s1"], ev[k]["s2"]) if side == t1 else (ev[k]["s2"], ev[k]["s1"])
        info = {"how": how, "won": won, "lost": lost, "outcome": outcome, "secs": secs,
                "prev_t": prev_t, "span": (k, j), "pe": pe}
        poss_info[ev[k]["poss"]] = info
        poss_count[side] += 1
        _row(w["possessions"], [
            *ctx, ev[k]["period"], ev[k]["poss"], side, opp, venue(side),
            _state(s_mine, s_theirs) if side else "", s_mine - s_theirs if side else "",
            ev[k]["clock"], t_start, t_end, secs, ev[k]["seq"], ev[j]["seq"], len(body), how,
            won["action"] if won else "", won["p1"] if won else "",
            lost["action"] if lost else "", lost["p1"] if lost else "",
            ev[j]["action"], ev[j]["p1"], outcome, pts,
            sum(1 for x in mine if x["role"] == "shot"),
            sum(1 for x in mine if x["role"] == "shot" and x["three"]),
            sum(1 for x in mine if x["role"] == "ft"),
            sum(1 for x in mine if x["rebound"] == "offensive"),
            int(any(x["role"] == "turnover" for x in mine)), "; ".join(players)])
        prev = (k, j)

    # ── scoring_plays.tsv and score_involvements.tsv ──
    def line(x: dict, side: str) -> str:
        mark = "[opp] " if x["team"] and x["team"] != side else ""
        return f"Q{x['period']} {x['clock']} {mark}{x['caption']}"

    flow = {t1: Counter(), t2: Counter()}
    leader, lead_changes, ties = "", 0, 0
    run_team, run_pts, run_seq = "", 0, 0
    score_no = 0
    for g_i, e in enumerate(ev):
        side = e["score_for"]
        if not side:
            continue
        score_no += 1
        opp = other(side)
        fb, ab = (e["s1"], e["s2"]) if side == t1 else (e["s2"], e["s1"])
        fa, aa = fb + e["points"], ab
        state_b, state_a = _state(fb, ab), _state(fa, aa)
        new_leader = side if fa > aa else "" if fa == aa else opp
        lc = int(bool(new_leader) and bool(leader) and new_leader != leader)
        if fa == aa:
            ties += 1
        if new_leader:
            lead_changes += lc
            leader = new_leader
        if side == run_team:
            run_pts += e["points"]
        else:
            run_team, run_pts, run_seq = side, e["points"], e["seq"]
        flow[side]["max_lead"] = max(flow[side]["max_lead"], fa - aa)
        flow[opp]["max_deficit"] = max(flow[opp]["max_deficit"], fa - aa)
        flow[side]["largest_run"] = max(flow[side]["largest_run"], run_pts)
        scorer = e["p1"] if e["p1_team"] == side else ""
        near = ev[max(0, g_i - 4):g_i + 5]
        # The assist note and the defender's error tag belong to the basket, not to the free
        # throws that share its clock.
        fg = e["role"] == "shot"
        assist = next((x for x in near if fg and x["role"] == "assist" and x["p1"] == scorer
                       and scorer and x["period"] == e["period"] and x["clock"] == e["clock"]), None)
        error = next((x for x in near if fg and x["role"] == "error" and x["team"] == opp
                      and x["period"] == e["period"] and x["clock"] == e["clock"]), None)
        defender = e["p2"] if e["p2_role"] == "guarded_by" else ""
        pi = poss_info.get(e["poss"], {})
        k0, _ = pi.get("span", (g_i, g_i))
        in_poss = ev[k0:g_i + 1]
        oreb = [x for x in in_poss if x["rebound"] == "offensive" and x["team"] == side]
        won = pi.get("won")
        how = pi.get("how", "")
        secs = (e["t"] - pi["prev_t"]) if pi.get("prev_t") is not None and e["t"] != "" else ""
        pe = pi.get("pe")
        start = pe[1] if pe and how in ("steal", "def_rebound", "after_turnover", "after_miss") else k0
        body = ev[start:g_i + 1] + ([assist] if assist is not None and assist["seq"] > e["seq"] else [])
        if len(body) > BUILD_MAX:
            cut = len(body) - BUILD_HEAD - BUILD_TAIL
            lines = ([line(x, side) for x in body[:BUILD_HEAD]] + [f"... ({cut} more events) ..."]
                     + [line(x, side) for x in body[-BUILD_TAIL:]])
        else:
            lines = [line(x, side) for x in body]
        kind = "FT" if e["role"] == "ft" else "3PT" if "3 PT" in e["action"] else "2PT"
        p = e["parts"]
        when = [*ctx, e["period"], e["clock"], e["clock_s"], e["t"]]
        _row(w["scoring"], [
            *when, e["seq"], score_no, side, opp, venue(side), e["points"], kind,
            int(e["action"].startswith("And One")), e["action"],
            *[p.get(d) or "" for d in DESCRIPTORS], scorer, assist["p2"] if assist else "",
            defender, error["p1"] if error else "", fb, ab, fb - ab, state_b, fa, aa, state_a,
            lc, int(fa == aa), int(state_a == "leading" and state_b != "leading"),
            e["clutch"], run_pts, run_seq, e["poss"], how, won["p1"] if won else "",
            won["action"] if won else "", secs, len(in_poss), int(bool(oreb)),
            oreb[-1]["p1"] if oreb else "", int(how in ("steal", "after_turnover")),
            e["caption"], " | ".join(lines)])
        goal = [*when, score_no, side, opp, e["points"], kind, scorer]

        def involve(x: dict, player: str, team: str, kind_: str) -> None:
            _row(w["involvements"], [*goal, player, team, kind_, x["action"], x["caption"], x["seq"]])

        if scorer:
            involve(e, scorer, side, "scorer")
        if assist is not None:
            involve(assist, assist["p2"], side, "assist")
        for x in oreb[-1:]:
            involve(x, x["p1"], side, "off_rebound")
        if won is not None and secs != "" and secs <= WON_BALL_S:
            involve(won, won["p1"], side, "won_ball")
        if defender:
            involve(e, defender, opp, "defender")
        if error is not None:
            involve(error, error["p1"], opp, "error")
    for side in (t1, t2):
        flow[side]["possessions"] = poss_count[side]
    flow["lead_changes"], flow["ties"] = lead_changes, ties
    flow["final"] = (s1, s2)
    return flow


# ── the whole build ────────────────────────────────────────────────────────────


def build_tables(root: Path, out: Path, only: set[str] | None = None) -> dict:
    """Read the corpus at `root`; write `out/*.tsv` and `out/README.txt`. Returns row counts."""
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root / "metadata.json").read_text())

    games: dict[str, dict] = {}
    for gid, entry in (meta.get("games") or {}).items():
        if only is not None and gid not in only:
            continue
        info_path = root / entry.get("game_info", "")
        if not info_path.is_file():
            continue
        info = json.loads(info_path.read_text())
        gdir = info_path.parent.parent
        report = gdir / "documents" / "espn_report.txt"
        head = report.read_text(errors="replace")[:400] if report.is_file() else ""
        site, home, neutral = site_and_home(head, info.get("team1", ""), info.get("team2", ""))
        games[gid] = {
            "info": info, "dir": str(gdir.relative_to(root)), "site": site, "home": home,
            "neutral": neutral, "clips": gdir / "clips" / "clips_metadata.json",
            "report": report.is_file(),
            "stat_player": gdir / "documents" / "game_stat_player.txt",
            "stat_team": gdir / "documents" / "game_stat_team.txt"}
    order = sorted(games, key=lambda g: (games[g]["info"].get("date", ""), g))

    # Which stat labels the box scores use, so every table has one column per label.
    p_cols, t_cols = Counter(), Counter()
    for gid in order:
        for key, counter in (("stat_player", p_cols), ("stat_team", t_cols)):
            path = games[gid][key]
            if path.is_file():
                for r in parse_game_stats(path.read_text(), team_level=key == "stat_team"):
                    counter.update(r["stats"].keys())
    p_stats, t_stats = _stat_columns(p_cols), _stat_columns(t_cols)

    stat_doc = ("one column per box-score label (0 when the box score does not list it, which it "
                "does not for a zero)")
    base = ["game_id", "season", "date", "season_type"]
    base_doc = {"game_id": "game id (its directory is in games.tsv)", "season": "e.g. 22-23",
                "date": "YYYY-MM-DD", "season_type": "regular-season, post-season (playoffs) or "
                                                     "play-in-season"}
    side_doc = {"venue": "home / away / neutral of `team` ('' when the site is unknown)"}

    w: dict[str, dict] = {}
    w["player_periods"] = _open(out / "player_periods.tsv",
                                [*base, "team", "opponent", "venue", "period", "player", *p_stats],
                                {**base_doc, **side_doc, "period": "1-4 quarters, 5+ overtimes",
                                 "player": "name as in the box score; a player appears only in "
                                           "the periods where he recorded a stat",
                                 "<stats>": stat_doc})
    w["team_periods"] = _open(out / "team_periods.tsv",
                              [*base, "team", "opponent", "venue", "period", *t_stats],
                              {**base_doc, **side_doc, "period": "1-4 quarters, 5+ overtimes",
                               "<stats>": stat_doc})
    w["events"] = _open(out / "events.tsv", EV_COLUMNS, {**base_doc, **EV_DOC})
    w["possessions"] = _open(out / "possessions.tsv", [
        *base, "period", "poss", "team", "opponent", "venue", "state", "margin", "clock",
        "t_start", "t_end", "secs", "seq_first", "seq_last", "n_events", "start_how",
        "won_action", "won_player", "prev_end_action", "prev_end_player", "end_action",
        "end_player", "outcome", "points", "fga", "fg3a", "fta", "off_rebounds", "turnover",
        "players"], {
        "(all)": "one row per possession (one side's spell with the ball), inferred from the order "
                 "and meaning of the events; its events are the rows of events with the same "
                 "game_id and poss. An opponent possession with no recorded event is invisible",
        "team": "the side with the ball", "state": "`team` leading/level/trailing at its start",
        "margin": "`team`'s margin at its start", "clock": "clock of its first event",
        "t_start": "t of its first event", "t_end": "t of its last event",
        "secs": "game seconds from the previous possession's last event to this one's last event "
                "(about how long it took)",
        "start_how": "how it began: period_start, def_rebound, steal, after_score (the opponent "
                     "scored: an inbound), after_turnover (a dead-ball turnover by the opponent), "
                     "after_miss (an opponent miss with no rebound recorded), other",
        "won_action": "for def_rebound / steal: the event that won the ball",
        "won_player": "the player who won it",
        "prev_end_action": "the last action of the opponent's previous possession (how they "
                           "lost the ball: the missed shot, the turnover, the made basket)",
        "prev_end_player": "the player who made it",
        "end_action": "action of its last event", "end_player": "p1 of its last event",
        "outcome": "score (it scored points), turnover, miss (ended on a missed shot or free "
                   "throw), period_end, other",
        "points": "points `team` scored in it", "fga": "field-goal attempts", "fg3a": "3-point "
        "attempts", "fta": "free-throw attempts", "off_rebounds": "offensive rebounds",
        "turnover": "1 when it contains a turnover",
        "players": "`team`'s players named in it, in order, `; `-separated"})
    who_doc = "as named in the box scores"
    w["scoring"] = _open(out / "scoring_plays.tsv", [
        *base, "period", "clock", "clock_s", "t", "seq", "score_no", "team", "opponent", "venue",
        "points", "kind", "and_one", "action", *DESCRIPTORS, "scorer", "assist", "defender",
        "error_by", "for_before", "against_before", "margin_before", "state_before", "for_after",
        "against_after", "state_after", "lead_change", "tie", "go_ahead", "clutch", "run_points",
        "run_start_seq", "poss", "poss_start", "won_player", "won_action", "poss_secs",
        "poss_events", "second_chance", "off_rebounder", "off_turnover", "caption", "build_up"], {
        "(all)": "one row per score (every made basket and made free throw, where the recorded "
                 "score goes up), for every game: who scored, who assisted, who defended, the "
                 "score around it and how its possession began. Use it for scoring runs, lead "
                 "changes, go-ahead / tying baskets, assisters and scorers, how points were "
                 "created",
        "score_no": "the score's number in its game (1, 2, ...)",
        "team": "the side that scored", "points": "1, 2 or 3",
        "kind": "2PT, 3PT or FT", "and_one": "1 when the basket came with a foul (And One)",
        "action": "the scoring action", "scorer": who_doc,
        "assist": "the passer the footage credits on a field goal (the 'assisted by' note), '' when "
                  "unassisted or a free throw",
        "defender": "the defender guarding the shot (guarded by), '' when none is named",
        "error_by": "the defender the footage tags with 'Error leading to goal' on this basket",
        "for_before": "`team`'s points before it", "against_before": "the opponent's",
        "margin_before": "for_before - against_before",
        "state_before": "`team` leading, level or trailing before it",
        "for_after": "`team`'s points after it", "against_after": "the opponent's",
        "state_after": "after it",
        "lead_change": "1 when the lead passed to `team` from the opponent (the last side to lead)",
        "tie": "1 when it tied the game", "go_ahead": "1 when `team` was not leading before and is "
                                                      "after",
        "clutch": "1 in clutch time (see events.clutch)",
        "run_points": "`team`'s unanswered points through this score (its current scoring run)",
        "run_start_seq": "events.seq of the run's first score",
        "poss_start": "possessions.start_how of the scoring possession",
        "won_player": "who won the ball that began it (the defensive rebounder or the stealer)",
        "won_action": "the event in which he won it",
        "poss_secs": "game seconds from the opponent's last event before the possession to this "
                     "score: small = quick strike / fast break",
        "poss_events": "events in the possession up to the score",
        "second_chance": "1 when `team` had an offensive rebound earlier in this possession",
        "off_rebounder": "the last such offensive rebounder",
        "off_turnover": "1 when the possession began from the opponent's turnover (steal or "
                        "dead ball): points off turnovers",
        "caption": "the scoring event",
        "build_up": "the possession as text, ` | `-separated `Q<period> <clock> caption` lines: from "
                    "the opponent's last event (the miss or turnover that gave up the ball) through "
                    "the score and its assist note; [opp] marks the defense; more than "
                    f"{BUILD_MAX} events show the first {BUILD_HEAD} and last {BUILD_TAIL}"})
    w["involvements"] = _open(out / "score_involvements.tsv", [
        *base, "period", "clock", "clock_s", "t", "score_no", "team", "opponent", "points", "kind",
        "scorer", "player", "player_team", "involvement", "action", "caption", "seq"], {
        "(all)": "one row per player's direct part in a score, for every game; the same score "
                 "has a row per person involved. A player's involvements in order are `WHERE "
                 "player = ... ORDER BY date, t`",
        "team": "the side that scored", "scorer": "who scored it",
        "player": "the player this row is about", "player_team": "his side",
        "involvement": "scorer, assist, off_rebound (the offensive rebound earlier in the "
                       "possession: a second chance), won_ball (the defensive rebound or steal "
                       f"that began the possession, at most {WON_BALL_S} s before the score), "
                       "defender (guarding the shot: points allowed), error (the defensive error "
                       "tag)",
        "action": "what he did", "caption": "the event", "seq": "events.seq"})

    flows: dict[str, dict] = {}
    acc = {"templates": {}, "vocab": Counter()}
    q_points: dict[tuple[str, str], dict[int, float]] = {}
    tgame_rows: list[list] = []
    pgame_rows: list[list] = []
    for gid in order:
        g = games[gid]
        i_ = g["info"]
        t1, t2 = i_.get("team1", ""), i_.get("team2", "")
        ctx = [gid, i_.get("season", ""), i_.get("date", ""), i_.get("season_type", "")]

        def venue(team: str) -> str:
            if g["home"]:
                return "home" if team == g["home"] else "away"
            return "neutral" if g["neutral"] else ""

        def opp_of(team: str) -> str:
            return t2 if team == t1 else t1 if team == t2 else ""

        prow = parse_game_stats(g["stat_player"].read_text(), False) if g["stat_player"].is_file() else []
        trow = parse_game_stats(g["stat_team"].read_text(), True) if g["stat_team"].is_file() else []
        roster: dict[str, str] = {}
        for r in prow:
            roster.setdefault(r["name"], r["team"])
            _row(w["player_periods"], [*ctx, r["team"], opp_of(r["team"]), venue(r["team"]),
                                       r["period"], r["name"],
                                       *[r["stats"].get(c, 0) for c in p_stats]])
        for r in trow:
            _row(w["team_periods"], [*ctx, r["team"], opp_of(r["team"]), venue(r["team"]),
                                     r["period"], *[r["stats"].get(c, 0) for c in t_stats]])
            q_points.setdefault((gid, r["team"]), {})[r["period"]] = _num(r["stats"].get("points"))
        ev = read_game_events(g["clips"], roster) if g["clips"].is_file() else []
        flow = process_game(gid, g, ev, w, acc) if ev else {}
        flows[gid] = flow

        # game-level sheets, kept small: one row per team and per player of this game
        n_periods = max([r["period"] for r in trow] or [4])
        by_team: dict[str, list[dict]] = {}
        for r in trow:
            by_team.setdefault(r["team"], []).append(r["stats"])
        for team in (t1, t2):
            opp = opp_of(team)
            mine_s = by_team.get(team, [])
            if not mine_s:
                continue
            tgame_rows.append([gid, team, opp, [sum(_num(s.get(c)) for s in mine_s) for c in t_stats],
                               [sum(_num(s.get(c)) for s in by_team.get(opp, [])) for c in t_stats],
                               n_periods])
        per_player: dict[tuple[str, str], list[dict]] = {}
        for r in prow:
            per_player.setdefault((r["team"], r["name"]), []).append(r)
        for (team, player), rows in per_player.items():
            periods = sorted({r["period"] for r in rows})
            pgame_rows.append([gid, team, player, ",".join(str(p) for p in periods), len(periods),
                               [_fmt(sum(_num(r["stats"].get(c)) for r in rows)) for c in p_stats]])
    for key in ("player_periods", "team_periods", "events", "possessions", "scoring",
                "involvements"):
        w[key]["fh"].close()

    # ── games ──
    def final(gid: str) -> tuple:
        i_ = games[gid]["info"]
        return i_.get("team1_score"), i_.get("team2_score")

    def quarters(gid: str, team: str) -> list:
        q = q_points.get((gid, team), {})
        return [_fmt(q[p]) if p in q else "" for p in (1, 2, 3, 4)] + \
            [_fmt(sum(v for p, v in q.items() if p >= 5)) if q else ""]

    tgm = _open(out / "games.tsv", [
        *base, "team1", "team2", "team1_score", "team2_score", "winner", "loser", "margin",
        "periods", "overtimes", "ht_team1", "ht_team2", "home_team", "site", "lead_changes",
        "times_tied", "has_report", "dir"], {
        **base_doc,
        "team1": "team1 of game_info: NOT necessarily the home side", "team2": "team2",
        "team1_score": "final", "team2_score": "final", "winner": "the team with more points",
        "margin": "winner's points minus loser's",
        "periods": "periods played (4, or 5+ with overtime)", "overtimes": "periods - 4",
        "ht_team1": "team1's points after two quarters (box score)", "ht_team2": "team2's",
        "home_team": "the home side, from the recap's dateline city; '' at a neutral site (e.g. "
                     "the 2020 bubble, LAKE BUENA VISTA) or when the city has two teams in the game",
        "site": "the recap's dateline city",
        "lead_changes": "how many times the lead passed from one side to the other (play-by-play)",
        "times_tied": "how many scores tied the game (play-by-play)",
        "has_report": "1 when documents/espn_report.txt exists", "dir": "the game's directory"})
    for gid in order:
        g, i_ = games[gid], games[gid]["info"]
        t1, t2 = i_.get("team1", ""), i_.get("team2", "")
        a, b = final(gid)
        win = lose = margin = ""
        if isinstance(a, int) and isinstance(b, int) and a != b:
            win, lose = (t1, t2) if a > b else (t2, t1)
            margin = abs(a - b)
        q1, q2 = q_points.get((gid, t1), {}), q_points.get((gid, t2), {})
        periods = max(list(q1) + list(q2) or [4])
        fl = flows.get(gid) or {}
        _row(tgm, [gid, i_.get("season", ""), i_.get("date", ""), i_.get("season_type", ""), t1, t2,
                   a, b, win, lose, margin, periods, periods - 4,
                   _fmt(q1.get(1, 0) + q1.get(2, 0)) if q1 else "",
                   _fmt(q2.get(1, 0) + q2.get(2, 0)) if q2 else "", g["home"], g["site"],
                   fl.get("lead_changes", ""), fl.get("ties", ""), int(g["report"]), g["dir"]])
    tgm["fh"].close()

    # ── team_games / player_games: the box scores per game, with result and flow ──
    def outcome(gid: str, team: str) -> list:
        i_ = games[gid]["info"]
        a, b = final(gid)
        mine, theirs = (a, b) if team == i_.get("team1") else (b, a)
        res = mg = ""
        if isinstance(mine, int) and isinstance(theirs, int):
            res, mg = ("W" if mine > theirs else "L" if mine < theirs else "T"), mine - theirs
        return [mine, theirs, res, mg]

    tg = _open(out / "team_games.tsv", [
        *base, "team", "opponent", "venue", "pts_for", "pts_against", "result", "margin",
        "overtimes", "q1", "q2", "q3", "q4", "ot", "q1_against", "q2_against", "q3_against",
        "q4_against", "ot_against", "ht_for", "ht_against", "max_lead", "max_deficit",
        "largest_run", "possessions", *t_stats, *[f"opp_{c}" for c in t_stats]], {
        "(all)": "one row per team per game, for EVERY game; the same game appears once per side",
        **base_doc, **side_doc, "team": "the side this row is about", "opponent": "the other side",
        "pts_for": "`team`'s final score (game_info)", "pts_against": "the opponent's",
        "result": "W or L", "margin": "pts_for - pts_against",
        "q1": "`team`'s points in the 1st quarter (likewise q2-q4); ot = all overtimes together",
        "q1_against": "the opponent's, likewise",
        "ht_for": "`team`'s points after two quarters", "ht_against": "the opponent's",
        "max_lead": "`team`'s largest lead in the game (play-by-play)",
        "max_deficit": "the largest deficit `team` faced (a win with max_deficit 20 = a 20-point "
                       "comeback)",
        "largest_run": "`team`'s longest run of unanswered points",
        "possessions": "`team`'s possessions (see possessions)",
        "<stats>": "box-score columns ADDED over the game's periods",
        "opp_<stats>": "the same, for the opponent in that game"})
    for gid, team, opp, mine_s, theirs_s, n_periods in tgame_rows:
        i_ = games[gid]["info"]
        fl = flows.get(gid) or {}
        mf, ma = quarters(gid, team), quarters(gid, opp)
        qf, qa = q_points.get((gid, team), {}), q_points.get((gid, opp), {})
        _row(tg, [gid, i_.get("season", ""), i_.get("date", ""), i_.get("season_type", ""), team,
                  opp, (("home" if team == games[gid]["home"] else "away") if games[gid]["home"]
                        else "neutral" if games[gid]["neutral"] else ""),
                  *outcome(gid, team), n_periods - 4, *mf, *ma,
                  _fmt(qf.get(1, 0) + qf.get(2, 0)) if qf else "",
                  _fmt(qa.get(1, 0) + qa.get(2, 0)) if qa else "",
                  (fl.get(team) or {}).get("max_lead", "") if fl else "",
                  (fl.get(team) or {}).get("max_deficit", "") if fl else "",
                  (fl.get(team) or {}).get("largest_run", "") if fl else "",
                  (fl.get(team) or {}).get("possessions", "") if fl else "",
                  *[_fmt(v) for v in mine_s], *[_fmt(v) for v in theirs_s]])
    tg["fh"].close()
    del tgame_rows

    pg = _open(out / "player_games.tsv", [
        *base, "team", "opponent", "venue", "player", "periods", "n_periods", "team_pts",
        "opp_pts", "result", "team_margin", *p_stats], {
        "(all)": "one row per player per game he appears in the box score, for EVERY game (a "
                 "player who recorded no stat at all is not listed)",
        **base_doc, **side_doc, "team": "the player's side",
        "periods": "the periods in which he recorded a stat, e.g. 1,2,4",
        "n_periods": "how many", "team_pts": "his team's final score", "opp_pts": "the opponent's",
        "result": "his team's result, W or L", "team_margin": "team_pts - opp_pts",
        "<stats>": "box-score columns ADDED over the game's periods (a double-double is two of "
                   "points/rebounds/assists/steals >= 10)"})
    for gid, team, player, periods, n_p, stats in pgame_rows:
        i_ = games[gid]["info"]
        g = games[gid]
        t1, t2 = i_.get("team1", ""), i_.get("team2", "")
        opp = t2 if team == t1 else t1
        ven = ("home" if team == g["home"] else "away") if g["home"] else "neutral" if g["neutral"] else ""
        _row(pg, [gid, i_.get("season", ""), i_.get("date", ""), i_.get("season_type", ""), team,
                  opp, ven, player, periods, n_p, *outcome(gid, team), *stats])
    pg["fh"].close()
    del pgame_rows

    # ── templates and vocabulary ──
    ttp = _open(out / "templates.tsv", ["template", "action", "role", "n", "n_games", "example"],
                {"template": "one distinct event wording, as in events.template",
                 "n": "how many events have it", "n_games": "in how many games",
                 "example": "one caption with this wording"})
    for tpl, (cnt, ng, _, action, role, example) in sorted(acc["templates"].items(),
                                                           key=lambda kv: (-kv[1][0], kv[0])):
        _row(ttp, [tpl, action, role, cnt, ng, example])
    ttp["fh"].close()
    tv = _open(out / "vocab.tsv", ["column", "value", "n"],
               {"(all)": "every value the events' parsed columns take (action, zone, shot_type, "
                         "move, play_type, drive, hand, contest) and how often: look a wording up "
                         "here before filtering on it"})
    for (column, value), cnt in sorted(acc["vocab"].items(), key=lambda kv: (kv[0][0], -kv[1])):
        _row(tv, [column, value, cnt])
    tv["fh"].close()

    # ── season records: players and teams ──
    ent_rows, sp_rows, st_rows = [], [], []
    sp_cols, st_cols = Counter(), Counter()
    for kind, section in (("player", "season_players"), ("team", "season_teams")):
        for eid, seasons in (meta.get(section) or {}).items():
            for season, files in (seasons or {}).items():
                if not isinstance(files, dict):
                    continue
                einfo = root / files.get("entity_info", "")
                info = json.loads(einfo.read_text()) if einfo.is_file() else {}
                team = info.get("team_name", "")
                ent_rows.append([kind, season, eid, info.get("entity_name", ""), team,
                                 info.get("games_played", ""),
                                 str(einfo.parent.parent.relative_to(root)) if einfo.is_file() else ""])
                sfile = root / files.get(f"season_stat_{kind}", "")
                if not sfile.is_file():
                    continue
                name, steam, gp, rows = parse_season_stats(sfile.read_text())
                for r in rows:
                    (sp_cols if kind == "player" else st_cols).update(r["stats"].keys())
                    (sp_rows if kind == "player" else st_rows).append(
                        [season, eid, info.get("entity_name", "") or name, steam or team, gp,
                         r["period"], r["stats"]])
    tent = _open(out / "entities.tsv", ["kind", "season", "id", "name", "team", "games_played", "dir"],
                 {"kind": "player or team", "team": "the player's team that season (entity_info)",
                  "dir": "its directory"})
    for r in sorted(ent_rows, key=lambda r: (r[0], r[1], r[3])):
        _row(tent, r)
    tent["fh"].close()

    tables = [tgm, tg, pg, w["events"], w["scoring"], w["involvements"], w["possessions"], ttp,
              tv, w["player_periods"], w["team_periods"], tent]
    for fname, rows, cols, label in (("season_players.tsv", sp_rows, sp_cols, "player"),
                                     ("season_teams.tsv", st_rows, st_cols, "team")):
        cl = _stat_columns(cols)
        tbl = _open(out / fname, ["season", "id", "name", "team", "games_played", "period", *cl],
                    {"id": f"{label} id (entities.tsv)", "period": "1-4 quarters, 5+ overtimes",
                     "<stats>": "per-game AVERAGES in that period over the season, as the season "
                                "files give them; for exact season totals add up player_games / "
                                "team_games instead"})
        for r in rows:
            _row(tbl, [*r[:6], *[r[6].get(c, 0) for c in cl]])
        tbl["fh"].close()
        tables.append(tbl)

    _write_readme(out, tables)
    return {t["path"].name: t["rows"] for t in tables}


def _write_readme(out: Path, tables: list) -> None:
    lines = [
        "[Tables] `tables/` holds the corpus flattened into tab-separated files, built from the files "
        "described below. Line 1 of each is its header; every row is one fact and carries its "
        "game_id, season and date, so one `awk -F'\\t'` pass over one file answers a question "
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


# ── SQL over the tables ────────────────────────────────────────────────────────

_INT = re.compile(r"^-?\d+$")
_REAL = re.compile(r"^-?(?:\d+\.?\d*|\.\d+)$")
#: Columns indexed in the database, where a table has them.
INDEXED = ("game_id", "player", "team", "name", "scorer", "p1", "p2", "action", "season")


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


def load_tables(tables_dir: Path, conn: sqlite3.Connection) -> sqlite3.Connection:
    """Every `*.tsv` in `tables_dir` as a table of the same name in `conn`. Two streaming passes
    per file: one to learn each column's type, one to insert."""
    for path in sorted(tables_dir.glob("*.tsv")):
        table = path.stem
        with open(path, encoding="utf-8") as fh:
            header = fh.readline().rstrip("\n").split("\t")
        width = len(header)
        kinds = ["INTEGER"] * width
        seen = [False] * width
        open_cols = list(range(width))
        for r in _tsv_rows(path, width):
            still = []
            for k in open_cols:
                v = r[k]
                if v == "":
                    still.append(k)
                    continue
                seen[k] = True
                if kinds[k] == "INTEGER" and _INT.match(v):
                    still.append(k)
                    continue
                if _REAL.match(v):
                    kinds[k] = "REAL"
                    still.append(k)
                else:
                    kinds[k] = "TEXT"
            open_cols = still
        types = ["TEXT" if c == "id" or c.endswith("_id") or c == "season" or not seen[k] else kinds[k]
                 for k, c in enumerate(header)]
        cols = ", ".join(f'"{c}" {t}' for c, t in zip(header, types))
        conn.execute(f'DROP TABLE IF EXISTS "{table}"')
        conn.execute(f'CREATE TABLE "{table}" ({cols})')
        numeric = [k for k, t in enumerate(types) if t != "TEXT"]

        def rows():
            for r in _tsv_rows(path, width):
                for k in numeric:
                    if r[k] == "":
                        r[k] = None
                yield r

        conn.executemany(f'INSERT INTO "{table}" VALUES ({", ".join("?" * width)})', rows())
        for c in INDEXED:
            if c in header:
                conn.execute(f'CREATE INDEX "ix_{table}_{c}" ON "{table}" ("{c}")')
        conn.commit()
    return conn


def write_database(tables_dir: Path, target: Path) -> None:
    """The tables as one SQLite file, written beside and renamed into place when complete."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    conn = sqlite3.connect(str(tmp))
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA cache_size = -200000")
    load_tables(tables_dir, conn)
    conn.execute("ANALYZE")
    conn.commit()
    conn.close()
    os.replace(tmp, target)


def database_path(tables_dir: Path) -> Path:
    return tables_dir.parent / SQL_DIR / SQL_FILE


_LOCAL = threading.local()
_MEM: dict[str, sqlite3.Connection] = {}
_MEM_LOCK = threading.Lock()


def tables_db(tables_dir: Path) -> sqlite3.Connection:
    """This thread's read-only connection to the build's database, or — for a build without one —
    a shared in-memory copy loaded from the TSVs."""
    path = database_path(tables_dir)
    key = str(path.resolve()) if path.is_file() else str(tables_dir.resolve())
    conns = getattr(_LOCAL, "conns", None)
    if conns is None:
        conns = _LOCAL.conns = {}
    if key in conns:
        return conns[key]
    if path.is_file():
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True,
                               check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
    else:
        with _MEM_LOCK:
            if key not in _MEM:
                mem = sqlite3.connect(":memory:", check_same_thread=False)
                load_tables(tables_dir, mem)
                mem.execute("PRAGMA query_only = ON")
                _MEM[key] = mem
            conn = _MEM[key]
    conn.create_function("REGEXP", 2, _regexp, deterministic=True)
    conns[key] = conn
    return conn


def schema_text(conn: sqlite3.Connection) -> str:
    lines = []
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                 "AND name NOT LIKE 'sqlite_%' ORDER BY name"):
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
    example = ("sql(query=\"SELECT scorer, SUM(points) AS pts FROM scoring_plays WHERE season='22-23' "
               "AND clutch=1 GROUP BY scorer ORDER BY pts DESC LIMIT 5\")")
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
        shared = conn in _MEM.values()
        lock = _MEM_LOCK if shared else threading.Lock()
        with lock:
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20_000)
            try:
                cur = conn.execute(query)
                header = [d[0] for d in (cur.description or [])]
                rows = cur.fetchmany(max_rows + 1)
                more = len(rows) > max_rows
                rest = sum(1 for _ in cur) if more else 0
            except sqlite3.Warning as failure:
                raise ToolError(f"{failure} — send one statement only")
            except sqlite3.Error as failure:
                msg = str(failure)
                if msg == "interrupted":
                    msg = (f"the query ran longer than {self.TIMEOUT_S:.0f} s and was stopped; "
                           f"filter earlier (season, game_id, team, player) or join on game_id")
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


# ── the representation ─────────────────────────────────────────────────────────


class RawFilesTablesSql(RawFiles):
    """The corpus tree unchanged, plus `tables/` (the same facts as flat, one-row-per-fact TSVs,
    every caption split into its parts, possessions and scoring plays traced) and the same tables
    as a SQLite database, queried with `sql` beside the shell."""

    name = "raw_files_tables_sql_nba_possessions_scoring_plays"

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        for _ in records:
            pass
        root = Path(self.corpus.root)
        tree = Path(self.build_dir) / TREE
        _mirror(root, tree)
        tables = tree / TABLES
        counts = build_tables(root, tables)
        write_database(tables, database_path(tables))
        self.notes["tables"] = counts
        yield from ()

    def verify_build(self, out: Path) -> list[str]:
        problems = list(super().verify_build(out))
        tables = Path(out) / TREE / TABLES
        if not (tables / "README.txt").is_file():
            problems.append(f"no tables were written under {tables}")
            return problems
        db = database_path(tables)
        if not db.is_file():
            problems.append(f"the tables database {db} was not written")
            return problems
        try:
            conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            n = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            s = conn.execute("SELECT COUNT(*) FROM scoring_plays").fetchone()[0]
            conn.close()
            self.notes["events_rows"], self.notes["scoring_rows"] = n, s
            if not n or not s:
                problems.append("the events or scoring_plays table is empty")
        except sqlite3.Error as failure:
            problems.append(f"the tables database cannot be read: {failure}")
        return problems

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
                        "carries its game_id, season and date, so one query answers a question "
                        "that spans many games.")
            elif line.strip().startswith("columns: "):
                continue
            doc.append(line.replace("`awk -F'\\t'` ", ""))
        schema = schema_text(tables_db(tables))
        return (base + "\n\n" + "\n".join(doc).strip()
                + "\n\n[SQL schema] table (rows): column TYPE, ...\n" + schema)


TABLES_PROMPT = SYSTEM_PROMPT + """
# Working with the tables
- **Questions spanning many games** (a season, "across 2018-19 to 2022-23", "which team / player",
  "how often", rates and shares): answer with the `sql` tool over the tables, not by opening game
  files one by one. Put the whole computation in one query: filter, JOIN tables on game_id (and
  team, period), GROUP BY, and build intermediate steps as CTEs (`WITH a AS (...), b AS (...)
  SELECT ...`). Write the query over several lines when that makes it clearer.
- **Which table.** Every game has both box scores and play-by-play, but not every game of a season
  is in the corpus: say "in the available games" when a figure covers a season.
  - Totals and records (points, rebounds, assists, made threes, wins, margins, quarter scores,
    double-doubles, a team's record or a player's season): `player_games` / `team_games` (the box
    scores added up per game, with result and margin; `team_games` also has quarter scores, the
    opponent's figures as `opp_*`, largest lead / deficit and longest run), or `player_periods` /
    `team_periods` by quarter. Box scores are the official counts.
  - Anything that depends on how or when plays happened (shot zone, shot type, play type,
    contested, who guarded whom, who assisted whom, clutch time, the last two minutes, the score
    at the time, runs, lead changes, possessions): `events`, `scoring_plays`, `possessions`. The
    play-by-play is close to complete; when a total from it and the box score differ slightly,
    report the box score's.
  - Playoffs vs regular season: `season_type` ('post-season', 'regular-season', 'play-in-season').
  - `team1` / `team2` are NOT home and away. Use `venue` (home/away/neutral) or
    `games.home_team`.
- **Time**: `period` 1-4 are quarters, 5+ overtimes; `clock` / `clock_s` are time REMAINING in
  the period; `t` is seconds elapsed in the game. "Last two minutes of the 4th" = `period = 4
  AND clock_s <= 120`; "clutch" = `clutch = 1`.
- **Names**: players appear as in the box scores (e.g. 'O.G. Anunoby'), suffixes such as Jr. may
  be missing; team names appear in full ('Los Angeles Lakers'). When unsure, look the name up
  first with `LIKE` on a distinctive fragment, then use the exact spelling that comes back.
- **Who did what in an event**: each event's caption is already split into columns: `action`,
  `role` (shot = field-goal attempt, ft, rebound, steal, turnover, assist, drawn, error, other),
  `made`, `three`, `zone`, `shot_type`, `move`, `play_type`, `drive`, `hand`, `contest`, the actor
  `p1` and `p2` (the passer, `p2_role = 'assisted_by'`, or the defender guarding the shot,
  `p2_role = 'guarded_by'`), and `rebound` (offensive/defensive). Look the values up in `vocab`
  (`SELECT value, n FROM vocab WHERE column = 'play_type'`) instead of guessing spellings, and do
  not cut names out of `caption` with string functions. Wordings worth knowing: 'Foul' is a foul
  COMMITTED by p1; '2 Point Foul' is a shooting foul DRAWN by p1; 'And One' is a made basket plus
  a foul; 'Error leading to goal' tags a defender on a basket the other side scored; an 'assisted
  by' row is a note on a basket (p1 scored, p2 passed), not a play of its own.
- **Scores and the people who made them**: `scoring_plays` has one row per score with `scorer`,
  `assist`, `defender`, the shot's description, the score before and after, `lead_change`, `tie`,
  `go_ahead`, `clutch`, `run_points` (the scoring side's unanswered points so far), and how the
  possession began (`poss_start`, `won_player`, `second_chance`, `off_turnover`, `poss_secs`) with
  `build_up`, the possession as readable text. `score_involvements` has the same one player per
  row (`involvement` = scorer, assist, off_rebound, won_ball, defender, error): use it for "what
  did X do on each basket", assister-scorer pairs, points allowed as the defender. For "how was this
  basket / run created" read `build_up` for that game first: `SELECT score_no, period, clock,
  team, scorer, assist, run_points, build_up FROM scoring_plays WHERE game_id = '...' AND ...`.
- **Possessions**: `possessions` has one row per possession: `start_how` (after_score,
  def_rebound, steal, after_turnover, after_miss, period_start), who won the ball, `outcome`
  (score / turnover / miss / period_end), `points`, `fga`, `off_rebounds`, `secs`. Points off
  turnovers, second-chance points, fast-break-like quick scores and points per possession come
  from these and from `scoring_plays` (`off_turnover`, `second_chance`, `poss_secs`). Possessions
  are inferred from the order and meaning of the events, so when a question defines its terms
  precisely, check one or two qualifying cases against their `events` rows before trusting a count.
- **Questions about specific moments** (who did what in one game): find the game in `games`
  (by date and teams), then read `scoring_plays` / `events` for it ordered by `seq`, or read the
  game's own files (the recap) with the shell.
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
    "reading files); a looser match on names, dates or teams (a name may lack a suffix such as "
    "Jr. or be spelled differently, a date may be off by a day, team1 is not always the home "
    "side); or the same fact computed another way. If the evidence stays partial, give the "
    "best-supported answer from what you have — a partial or approximate answer is worth more "
    "than none.")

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
    #: The source system's lineage used no research skills; none are declared here either.
    skills: dict = {}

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
