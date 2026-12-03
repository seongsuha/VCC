"""Play-by-play tables: the clip JSON flattened into one deduplicated, tab-separated row per play.

The seed hands the agent `clips_metadata.json` as it arrives: 400 KB of indented JSON per game, with
overlapping windows (so a play can appear twice), captions that carry no clock or team, and the clock
living in a separate escaped `game_logs` string. Every question about a run, a lead, a quarter or a
season-wide count therefore starts with several turns of reverse-engineering that JSON, and a count
taken with `grep | wc -l` over it double-counts.

This build lays out its own tree. Every original file is kept (hard-linked, or copied), and beside them:

    games.tsv                         one row per game: season, type, date, teams, final score
    players.tsv / teams.tsv           one row per player-season / team-season
    plays/<season>.tsv                every play of the season, one row each, in game order
    NBA/<season>/games/<id>/plays.tsv the same rows for one game
    README.txt                        the columns, and the values each column takes in this corpus

A play row joins a caption to its play-by-play line (exact clock and team), parses the caption into
columns (action, area, finish, move, play type, drive, hand, contest, defender), folds the
"assisted by" event into the made shot it belongs to, carries the running score, and records the
points the play scored. Play-by-play lines no caption covers (screens, for instance) are kept as rows
of their own. The vocabulary in README.txt is counted from the corpus at build time.

The same tables are also loaded into one read-only SQLite database, `plays.db`, which the agent queries
with a `sql` tool beside the shell. Season-wide counts, rankings and "what happened right after X"
questions are joins, group-bys and window functions; written as awk one-liners over four season files
they took most of the turn budget and were often wrong. In the database every play carries its order in
the game (`seq`), the opponent, and the acting team's own score and the opponent's after the play, so
leads, runs and "the next play" are a column or a LAG/LEAD away.

On top of the rows, the database carries the box-score meaning of each play, worked out once at build
time instead of re-derived (often wrongly) inside every query: whether it is a field-goal attempt or
make, a 3-point attempt, a free throw (an and-one make counts as the made field goal it is, though its
action is not "... PT Made"); which team gave the ball away (a steal is the other team's turnover, and
the source records only the steal); whether a rebound is offensive or defensive; and which possession
the play belongs to, which team had the ball, how that possession began (after a score, a missed shot,
a turnover or a steal) and how many offensive rebounds it had seen (second chances). Possessions are
also a table of their own, one row per trip, with how it started and ended and what it produced.

The corpus also ships each game's official box score, per period, for every player and team, as
text sheets. Questions about totals — a 50-point game, a double-double, who led a team in rebounds,
who won the third quarter, a team's 3-pointers in Game 1 — were answered by adding up plays, which
drops and-ones and anything no caption covers, and took several turns of query-writing each time.
The build parses those sheets into four tables (player_periods, player_games, team_periods,
team_games), with the opponent's stats beside each team's and the winner marked, so a box-score
total is one lookup and the play tables are left for what only they can say.

The state of the game around each play is laid out too. The score a source line carries is the score
once its moment is over, so the lines listed before the basket they belong to (the opponent's "Error
leading to goal", the foul on an and-one) already showed the points and the basket showed none; the
score now moves only on the row that scored, by its points. On that score each play carries the
acting team's margin before and after it, whether it put that team ahead, and whether it is the play
after which the eventual winner led for good; the clock is also a number of seconds; and each game
carries its lead changes, ties and largest leads. "From behind to tied or ahead in the final minute",
"the basket that put them ahead for good", "after falling behind by 17" were window-function puzzles
over text clocks and a score one row early, and the agent spent whole budgets on them.

The database also states its own vocabulary, so the agent does not learn it by trial and error. The
`sql` tool's schema lists the values of every column that has only a few (stype is 'post-season',
not 'playoffs'; teams.team is always empty); every reply checks each quoted value the query
compares a column with against the values that column holds and names any that match no row, with
the closest that exist (a misspelt name, 'Catch-and-shoot' for 'Catch and Shoot', '' where empty
cells are NULL); and an unknown column comes back with the nearest column names.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from evosearch.harness import parsing
from evosearch.harness.react import FAMILIES
from evosearch.harness.react.base import (FINAL_TURN_WARNING, NO_ACTION_REMINDER, SAID_NOTHING,
                                          SERVER_UNAVAILABLE, TRUNCATED_REMINDER, Turn,
                                          _answer_from, _api_calls, _as_dicts)
from evosearch.ingest.records import Record
from evosearch.representations.raw_files import RawFiles
from evosearch.representations.raw_files.agent import SYSTEM_PROMPT, RawFilesAgent
from evosearch.representations.raw_files.build import TREE
from evosearch.tools.base import Tool, ToolError
from evosearch.tools.registry import build_toolset

COLUMNS = ("season", "stype", "date", "game_id", "team1", "team2", "period", "clock", "gsec",
           "team", "player", "action", "pts", "score1", "score2", "assist", "area", "finish",
           "move", "playtype", "drive", "hand", "contest", "defender", "note")
VOCAB_COLUMNS = ("action", "area", "finish", "move", "playtype", "drive", "hand", "contest")
README = "README.txt"
DB = "plays.db"
INT_COLUMNS = {"period", "gsec", "pts", "score1", "score2", "seq", "team_score", "opp_score",
               "plays", "periods", "games_played", "fga", "fgm", "three", "fta", "ftm", "tov",
               "poss", "chance", "start_gsec", "end_gsec", "first_seq", "last_seq", "opp_pts",
               "fg3a", "fg3m", "oreb", "margin_before", "margin_after", "go_ahead",
               "ahead_for_good", "lead_changes", "times_tied", "team1_max_lead", "team2_max_lead",
               "winner_max_deficit"}
#: Stored as real numbers: the clock in seconds (it has tenths in a period's last minute).
REAL_COLUMNS = {"secs_left"}
#: What each play means in box-score terms, worked out at build time (see `play_semantics`).
SEMANTIC_COLUMNS = ("kind", "fga", "fgm", "three", "fta", "ftm", "tov", "tov_team", "reb",
                    "poss", "offense", "poss_start", "chance")
#: The state of the game around each play, worked out at build time (see `game_state`).
STATE_COLUMNS = ("secs_left", "margin_before", "margin_after", "go_ahead", "ahead_for_good")
#: The database's play columns: the TSV's, plus the play's order in its game, the clock as a number,
#: the opponent, the score from the acting team's side before and after the play, and lead flags.
DB_PLAY_COLUMNS = (COLUMNS[:4] + ("seq",) + COLUMNS[4:8] + ("secs_left",) + COLUMNS[8:10]
                   + ("opponent",) + COLUMNS[10:15]
                   + ("team_score", "opp_score", "margin_before", "margin_after") + COLUMNS[15:]
                   + SEMANTIC_COLUMNS + ("go_ahead", "ahead_for_good"))
DB_POSS_COLUMNS = ("season", "stype", "date", "game_id", "poss", "period", "offense", "defense",
                   "start", "end", "start_clock", "end_clock", "start_gsec", "end_gsec",
                   "first_seq", "last_seq", "pts", "opp_pts", "fga", "fgm", "fg3a", "fg3m", "fta",
                   "ftm", "oreb", "tov", "plays")
DB_GAME_COLUMNS = ("season", "stype", "date", "game_id", "team1", "team2", "score1", "score2",
                   "winner", "loser", "periods", "lead_changes", "times_tied", "team1_max_lead",
                   "team2_max_lead", "winner_max_deficit", "plays", "dir")
DB_ENTITY_COLUMNS = ("season", "id", "name", "team", "games_played", "dir")

LOG_RE = re.compile(r"^\[Q(\d+) ([0-9:.]+)\] \[([^\]]*)\] (.*)$")
WHO_RE = re.compile(r"^(.*?) \(#([^)]*)\) (.*)$")
LOG_SCORE_RE = re.compile(r"\s*-\s*Score:\s*(.+?) (\d+)\s*-\s*(\d+) (.+?)\s*$")
CAP_SCORE_RE = re.compile(r"\s*\(Score:[^()]*\)\.?\s*$")
MADE_RE = re.compile(r"^(\d)\s*PT Made", re.I)
#: The caption's clauses, in the order a caption writes them.
CLAUSES = (("area", " from "), ("finish", " with a "), ("move", " using a "),
           ("playtype", " during a "), ("drive", " involving a "), ("hand", " with the "),
           ("contest", " while "), ("defender", " guarded by "))


# ── parsing ───────────────────────────────────────────────────────────────────

def _clean(value: Any) -> str:
    return re.sub(r"[\t\r\n]+", " ", str(value if value is not None else "")).strip()


def _secs(clock: str) -> float | None:
    try:
        minutes, _, seconds = str(clock).strip().lstrip("~").partition(":")
        return int(minutes) * 60 + float(seconds) if _ else float(minutes)
    except ValueError:
        return None


def _fmt(secs: float) -> str:
    secs = max(0.0, secs)
    return f"{int(secs // 60)}:{int(round(secs % 60)) if secs % 60 < 59.5 else 59:02d}"


def _gsec(period: int, left: float | None) -> str:
    if left is None or not period:
        return ""
    length = 720 if period <= 4 else 300
    base = 720 * min(period - 1, 4) + 300 * max(period - 5, 0)
    return str(int(round(base + length - left)))


def parse_caption(caption: str) -> dict[str, str]:
    """`Name (#n) performed <action> from <area> with a <finish> ... guarded by <defender>`."""
    out = {"player": "", "num": "", "action": "", "assist": ""}
    body = CAP_SCORE_RE.sub("", caption or "").strip()
    who = WHO_RE.match(body)
    if not who:
        out["action"] = body
        return out
    out["player"], out["num"], rest = who.group(1).strip(), who.group(2).strip(), who.group(3)
    if rest.startswith("assisted by "):
        out["action"], out["assist"] = "assisted by", rest[len("assisted by "):].strip()
        return out
    if rest.startswith("performed "):
        rest = rest[len("performed "):]
    found, pos = [], 0
    for key, marker in CLAUSES:
        at = rest.find(marker, pos)
        if at >= 0:
            found.append((at, key, marker))
            pos = at + len(marker)
    out["action"] = (rest[:found[0][0]] if found else rest).strip()
    for n, (at, key, marker) in enumerate(found):
        end = found[n + 1][0] if n + 1 < len(found) else len(rest)
        value = rest[at + len(marker):end].strip()
        if key == "hand" and value.lower().endswith(" hand"):
            value = value[:-5].strip()
        out[key] = value
    return out


def _last_group(text: str) -> int | None:
    """Where the parenthesised group that ends `text` opens. Only the last, balanced group: in
    `And One (3 PT) from Corner (Jumper, Right Hand)` that is the shot's details, not `(3 PT`."""
    text = text.rstrip()
    if not text.endswith(")"):
        return None
    depth = 0
    for i in range(len(text) - 1, -1, -1):
        depth += {")": 1, "(": -1}.get(text[i], 0)
        if depth == 0:
            return i
    return None


def parse_log(line: str) -> dict[str, Any] | None:
    """`[Q1 11:20] [Team] Name (#n) 3 PT Made from Corner (Jumper, ...) - Score: A 0-3 B`."""
    m = LOG_RE.match(line.strip())
    if not m:
        return None
    out: dict[str, Any] = {"period": int(m.group(1)), "clock": m.group(2), "team": m.group(3).strip(),
                           "player": "", "num": "", "assist": "", "area": "", "note": "",
                           "score": {}}
    body = m.group(4)
    sm = LOG_SCORE_RE.search(body)
    if sm:
        out["score"] = {sm.group(1).strip(): int(sm.group(2)), sm.group(4).strip(): int(sm.group(3))}
        body = body[:sm.start()]
    who = WHO_RE.match(body)
    rest = body
    if who:
        out["player"], out["num"], rest = who.group(1).strip(), who.group(2).strip(), who.group(3)
    if rest.startswith("assisted by "):
        out["action"], out["assist"] = "assisted by", rest[len("assisted by "):].strip()
        return out
    opened = _last_group(rest)
    if opened is not None:
        out["note"], rest = rest[opened + 1:rest.rstrip().rfind(")")].strip(), rest[:opened].rstrip()
    action, sep, area = rest.partition(" from ")
    out["action"], out["area"] = action.strip(), area.strip() if sep else ""
    return out


def _key(player: str, num: str, action: str) -> tuple[str, str, str]:
    return (player.lower(), num, action.lower())


def _window_order(name: str, index: int) -> tuple[int, int]:
    tail = str(name).rsplit("_", 1)[-1]
    return (int(tail) if tail.isdigit() else index, index)


# ── one game ──────────────────────────────────────────────────────────────────

def game_plays(clips: dict[str, Any], info: dict[str, Any]) -> list[dict[str, Any]]:
    """Every play of one game, deduplicated across overlapping windows, in game order."""
    raw = clips.get("windows") or {}
    items = list(raw.items()) if isinstance(raw, dict) else [(str(i), w) for i, w in enumerate(raw)]
    items = [it for _, it in sorted(((_window_order(n, i), w) for i, (n, w) in enumerate(items)),
                                    key=lambda x: x[0])]
    team1, team2 = info.get("team1", ""), info.get("team2", "")

    instances: dict[str, list[dict[str, Any]]] = {}
    windows: list[dict[str, Any]] = []
    events: dict[str, dict[str, Any]] = {}
    for wi, window in enumerate(items):
        if not isinstance(window, dict):
            continue
        meta = window.get("metadata") or {}
        video = window.get("video_window") or {}
        period = window.get("period") or video.get("period") or 0
        logs = meta.get("game_logs") or ""
        lines = [l.strip() for l in (logs.split("\n") if isinstance(logs, str) else logs)
                 if isinstance(l, str) and l.strip()]
        counts = Counter(lines)
        order: list[str] = []
        for pos, line in enumerate(lines):
            if line in order:
                continue
            order.append(line)
            held = instances.setdefault(line, [])
            parsed = parse_log(line)
            while len(held) < counts[line]:
                held.append({"line": line, "parsed": parsed, "wi": wi, "pos": pos, "used": False})
        clock = meta.get("game_clock_window") or {}
        windows.append({"lines": order, "period": int(period or 0),
                        "end": clock.get("end_remaining"), "vstart": video.get("start") or 0.0})
        for k, (eid, ev) in enumerate((meta.get("events") or {}).items()):
            if eid in events or not isinstance(ev, dict):
                continue
            events[eid] = {"wi": len(windows) - 1, "k": k, "second": ev.get("second") or 0.0,
                           "caption": ev.get("caption") or "", "score": ev.get("score") or {}}

    # who plays for whom, from the lines that say so
    team_of: dict[tuple[str, str], str] = {}
    for held in instances.values():
        p = held[0]["parsed"]
        if p and p["player"] and p["team"]:
            team_of.setdefault((p["player"].lower(), p["num"]), p["team"])

    rows: list[dict[str, Any]] = []
    ordered = sorted(events.values(), key=lambda e: (e["wi"], e["second"], e["k"]))
    for ev in ordered:
        cap = parse_caption(ev["caption"])
        win = windows[ev["wi"]]
        key = _key(cap["player"], cap["num"], cap["action"])
        match = None
        for distance in (0, 1, -1, 2, -2):
            wj = ev["wi"] + distance
            if not 0 <= wj < len(windows) or (distance and windows[wj]["period"] != win["period"]):
                continue
            for line in windows[wj]["lines"]:
                p = instances[line][0]["parsed"]
                if p and _key(p["player"], p["num"], p["action"]) == key:
                    free = [i for i in instances[line] if not i["used"]]
                    if free:
                        match = free[0]
                        break
            if match:
                break
        row = {c: "" for c in COLUMNS}
        row.update({k: v for k, v in cap.items() if k in row})
        row["period"] = win["period"] or (match["parsed"]["period"] if match else 0)
        row["_second"], row["_wi"], row["_pos"] = ev["second"], ev["wi"], ev["k"]
        row["_score"] = ev["score"] if isinstance(ev["score"], dict) else {}
        if match:
            match["used"] = True
            match["second"] = ev["second"]
            p = match["parsed"]
            row["clock"], row["team"], row["period"] = p["clock"], p["team"], p["period"]
            row["_pos"] = match["pos"]
            if not row["_score"]:
                row["_score"] = p["score"]
        else:
            row["team"] = team_of.get((cap["player"].lower(), cap["num"]), "")
        rows.append(row)

    # an unmatched caption takes the clock of the nearest matched play in its window
    by_window = defaultdict(list)
    for row in rows:
        if row["clock"]:
            by_window[row["_wi"]].append(row)
    for row in rows:
        if row["clock"]:
            continue
        near = sorted(by_window.get(row["_wi"], []), key=lambda r: abs(r["_second"] - row["_second"]))
        clock = near[0]["clock"] if near else windows[row["_wi"]]["end"]
        row["clock"] = f"~{clock}" if clock else ""

    # play-by-play lines no caption covers — unless they only restate, in other words, the play
    # type of a captioned play by the same player at the same moment
    typed = {(r["player"].lower(), str(r["period"]), r["clock"]) for r in rows if r["playtype"]}
    stats = {r["action"].lower() for r in rows}
    # placed where its window lists it: just before the next line a caption was matched to
    anchors = defaultdict(list)
    for held in instances.values():
        for inst in held:
            if "second" in inst:
                anchors[inst["wi"]].append((inst["pos"], inst["second"]))
    for held in instances.values():
        for inst in held:
            p = inst["parsed"]
            if inst["used"] or not p:
                continue
            if (p["action"].lower() not in stats
                    and not (p["score"] or p["area"] or p["note"] or p["assist"])
                    and (p["player"].lower(), str(p["period"]), p["clock"]) in typed):
                continue
            row = {c: "" for c in COLUMNS}
            row.update({"period": p["period"], "clock": p["clock"], "team": p["team"],
                        "player": p["player"], "action": p["action"], "assist": p["assist"],
                        "area": p["area"], "note": p["note"]})
            marks = sorted(anchors.get(inst["wi"], []))
            after = [sec for pos, sec in marks if pos > inst["pos"]]
            before = [sec for pos, sec in marks if pos < inst["pos"]]
            row["_second"] = (after[0] - 0.001 if after else before[-1] + 0.001 if before
                              else windows[inst["wi"]]["vstart"])
            row["_wi"], row["_pos"], row["_score"] = inst["wi"], inst["pos"], p["score"]
            rows.append(row)

    for row in rows:
        row["_left"] = _secs(row["clock"])
    rows.sort(key=lambda r: (int(r["period"] or 0), -(r["_left"] if r["_left"] is not None else 1e9),
                             r["_second"], r["_wi"], r["_pos"]))

    # fold each "assisted by" into the made shot it belongs to
    def made(r: dict[str, Any]) -> bool:
        a = r["action"]
        return bool(MADE_RE.match(a)) or a.lower().startswith("and one")
    for i, row in enumerate(rows):
        if row["action"] != "assisted by" or not row["assist"]:
            continue
        best = None
        for j in sorted(range(max(0, i - 8), min(len(rows), i + 9)), key=lambda j: abs(j - i)):
            r = rows[j]
            if (made(r) and not r["assist"] and r["player"] == row["player"]
                    and r["period"] == row["period"] and r["clock"].lstrip("~") == row["clock"].lstrip("~")):
                best = r
                break
        if best is not None:
            best["assist"] = row["assist"]
            row["_drop"] = True
    rows = [r for r in rows if not r.get("_drop")]

    # running score, and what each play scored
    def side(name: str) -> str | None:
        if name == team1 or name.lower() == team1.lower():
            return "1"
        if name == team2 or name.lower() == team2.lower():
            return "2"
        return None

    def seen(row: dict[str, Any]) -> dict[str, int]:
        out: dict[str, int] = {}
        for name, value in (row["_score"] or {}).items():
            s = side(str(name))
            if s is not None and isinstance(value, (int, float)) and not isinstance(value, bool):
                out[s] = max(out.get(s, 0), int(value))
        return out

    for row in rows:
        row["pts"] = str(play_points(row["action"]))

    # The score a source line carries is the score once its moment is over, so a line listed
    # before the basket it belongs to ("Error leading to goal", the foul on an and-one) already
    # shows the points. Within one moment (same period and clock) that has a scoring play, the
    # score moves only on the scoring plays, by their points, up to what the moment's lines say.
    current = {"1": 0, "2": 0}
    i = 0
    while i < len(rows):
        moment = (rows[i]["period"], rows[i]["clock"].lstrip("~"))
        j = i
        while j < len(rows) and (rows[j]["period"], rows[j]["clock"].lstrip("~")) == moment:
            j += 1
        group = rows[i:j]
        scoring = [r for r in group if int(r["pts"]) and side(r["team"])]
        if not scoring:
            for row in group:
                for s, v in seen(row).items():
                    current[s] = max(current[s], v)
                row["score1"], row["score2"] = str(current["1"]), str(current["2"])
        else:
            target = dict(current)
            for row in group:
                for s, v in seen(row).items():
                    target[s] = max(target[s], v)
            last: dict[str, int] = {}
            for k, row in enumerate(group):
                s = side(row["team"]) if int(row["pts"]) else None
                if s:
                    current[s] = min(target[s], current[s] + int(row["pts"]))
                    last[s] = k
                row["score1"], row["score2"] = str(current["1"]), str(current["2"])
            # points the lines record that no scoring play here accounts for: from the last
            # scoring play of that side (or of the moment) on
            for s in ("1", "2"):
                if current[s] < target[s]:
                    current[s] = target[s]
                    for row in group[last.get(s, max(last.values())):]:
                        row[f"score{s}"] = str(target[s])
        i = j

    season, stype, date = info.get("season", ""), info.get("season_type", ""), info.get("date", "")
    gid = str(info.get("game_id", ""))
    for row in rows:
        row["gsec"] = _gsec(int(row["period"] or 0), row["_left"])
        row.update({"season": season, "stype": stype, "date": date, "game_id": gid,
                    "team1": team1, "team2": team2})
        row["period"] = str(row["period"])
    return rows


def _line(row: dict[str, Any]) -> str:
    return "\t".join(_clean(row.get(c, "")) for c in COLUMNS) + "\n"


def _place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


# ── what each play means ──────────────────────────────────────────────────────

THREE_RE = re.compile(r"\b3\s*PT\b", re.I)
#: How the next possession began, from the event that ended the one before it.
AFTER = {"score": "after_score", "miss": "after_miss", "turnover": "after_turnover"}
#: How a possession ended, read off how the next one in the period began.
ENDED = {"after_score": "score", "after_miss": "missed_shot", "after_turnover": "turnover",
         "after_steal": "steal"}


def play_points(action: str) -> int:
    """Points a play scored, from its action: a made 2 or 3, a made free throw, or an and-one's
    basket (3 when written as a 3-pointer, else 2; its bonus free throw is a row of its own)."""
    shot = MADE_RE.match(action or "")
    if shot:
        return int(shot.group(1))
    a = (action or "").strip().lower()
    if a == "free throw made":
        return 1
    if a.startswith("and one"):
        return 3 if THREE_RE.search(action) else 2
    return 0


def play_kind(action: str) -> str:
    """The event class of a play, from the words its action is written in."""
    a = (action or "").strip().lower()
    if a == "assisted by":
        return "assist"
    if MADE_RE.match(a) or re.match(r"^\d\s*pt missed", a) or a.startswith("and one"):
        return "fg"
    if "free throw" in a:
        return "ft"
    for word in ("rebound", "turnover", "steal", "foul", "error", "block"):
        if word in a:
            return word
    return "other"


def play_semantics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Box-score flags, rebound type, turnovers and possessions for one game's rows (in game order,
    each already carrying seq, team, opponent, period, gsec and pts). Adds the SEMANTIC_COLUMNS to
    each row and returns one dict per possession."""
    def num(v: Any) -> int:
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0

    for r in rows:
        kind = play_kind(r.get("action", ""))
        made = kind in ("fg", "ft") and ("made" in r["action"].lower()
                                         or r["action"].lower().startswith("and one"))
        r.update(kind=kind, fga=int(kind == "fg"), fgm=int(kind == "fg" and made),
                 three=int(kind == "fg" and (bool(THREE_RE.search(r["action"]))
                                             or (made and num(r.get("pts")) == 3))),
                 fta=int(kind == "ft"), ftm=int(kind == "ft" and made),
                 tov=0, tov_team="", reb="", poss=0, offense="", poss_start="", chance=0)

    # a team's turnovers: its own turnover rows, and the opponent's steals that no turnover row of
    # its own already records (a steal and a turnover a few seconds and rows apart are one event)
    paired: set[int] = set()
    for i, r in enumerate(rows):
        if r["kind"] != "turnover" or not r.get("team"):
            continue
        r["tov"], r["tov_team"] = 1, r["team"]
        for j in range(max(0, i - 2), min(len(rows), i + 3)):
            o = rows[j]
            if (j not in paired and o["kind"] == "steal" and o.get("team")
                    and o["team"] != r["team"] and o.get("period") == r.get("period")
                    and abs(num(o.get("gsec")) - num(r.get("gsec"))) <= 3):
                paired.add(j)
                r["_steal"] = j
                break
    for i, r in enumerate(rows):
        if r["kind"] == "steal" and r.get("team") and i not in paired:
            r["tov"], r["tov_team"] = 1, r.get("opponent") or ""

    # rebounds and possessions, walking the game in order
    possessions: list[dict[str, Any]] = []
    period, offense, pending, chance, last_miss = None, "", "period_start", 1, ""

    def start(how: str, team: str) -> None:
        nonlocal offense, chance, pending
        possessions.append({"period": period, "offense": team, "start": how, "rows": []})
        offense, chance, pending = team, 1, "other"

    for i, r in enumerate(rows):
        team, kind = r.get("team") or "", r["kind"]
        if r.get("period") != period:
            period, last_miss = r.get("period"), ""
            start("period_start", "")
            pending = "period_start"
        back = False                          # does this row close the trip before the current one?
        if kind == "rebound" and team:
            r["reb"] = "off" if last_miss and team == last_miss else ("def" if last_miss else "")
            if r["reb"] == "off" and team == offense:
                chance += 1
            elif not offense:
                possessions[-1]["offense"], offense = team, team
            elif team != offense:
                start("after_miss", team)
            last_miss = ""
        elif kind == "steal" and team:
            # the other team had the ball, even when none of its plays on that trip were recorded
            if not offense:
                possessions[-1]["offense"], offense = team, team
                possessions[-1]["start"] = "after_steal"
            else:
                start("after_steal", team)
        elif kind in ("fg", "ft", "turnover") and team:
            stolen = r.get("_steal")
            if (kind == "turnover" and stolen is not None and stolen < i and team != offense
                    and len(possessions) > 1 and possessions[-2]["offense"] == team):
                back = True                       # the steal was listed first; this is that trip's end
            elif not offense:
                possessions[-1]["offense"], offense = team, team
            elif team != offense:
                start(pending if pending != "period_start" else "other", team)
            elif kind == "fg" and pending == AFTER["score"]:
                start("other", team)              # scored, then shot again: the other team's trip
                                                  # in between left no rows
            if not back:
                if kind == "turnover":
                    pending = AFTER["turnover"]
                elif r["fgm"] or r["ftm"]:
                    pending = AFTER["score"]
                else:
                    pending, last_miss = AFTER["miss"], team
        target = possessions[-2] if back else possessions[-1]
        target["rows"].append(r)
        r["poss"] = len(possessions) - (1 if back else 0)
        r["chance"] = 1 if back else chance

    out = []
    for n, p in enumerate(possessions, start=1):
        for r in p["rows"]:
            r["offense"], r["poss_start"] = p["offense"], p["start"]
            if not p["offense"]:
                r["chance"] = 0
        if not p["rows"]:
            continue
        nxt = possessions[n] if n < len(possessions) else None
        end = ("period_end" if nxt is None or nxt["period"] != p["period"]
               else ENDED.get(nxt["start"], "other"))
        first, last = p["rows"][0], p["rows"][-1]
        off = p["offense"]
        mine = [r for r in p["rows"] if off and r.get("team") == off]
        defense = next((r.get("opponent") for r in mine if r.get("opponent")), "")
        out.append({
            "poss": n, "period": p["period"], "offense": off, "defense": defense,
            "start": p["start"], "end": end,
            "start_clock": first.get("clock", ""), "end_clock": last.get("clock", ""),
            "start_gsec": first.get("gsec", ""), "end_gsec": last.get("gsec", ""),
            "first_seq": first["seq"], "last_seq": last["seq"],
            "pts": sum(num(r.get("pts")) for r in mine),
            "opp_pts": sum(num(r.get("pts")) for r in p["rows"]
                           if r.get("team") and r.get("team") != off),
            "fga": sum(r["fga"] for r in mine), "fgm": sum(r["fgm"] for r in mine),
            "fg3a": sum(r["three"] for r in mine), "fg3m": sum(r["three"] * r["fgm"] for r in mine),
            "fta": sum(r["fta"] for r in mine), "ftm": sum(r["ftm"] for r in mine),
            "oreb": sum(1 for r in mine if r["reb"] == "off"),
            "tov": int(end in ("turnover", "steal")),
            "plays": len(p["rows"]),
        })
    for r in rows:
        r.pop("_steal", None)
    return out


TEAM_STATS = "game_stat_team.txt"
TEAM_LINE_RE = re.compile(r"^(.+?):\s*(\d+ [a-z].*)$")
#: The team box score's own words for a stat, and how the play rows add up to it.
BOX = {"points": lambda r: _int(r.get("pts")), "field goals made": lambda r: r["fgm"],
       "field goals attempted": lambda r: r["fga"], "three pointers made": lambda r: r["three"] * r["fgm"],
       "three pointers attempted": lambda r: r["three"], "free throws made": lambda r: r["ftm"],
       "free throws attempted": lambda r: r["fta"], "turnovers": None, "steals": lambda r: int(r["kind"] == "steal"),
       "rebounds": lambda r: int(r["kind"] == "rebound")}


def _int(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _check_box(rows: list[dict[str, Any]], path: Path, checks: dict[str, Counter]) -> None:
    """Add this game's per-team totals, summed from the rows, to `checks`: for each stat, whether
    they equal what the corpus's team box score says. A build diagnostic only."""
    try:
        text = path.read_text()
    except OSError:
        return
    told: dict[str, Counter] = defaultdict(Counter)
    for line in text.splitlines():
        m = TEAM_LINE_RE.match(line.strip())
        if not m:
            continue
        for part in m.group(2).split(","):
            n, _, stat = part.strip().partition(" ")
            if n.isdigit() and stat in BOX:
                told[m.group(1).strip()][stat] += int(n)
    for team, stats in told.items():
        mine = [r for r in rows if r.get("team") == team]
        for stat in BOX:
            if stat == "turnovers":
                got = sum(1 for r in rows if r["tov"] and r["tov_team"] == team)
            else:
                got = sum(BOX[stat](r) for r in mine)
            checks[stat]["team_games"] += 1
            checks[stat]["match"] += int(got == stats.get(stat, 0))


# ── the corpus's own box scores ───────────────────────────────────────────────

PLAYER_STATS = "game_stat_player.txt"
BOX_PERIOD_RE = re.compile(r"^##\s+\D*?(\d+)\s*$")
BOX_STAT_RE = re.compile(r"^(\d+)\s+([a-z][a-z ]*[a-z])$")
#: Columns every box table starts with; the stat columns follow, one per stat the box scores name.
BOX_KEYS = {"player_periods": ("season", "stype", "date", "game_id", "period", "team", "opponent",
                               "player"),
            "team_periods": ("season", "stype", "date", "game_id", "period", "team", "opponent"),
            "player_games": ("season", "stype", "date", "game_id", "team", "opponent", "player",
                             "won", "periods"),
            "team_games": ("season", "stype", "date", "game_id", "team", "opponent", "won",
                           "periods")}


def _stat_column(words: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", words.lower()).strip("_")


def _box_stats(text: str) -> dict[str, int] | None:
    """`31 points, 15 rebounds, 2 three pointers made` -> {points: 31, ...}; None unless every
    comma-separated part is a count followed by the stat's words."""
    out: dict[str, int] = {}
    for part in text.split(","):
        m = BOX_STAT_RE.match(part.strip())
        if not m:
            return None
        column = _stat_column(m.group(2))
        out[column] = out.get(column, 0) + int(m.group(1))
    return out or None


def parse_box(text: str, players: bool) -> list[tuple[int, str, str, dict[str, int]]]:
    """(period, team, player, stats) for each line of a box score: under `## Period N`, a team sheet
    has `Team: stats` lines; a player sheet has `### Team` blocks of `Player: stats` lines. A line
    outside a period, or (in a player sheet) outside a team block, is not a stat line."""
    out = []
    period, team = None, None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("###"):
            team = s.lstrip("#").strip() if period is not None else None
            continue
        if s.startswith("#"):
            m = BOX_PERIOD_RE.match(s)
            period, team = (int(m.group(1)) if m else None), None
            continue
        if not s:
            team = None
            continue
        if period is None or ":" not in s or (players and not team):
            continue
        name, _, rest = s.partition(":")
        stats = _box_stats(rest)
        if stats is None:
            continue
        if players:
            out.append((period, team, name.strip(), stats))
        else:
            out.append((period, name.strip(), "", stats))
    return out


def _load_box(db: sqlite3.Connection, games: list[tuple[str, str, Any, dict[str, Any]]],
              notes: dict[str, Any]) -> None:
    """The corpus's per-period player and team box scores as four tables: player_periods and
    team_periods line for line, player_games and team_games summed over a game's periods. The stat
    columns are whatever stats the box scores name, in the order they first appear."""
    stats: dict[str, None] = {}
    parsed = []
    unread = 0
    for date, gid, game, info in games:
        docs = Path(game.files["game_info"]).parent
        sheets = {}
        for players, key, name in ((True, "game_stat_player", PLAYER_STATS),
                                   (False, "game_stat_team", TEAM_STATS)):
            path = game.files.get(key) or docs / name
            try:
                sheets[players] = parse_box(Path(path).read_text(encoding="utf-8"), players)
            except (OSError, UnicodeDecodeError):
                sheets[players] = []
                unread += 1
            for *_, line in sheets[players]:
                stats.update(dict.fromkeys(line))
        parsed.append((gid, info, sheets))
    keys = {c for k in BOX_KEYS.values() for c in k}
    columns = tuple(c for c in stats if c not in keys and not c.startswith("opp_"))

    def create(table: str, extra: tuple[str, ...] = ()) -> str:
        cols = BOX_KEYS[table] + columns + extra
        numeric = set(columns) | set(extra) | INT_COLUMNS | {"won"}
        types = ", ".join(f"{c} {'INTEGER' if c in numeric else 'TEXT'}" for c in cols)
        db.execute(f"CREATE TABLE {table} ({types})")
        return f"INSERT INTO {table} VALUES ({','.join('?' * len(cols))})"

    opp = tuple(f"opp_{c}" for c in columns)
    insert_pp, insert_tp = create("player_periods"), create("team_periods", opp)
    insert_pg, insert_tg = create("player_games"), create("team_games", opp)
    agree = Counter()
    for gid, info, sheets in parsed:
        head = (str(info.get("season", "")), info.get("season_type", ""), info.get("date", ""), gid)
        named = [t for t in (info.get("team1", ""), info.get("team2", "")) if t]
        seen = list(dict.fromkeys([t for _, t, _, _ in sheets[False]] + [t for _, t, _, _ in sheets[True]]))
        sides = list(dict.fromkeys(named + seen))

        def other(team: str) -> str:
            rest = [t for t in (named if team in named else sides) if t != team]
            return rest[0] if rest else ""
        try:
            winner = (info["team1"] if int(info["team1_score"]) > int(info["team2_score"])
                      else info["team2"])
        except (KeyError, TypeError, ValueError):
            winner = ""
        team_lines = {(p, t): s for p, t, _, s in sheets[False]}
        player_total: dict[tuple[str, str], Counter] = {}
        lines_of: Counter = Counter()
        for period, team, player, line in sheets[True]:
            db.execute(insert_pp, [*head, period, team, other(team), player,
                                   *(line.get(c, 0) for c in columns)])
            player_total.setdefault((team, player), Counter()).update(line)
            lines_of[(team, player)] += 1
        for (team, player), total in player_total.items():
            db.execute(insert_pg, [*head, team, other(team), player,
                                   int(team == winner) if winner else None,
                                   lines_of[(team, player)],
                                   *(total.get(c, 0) for c in columns)])
        team_total: dict[str, Counter] = {}
        periods_of: Counter = Counter()
        for (period, team), line in team_lines.items():
            against = team_lines.get((period, other(team)), {})
            db.execute(insert_tp, [*head, period, team, other(team),
                                   *(line.get(c, 0) for c in columns),
                                   *(against.get(c, 0) for c in columns)])
            team_total.setdefault(team, Counter()).update(line)
            periods_of[team] += 1
        for team, total in team_total.items():
            against = team_total.get(other(team), Counter())
            db.execute(insert_tg, [*head, team, other(team),
                                   int(team == winner) if winner else None, periods_of[team],
                                   *(total.get(c, 0) for c in columns),
                                   *(against.get(c, 0) for c in columns)])
            final = {info.get("team1"): info.get("team1_score"),
                     info.get("team2"): info.get("team2_score")}.get(team)
            agree["team_games"] += 1
            agree["points_equal_final_score"] += int(str(total.get("points", "")) == str(final))
    for statement in ("CREATE INDEX player_games_player ON player_games(player, season)",
                      "CREATE INDEX player_games_game ON player_games(game_id)",
                      "CREATE INDEX player_periods_game ON player_periods(game_id, period)",
                      "CREATE INDEX player_periods_player ON player_periods(player)",
                      "CREATE INDEX team_games_team ON team_games(team, season)",
                      "CREATE INDEX team_games_game ON team_games(game_id)",
                      "CREATE INDEX team_periods_game ON team_periods(game_id, period)"):
        db.execute(statement)
    db.commit()
    notes["box_stat_columns"] = list(columns)
    notes["box_unread_sheets"] = unread
    # in how many team-games the box score's points add up to the game's final score
    notes["box_points_agreement"] = f"{agree['points_equal_final_score']}/{agree['team_games']}"


# ── the database ──────────────────────────────────────────────────────────────

def _db_value(column: str, value: Any) -> Any:
    if column in REAL_COLUMNS:
        try:
            return float(str(value).strip())
        except (TypeError, ValueError):
            return None
    if column in INT_COLUMNS:
        try:
            return int(str(value).strip())
        except (TypeError, ValueError):
            return None
    value = _clean(value)
    return value if value != "" else None


def _create_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(str(path))
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    def table(name: str, columns: Iterable[str]) -> None:
        cols = ", ".join(f"{c} {'INTEGER' if c in INT_COLUMNS else 'REAL' if c in REAL_COLUMNS else 'TEXT'}"
                         for c in columns)
        db.execute(f"CREATE TABLE {name} ({cols})")
    table("plays", DB_PLAY_COLUMNS)
    table("games", DB_GAME_COLUMNS)
    table("players", DB_ENTITY_COLUMNS)
    table("teams", DB_ENTITY_COLUMNS)
    table("possessions", DB_POSS_COLUMNS)
    return db


def _insert_plays(db: sqlite3.Connection, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One game's rows, numbered in game order, with the score seen from the acting team and what
    each play means in box-score terms; and the game's possessions. Returns the database rows."""
    full = []
    for seq, row in enumerate(rows, start=1):
        team, team1, team2 = row.get("team", ""), row.get("team1", ""), row.get("team2", "")
        extra: dict[str, Any] = {"seq": seq, "opponent": "", "team_score": "", "opp_score": ""}
        if team and team.lower() == str(team1).lower():
            extra.update(opponent=team2, team_score=row["score1"], opp_score=row["score2"])
        elif team and team.lower() == str(team2).lower():
            extra.update(opponent=team1, team_score=row["score2"], opp_score=row["score1"])
        full.append({**row, **extra})
    game_state(full)
    possessions = play_semantics(full)
    db.executemany(f"INSERT INTO plays VALUES ({','.join('?' * len(DB_PLAY_COLUMNS))})",
                   [[_db_value(c, r.get(c, "")) for c in DB_PLAY_COLUMNS] for r in full])
    if full:
        first = full[0]
        db.executemany(f"INSERT INTO possessions VALUES ({','.join('?' * len(DB_POSS_COLUMNS))})",
                       [[_db_value(c, p[c] if c in p else first.get(c, "")) for c in DB_POSS_COLUMNS]
                        for p in possessions])
    return full


# ── the state of the game around each play ──────────────────────────────────────

def _score_int(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def game_state(rows: list[dict[str, Any]]) -> None:
    """Add the STATE_COLUMNS to one game's rows (in game order, each carrying team, team1/team2,
    score1/score2 after the play, pts and `_left`): the clock in seconds; the acting team's margin
    before and after the play; go_ahead on a scoring play that took the acting team from tied or
    behind to ahead; and ahead_for_good on the play after which the eventual winner led for the
    rest of the game."""
    before = (0, 0)
    for r in rows:
        after = (_score_int(r.get("score1")), _score_int(r.get("score2")))
        left = r.get("_left")
        r["secs_left"] = "" if left is None else round(float(left), 1)
        team, team1, team2 = (r.get("team") or "").lower(), str(r.get("team1", "")).lower(), \
            str(r.get("team2", "")).lower()
        sign = 1 if team and team == team1 else -1 if team and team == team2 else 0
        if sign:
            r["margin_before"] = sign * (before[0] - before[1])
            r["margin_after"] = sign * (after[0] - after[1])
            r["go_ahead"] = int(_score_int(r.get("pts")) > 0 and r["margin_before"] <= 0
                                < r["margin_after"])
        else:
            r["margin_before"] = r["margin_after"] = r["go_ahead"] = ""
        r["ahead_for_good"] = 0
        before = after
    if not rows:
        return
    margins = [_score_int(r.get("score1")) - _score_int(r.get("score2")) for r in rows]
    winner = (margins[-1] > 0) - (margins[-1] < 0)
    if not winner:
        return
    # the first play after the last moment the eventual winner was not ahead
    last_not_ahead = max((i for i, m in enumerate(margins) if winner * m <= 0), default=-1)
    if last_not_ahead + 1 < len(rows):
        rows[last_not_ahead + 1]["ahead_for_good"] = 1


def lead_summary(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Lead changes, ties and each side's largest lead over one game's rows (team1's view)."""
    changes = ties = top1 = top2 = 0
    leader, previous = 0, 0
    for r in rows:
        m = _score_int(r.get("score1")) - _score_int(r.get("score2"))
        top1, top2 = max(top1, m), max(top2, -m)
        now = (m > 0) - (m < 0)
        if now and leader and now != leader:
            changes += 1
        if now:
            leader = now
        if not now and previous:
            ties += 1
        previous = now
    return {"lead_changes": changes, "times_tied": ties, "team1_max_lead": top1,
            "team2_max_lead": top2}


def _check_score(rows: list[dict[str, Any]], info: dict[str, Any], checks: Counter) -> None:
    """Add to `checks` whether this game's play rows end on its final score, how many rows change
    the score without having scored, and whether a play is marked ahead for good. A build
    diagnostic only."""
    if not rows:
        return
    checks["games"] += 1
    last = rows[-1]
    if (str(last["score1"]), str(last["score2"])) == (str(info.get("team1_score", "")),
                                                      str(info.get("team2_score", ""))):
        checks["final_score_match"] += 1
    if any(r.get("ahead_for_good") for r in rows):
        checks["ahead_for_good_marked"] += 1
    before = (0, 0)
    for r in rows:
        now = (_score_int(r["score1"]), _score_int(r["score2"]))
        if now != before and not _score_int(r["pts"]):
            checks["score_moved_without_points"] += 1
        elif _score_int(r["pts"]) and sum(now) - sum(before) != _score_int(r["pts"]):
            checks["points_not_score_change"] += 1
        before = now


def _fill_from_notes(db: sqlite3.Connection) -> int:
    """Plays no caption covered carry their shot details only as a note (`Jumper, Right Hand,
    Uncontested`). Each note word that is a value some captioned play has in finish, move,
    playtype, drive, hand or contest is copied into that column. A row whose whole action is a play
    type is marked kind 'playtype', and lends it to the same player's shot at the same moment."""
    columns = ("finish", "move", "playtype", "drive", "hand", "contest")
    known: dict[str, tuple[str, str]] = {}
    for column in columns:
        for (value,) in db.execute(f"SELECT DISTINCT {column} FROM plays "
                                   f"WHERE {column} IS NOT NULL AND note IS NULL"):
            known.setdefault(_word(value), (column, value))
    filled = 0
    updates = []
    for rowid, note, *have in db.execute(
            f"SELECT rowid, note, {', '.join(columns)} FROM plays WHERE note IS NOT NULL"):
        current = dict(zip(columns, have))
        change = {}
        for word in note.split(","):
            hit = known.get(_word(word))
            if hit and current.get(hit[0]) is None and hit[0] not in change:
                change[hit[0]] = hit[1]
        if change:
            updates.append((rowid, change))
    for rowid, change in updates:
        db.execute(f"UPDATE plays SET {', '.join(f'{c} = ?' for c in change)} WHERE rowid = ?",
                   [*change.values(), rowid])
        filled += 1
    db.execute("UPDATE plays SET kind = 'playtype' WHERE kind = 'other' AND action IN "
               "(SELECT DISTINCT playtype FROM plays WHERE playtype IS NOT NULL)")
    db.execute("CREATE INDEX plays_moment ON plays(game_id, period, clock, player)")
    db.execute("UPDATE plays SET playtype = (SELECT t.action FROM plays t WHERE "
               "t.game_id = plays.game_id AND t.period = plays.period AND t.clock = plays.clock "
               "AND t.player = plays.player AND t.kind = 'playtype' LIMIT 1) "
               "WHERE kind = 'fg' AND playtype IS NULL AND EXISTS (SELECT 1 FROM plays t WHERE "
               "t.game_id = plays.game_id AND t.period = plays.period AND t.clock = plays.clock "
               "AND t.player = plays.player AND t.kind = 'playtype')")
    db.commit()
    return filled


def _word(text: Any) -> str:
    word = str(text).strip().lower()
    return word[:-5].strip() if word.endswith(" hand") else word


def _finish_db(db: sqlite3.Connection) -> None:
    for statement in (
            "CREATE INDEX plays_kind ON plays(kind, season)",
            "CREATE INDEX plays_offense ON plays(game_id, poss)",
            "CREATE INDEX poss_game ON possessions(game_id, poss)",
            "CREATE INDEX poss_offense ON possessions(offense, season)",
            "CREATE INDEX plays_game ON plays(game_id, seq)",
            "CREATE INDEX plays_player ON plays(player)",
            "CREATE INDEX plays_team ON plays(team, season)",
            "CREATE INDEX plays_assist ON plays(assist)",
            "CREATE INDEX plays_date ON plays(date)",
            "CREATE INDEX plays_lead ON plays(ahead_for_good, go_ahead)",
            "CREATE UNIQUE INDEX games_id ON games(game_id)",
            "CREATE INDEX games_date ON games(date)",
            "CREATE INDEX players_name ON players(name)"):
        db.execute(statement)
    db.commit()
    db.execute("ANALYZE")
    db.commit()
    db.close()


def db_schema(path: Path) -> str:
    """`table(column TYPE, ...)` for every table in the database, read from the database itself."""
    db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        out = []
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                  "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"):
            cols = db.execute(f"PRAGMA table_info({name})").fetchall()
            count = db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            out.append(f"{name} ({count:,} rows): " + ", ".join(f"{c[1]} {c[2]}" for c in cols))
        return "\n".join(out)
    finally:
        db.close()


#: SQLite authorizer action codes for ATTACH and DETACH, which would reach files outside the corpus.
_SQLITE_ATTACH, _SQLITE_DETACH = 24, 25


# ── grounding the query's vocabulary in the database ─────────────────────────────
#
# The parent's agent learned the database's vocabulary by trial and error. Over 300 questions it
# wrote stype = 'playoffs' 55 times in 36 questions (the value is 'post-season'), each time read
# "(0 rows)", and spent turns asking whether the teams existed, whether the season existed, before
# listing the column's values; one question spent ten turns there before its first real query. It
# filtered teams.team, which is always empty; compared assist != '' where empty cells are NULL;
# named fta on player_games, whose column is free_throws_attempted (47 "no such column" errors). A
# misspelt value inside an IN list does worse than cost a turn: the query still returns rows, and
# the missing category is silently left out of a count.
#
# So the database states its own vocabulary. The schema in the tool's description lists the values
# of every column that has only a few; and every reply checks each quoted value the query compares a
# column with against the values that column holds, naming those that match no row with the
# closest values that do. An unknown column is answered with the closest column names. Everything
# named comes from the database at query time.

#: A column with more distinct values than this is not checked (free text, clocks).
MAX_CHECKED_VALUES = 20_000
#: Seconds reading one column's values may take; past it that column goes unchecked.
VALUES_SECONDS = 6.0
#: Seconds all the checks of one reply may take together.
CHECK_SECONDS = 12.0
#: A column with at most this many distinct values has them listed (schema, and a missed value).
LISTED_VALUES = 12
#: The table whose columns the schema does not enumerate: its size makes that a slow scan per
#: column, and its descriptive columns' values are already listed, with counts, in the README.
UNLISTED_TABLES = ("plays",)

_SQL_STRING = r"'(?:[^']|'')*'"
_COMPARE_RE = re.compile(
    r"(?<![\w.'])(?:([A-Za-z_]\w*)\.)?([A-Za-z_]\w*)\s*"
    r"(==|=|!=|<>|NOT\s+IN\b|IN\b|NOT\s+LIKE\b|LIKE\b)\s*"
    rf"(\(\s*{_SQL_STRING}(?:\s*,\s*{_SQL_STRING})*\s*\)|{_SQL_STRING})",
    re.I)
_TABLE_RE = re.compile(r"\b(?:FROM|JOIN)\s+([A-Za-z_]\w*)(?:\s+(?:AS\s+)?([A-Za-z_]\w*))?", re.I)
_SQL_WORDS = {"WHERE", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "CROSS", "NATURAL", "ON",
              "USING", "GROUP", "ORDER", "LIMIT", "HAVING", "WINDOW", "UNION", "EXCEPT",
              "INTERSECT", "AS", "AND", "OR", "NOT", "SELECT", "FROM", "WITH", "OFFSET", "FULL"}
_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)

_SCHEMAS: dict[str, dict[str, dict[str, str]]] = {}
_VALUES: dict[tuple[str, str, str], dict[Any, int] | None] = {}


def _read_only(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, check_same_thread=False)
    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_DENY
                      if action in (_SQLITE_ATTACH, _SQLITE_DETACH) else sqlite3.SQLITE_OK)
    return db


def _tables(path: Path) -> dict[str, dict[str, str]]:
    """{table: {column: declared type}} for every table, read once per database."""
    key = str(path)
    if key not in _SCHEMAS:
        db = _read_only(path)
        try:
            names = [n for (n,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                               "AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
            _SCHEMAS[key] = {n: {c[1]: str(c[2]).upper() for c in
                                 db.execute(f"PRAGMA table_info({n})").fetchall()}
                             for n in names}
        finally:
            db.close()
    return _SCHEMAS[key]


def _column_values(db: sqlite3.Connection, path: Path, table: str,
                   column: str) -> dict[Any, int] | None:
    """{value: rows} for one column (NULL as None), or None when it has too many values or takes
    too long to read. Read once per database and column."""
    key = (str(path), table, column)
    if key not in _VALUES:
        deadline = time.monotonic() + VALUES_SECONDS
        db.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20_000)
        try:
            rows = db.execute(f'SELECT "{column}", COUNT(*) FROM "{table}" GROUP BY 1 '
                              f'LIMIT {MAX_CHECKED_VALUES + 1}').fetchall()
            _VALUES[key] = dict(rows) if len(rows) <= MAX_CHECKED_VALUES else None
        except sqlite3.DatabaseError:
            _VALUES[key] = None
        finally:
            db.set_progress_handler(None, 0)
    return _VALUES[key]


def annotated_schema(path: Path) -> str:
    """`table (N rows): column TYPE, ...` for every table, as `db_schema` gives it, with each text
    column of few values followed by those values in braces, and a column with no value at all
    marked as always empty."""
    tables = _tables(path)
    db = _read_only(path)
    try:
        out = []
        for name, columns in tables.items():
            count = db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            parts = []
            for column, kind in columns.items():
                text = f"{column} {kind}"
                if kind == "TEXT" and name not in UNLISTED_TABLES:
                    values = _column_values(db, path, name, column)
                    if values is not None:
                        present = [v for v in values if v is not None and v != ""]
                        if not present:
                            text += " {always empty}"
                        elif len(present) <= LISTED_VALUES:
                            ranked = sorted(present, key=lambda v: -values[v])
                            text += " {" + " | ".join(str(v) for v in ranked) + "}"
                parts.append(text)
            out.append(f"{name} ({count:,} rows): " + ", ".join(parts))
        return "\n".join(out)
    finally:
        db.close()


def _unquote(literal: str) -> str:
    return literal[1:-1].replace("''", "'")


def _like_regex(pattern: str) -> re.Pattern:
    body = "".join(".*" if ch == "%" else "." if ch == "_" else re.escape(ch) for ch in pattern)
    return re.compile(f"^{body}$", re.I | re.S)


def _closest(wanted: str, values: dict[Any, int]) -> list[str]:
    """The values nearest `wanted`: all of them when there are few, otherwise case-insensitive
    equals, then values containing it, then spelling neighbours — most frequent first."""
    present = [v for v in values if isinstance(v, str) and v != ""]
    by_count = sorted(present, key=lambda v: -values[v])
    if len(present) <= LISTED_VALUES:
        return by_count
    core = wanted.strip("%_ ").lower()
    if not core:
        return []
    lowered: dict[str, list[str]] = defaultdict(list)
    for v in by_count:
        lowered[v.lower()].append(v)
    picks: list[str] = list(lowered.get(core, []))
    picks += [v for v in by_count if core in v.lower()][:6]
    for near in difflib.get_close_matches(core, list(lowered), n=6, cutoff=0.6):
        picks += lowered[near]
    words = [w for w in re.split(r"[\s%_\-.,']+", core) if len(w) >= 4]
    if len(picks) < 3 and words:
        picks += [v for v in by_count if any(w in v.lower() for w in words)][:6]
    seen, out = set(), []
    for v in picks:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out[:6]


def _show(values: dict[Any, int], picks: list[str]) -> str:
    return ", ".join(f"'{v}' ({values[v]:,})" for v in picks)


def literal_notes(path: Path, query: str) -> list[str]:
    """One line per quoted value the query compares a text column with that no row of that column
    holds — with the column's values when it has few, or the closest that exist."""
    text = _COMMENT_RE.sub(" ", query)
    tables = _tables(path)
    aliases: dict[str, str] = {}
    for table, alias in _TABLE_RE.findall(text):
        if table in tables:
            aliases[table] = table
            if alias and alias.upper() not in _SQL_WORDS:
                aliases[alias] = table
    named = set(aliases.values())
    db = _read_only(path)
    deadline = time.monotonic() + CHECK_SECONDS
    notes: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    try:
        for qualifier, column, op, rhs in (m.groups() for m in _COMPARE_RE.finditer(text)):
            if time.monotonic() > deadline:
                break
            op = " ".join(op.upper().split())
            if qualifier and aliases.get(qualifier) and column in tables[aliases[qualifier]]:
                owners = [aliases[qualifier]]
            else:
                owners = [t for t in tables if column in tables[t]]
                owners = [t for t in owners if t in named] or owners
            owners = [t for t in owners if tables[t][column] == "TEXT"]
            if not owners or op == "NOT LIKE":
                continue
            values: dict[Any, int] = {}
            for table in owners:
                got = _column_values(db, path, table, column)
                if got is None:
                    values = {}
                    break
                for v, n in got.items():
                    values[v] = values.get(v, 0) + n
            if not values:
                continue
            where = "/".join(f"{t}.{column}" for t in owners)
            for wanted in (_unquote(s) for s in re.findall(_SQL_STRING, rhs)):
                if (column, op, wanted) in seen:
                    continue
                seen.add((column, op, wanted))
                if op == "LIKE":
                    pattern = _like_regex(wanted)
                    if any(isinstance(v, str) and pattern.match(v) for v in values):
                        continue
                elif wanted in values:
                    continue
                if wanted == "":
                    if op in ("=", "==", "IN") and None in values:
                        notes.append(f"- {where} = '': empty cells here are NULL, not '' - use "
                                     f"{column} IS NULL (or IS NOT NULL).")
                    continue
                picks = _closest(wanted, values)
                hint = (f"its values: {_show(values, picks)}" if len(
                    [v for v in values if isinstance(v, str) and v]) <= LISTED_VALUES
                        else f"closest values: {_show(values, picks)}" if picks
                        else "no similar value either")
                asked = f"LIKE '{wanted}'" if op == "LIKE" else f"'{wanted}'"
                notes.append(f"- {where}: no value is {asked} - {hint}")
    finally:
        db.close()
    return notes


def _initials(column: str) -> str:
    return "".join(part[0] for part in column.split("_") if part)


def column_hint(path: Path, query: str, error: str) -> str:
    """For a "no such column" or "ambiguous column" error, where that name is a column and which
    columns are spelt nearest it."""
    match = re.search(r"(no such column|ambiguous column name):\s*([\w.]+)", error)
    if not match:
        return ""
    try:
        tables = _tables(path)
    except Exception:                                       # noqa: BLE001
        return ""
    name = match.group(2).split(".")[-1]
    lowered = name.lower()
    having = [t for t in tables if name in tables[t]]
    lines = []
    if having:
        lines.append(f"'{name}' is a column of {', '.join(having)}"
                     + (" - qualify it with its table or alias." if match.group(1).startswith("amb")
                        else " - check which table its alias or the FROM names."))
    if match.group(1).startswith("no such"):
        near = []
        for table, columns in tables.items():
            for column in columns:
                c = column.lower()
                if c == lowered:
                    continue
                if (_initials(c) == lowered or lowered in c.split("_") or
                        (len(lowered) >= 4 and lowered in c) or
                        difflib.SequenceMatcher(None, lowered, c).ratio() >= 0.75):
                    near.append(f"{table}.{column}")
        if near:
            lines.append("Closest columns: " + ", ".join(near[:10]) + ".")
    return ("\n" + "\n".join(lines)) if lines else ""


class SqlTool(Tool):
    """One read-only SQL statement against the play-by-play database the build wrote."""

    name = "sql"
    description = (
        "Run one read-only SQLite query (SELECT or WITH ... SELECT) against the play-by-play "
        "database built from this corpus. Use it for anything that counts, sums, ranks, filters "
        "across many games, or looks at the play before/after another (window functions such as "
        "LAG, LEAD, ROW_NUMBER, SUM() OVER are supported). Text comparisons with = are "
        "case-sensitive; LIKE is not. Results come back tab-separated with a header line; put "
        "ORDER BY and LIMIT on queries that may return many rows. Each reply also checks the "
        "quoted values your query compares columns with (=, IN, LIKE, != ...) against the values "
        "those columns actually hold, and names any that match no row, with the closest values "
        "that exist; an unknown column name comes back with the closest column names. In the "
        "schema below, a column with few values lists them in {braces}."
    )
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "One SQL statement, e.g. \"SELECT player, SUM(pts) AS p FROM plays WHERE "
                        "game_id='12345' GROUP BY player ORDER BY p DESC\". No semicolon-"
                        "separated second statement; nothing can be written."},
    ]

    TIMEOUT_SECONDS = 30
    MAX_OUTPUT_CHARS = 20_000

    def _path(self) -> Path:
        root = self.backend.corpus_root
        if root is None:
            raise ToolError("no corpus root is attached — attach() has not run, or it failed")
        return Path(root) / DB

    def _description(self) -> str:
        text = type(self).description
        try:
            path = self._path()
            if path.is_file():
                text += "\n\nTables:\n" + annotated_schema(path) + "\n" + DB_NOTES
        except Exception:                                   # noqa: BLE001
            pass
        return text

    def run(self, query: str = "", **_: Any) -> Any:
        query = (query or "").strip().rstrip(";").strip()
        if not query:
            raise ToolError("give a query to run")
        path = self._path()
        if not path.is_file():
            raise ToolError(f"this build has no {DB}")
        db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True,
                             check_same_thread=False)
        try:
            db.set_authorizer(lambda action, *_: sqlite3.SQLITE_DENY
                              if action in (_SQLITE_ATTACH, _SQLITE_DETACH) else sqlite3.SQLITE_OK)
            limit_s = self.settings.get("timeout", self.TIMEOUT_SECONDS)
            deadline = time.monotonic() + limit_s
            db.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20_000)
            try:
                cursor = db.execute(query)
                header = [d[0] for d in (cursor.description or [])]
                rows = cursor.fetchall()
            except sqlite3.OperationalError as failure:
                if "interrupt" in str(failure).lower():
                    raise ToolError(f"the query ran longer than {limit_s} s and was stopped — "
                                    f"filter earlier (by season, game_id, team or player) or "
                                    f"join on indexed columns")
                raise ToolError(f"SQL error: {failure}" + column_hint(path, query, str(failure)))
            except (sqlite3.DatabaseError, sqlite3.Warning, ValueError) as failure:
                raise ToolError(f"SQL error: {failure}")
        finally:
            db.close()
        if not header:
            return "(the statement returned nothing)"
        def cell(v: Any) -> str:
            if v is None:
                return ""
            if isinstance(v, float):
                return f"{v:.4f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))
            return str(v)
        cap = self.settings.get("max_output_chars", self.MAX_OUTPUT_CHARS)
        out, used, shown = ["\t".join(header)], len(header), 0
        for row in rows:
            line = "\t".join(cell(v) for v in row)
            if used + len(line) + 1 > cap:
                break
            out.append(line)
            used += len(line) + 1
            shown += 1
        if shown < len(rows):
            out.append(f"({len(rows):,} rows; only the first {shown:,} fit in the reply — "
                       f"aggregate, or add ORDER BY ... LIMIT)")
        else:
            out.append(f"({len(rows):,} rows)")
        try:
            notes = literal_notes(path, query)
        except Exception:                                   # noqa: BLE001 — a check, never fatal
            notes = []
        if notes:
            out += ["", "Values check — these quoted values match no row of the column they are "
                        "compared with, so that condition selects nothing (with != / NOT IN, it "
                        "excludes nothing):"] + notes + [
                    "(If a column named here is one your own query computes, ignore its line.)"]
        return "\n".join(out)


DB_NOTES = """\
Notes:
- plays: one row per play, deduplicated, in game order: seq is 1, 2, 3 ... within a game_id, so
  ORDER BY game_id, seq is the order things happened and LAG/LEAD OVER (PARTITION BY game_id ORDER BY
  seq) give the previous/next play. Several plays can share one clock time; seq still orders them.
- team is the team that made the play, opponent the other one. score1/score2 are team1's and team2's
  scores after the play; team_score/opp_score are the same scores from the acting team's side (empty
  when the row has no team). The score changes only on rows that scored (pts > 0), by their points,
  and carries forward on every other row: a foul or `Error leading to goal` listed just before the
  basket it belongs to still shows the score before that basket.
- period 1-4 are quarters, 5+ overtimes; clock is time left in the period as text (a leading ~ marks
  an estimate) and secs_left the same as a number of seconds; gsec is game seconds elapsed. Compare
  times with secs_left or gsec, never with clock: as text '10:31' <= '1:00'. "The final minute of
  the fourth quarter or overtime" is period >= 4 AND secs_left <= 60.
- assist: on a made shot, who assisted it. defender: the opponent guarding the shooter.
- Empty cells are NULL, never '': test them with IS NULL / IS NOT NULL.
- games: one row per game; winner/loser are team names; periods is the last period played (5+ means
  overtime). Season-level stats and game reports are files, read with the shell.

The state of the game around each play — read it from these columns instead of rebuilding it with
LAG over scores:
- margin_before / margin_after: the acting team's score minus its opponent's just before and just
  after the play (empty when the row has no team). Behind before and tied or ahead after:
  margin_before < 0 AND margin_after >= 0; a game-tying basket: margin_before < 0 AND
  margin_after = 0; from a team's side, a deficit of N is a margin of -N.
- go_ahead = 1 on a scoring play that took the acting team from tied or behind to ahead
  (margin_before <= 0 < margin_after).
- ahead_for_good = 1 on the one play of each game after which the eventual winner led for the rest
  of the game (the winner's go-ahead score it never gave back; its first score if it never trailed or
  was tied after 0-0). It may be a free throw: check kind / fgm if the question says basket.
- games also carries lead_changes, times_tied, team1_max_lead and team2_max_lead (each side's largest
  lead) and winner_max_deficit (the largest deficit the winner came back from) for the whole game.
  A stretch's largest lead or deficit: MAX/MIN of margin_after over its plays.

Box scores — the corpus's own official per-period box scores, loaded as tables. For any total a box
score holds (points, rebounds, assists, steals, turnovers, fouls, field goals / 2-pointers /
3-pointers / free throws made and attempted) of a player or team in a game, a quarter or a half,
read it here instead of adding up plays: these are the official numbers, and summing plays misses
and-ones, team rebounds and plays no caption covers.
- player_periods: one row per player per period in which he recorded any stat; player_games: the
  same summed over the game (periods = how many periods he has a line in). A player who played
  without recording a stat has no row, so these tables cannot say who played.
- team_periods: one row per team per period; team_games: per game. Each also carries the
  opponent's same stats as opp_<stat>, so margins are <stat> - opp_<stat> (who won a quarter:
  points > opp_points in team_periods).
- won is 1 for the game's winner. period 1-4 are quarters, 5+ overtimes; a half is period <= 2.
- Stat columns are named after the box score's words, e.g. field_goals_made, three_pointers_attempted.
- Double-doubles, triple-doubles, 30-point games, a game's leading scorer or rebounder, a team's
  rebounding margin or 3-pointers in one game: one query on player_games / team_games. Use plays
  for what a box score cannot say: order and clock, who assisted whom, shot type, area, play type,
  defenders, and stretches within a game.

Box-score columns on plays — count with these, not by matching action text:
- kind: the play's event class: fg (field-goal attempt), ft (free throw), rebound, turnover, steal,
  foul, block, error, assist (an assist not tied to a shot), playtype (a row that only names the
  play type of a shot), other.
- fga/fgm = 1 on a field-goal attempt / make; three = 1 when that attempt was a 3-pointer; fta/ftm the
  same for free throws. An and-one make is fga=1, fgm=1 (its action is not '... PT Made', so filtering
  on action misses it); its bonus free throw is its own ft row. pts: points the play scored.
  FG% = SUM(fgm)*1.0/SUM(fga); 3PM = SUM(fgm*three); 3PA = SUM(three); 2PA = SUM(fga)-SUM(three).
- tov = 1 on the row that records a team giving the ball away, and tov_team is that team. A steal is
  the other team's turnover and is often the only row recording it, so a team's turnovers are
  SUM(tov) WHERE tov_team = <team> — not just its rows whose action says turnover.
- reb: on rebound rows, 'off' (the rebounder's own team had missed) or 'def'.
- poss: the possession number within the game (one team's trip with the ball); offense is the team
  that had it. poss_start is how that trip began: period_start, after_score (the other team scored),
  after_miss (defensive rebound), after_turnover, after_steal, other. chance is 1 for the trip's first
  shot and goes up by one with each offensive rebound, so second-chance points are
  SUM(pts) WHERE team = offense AND chance >= 2, and points off turnovers are SUM(pts) WHERE
  team = offense AND poss_start IN ('after_turnover', 'after_steal'). A steal row opens the stealing
  team's possession.
- possessions: one row per possession: offense, defense, start, end (score, missed_shot, turnover,
  steal, period_end, other), clocks and gsec at its first and last play, first_seq..last_seq (its plays),
  and what it produced: pts, fga, fgm, fg3a, fg3m, fta, ftm, oreb, tov. Use it for "how did their
  possessions end", points per possession, and runs counted in possessions.

Which column answers which kind of question:
- shot type (dunk, layup, jumper, floater, hook, tip-in, alley-oop ...) -> finish
- offensive action / play type (catch-and-shoot, pick-and-roll, isolation, handoff, cut, post-up,
  transition, putback ...) -> playtype
- where on the floor -> area; the dribble move (step-back, fadeaway ...) -> move; which hand -> hand;
  contested or not -> contest; driving direction -> drive.
  action is the play-by-play event ('2 PT Made', 'Rebound' ...), never the answer to these.
- Values in these columns: find them with SELECT col, COUNT(*) ... GROUP BY col before filtering."""


# ── the representation ────────────────────────────────────────────────────────

class GameStatePlayDatabase(RawFiles):
    """The corpus tree, plus a games index and one deduplicated play-by-play table per game and
    season, described by a README generated from what the build found — and the same tables in a
    read-only SQLite database the agent queries with a `sql` tool beside the shell, where every play
    also carries its box-score meaning and possession, and possessions are a table of their own;
    beside them, the corpus's per-period player and team box scores, per period and per game. The
    score moves on the play that scored, and every play carries the game's state around it: the
    clock in seconds, the acting team's margin before and after, and go-ahead / ahead-for-good."""

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        for record in records:
            yield record
        self._lay_out()

    def _lay_out(self) -> None:
        source = Path(self.corpus.root)
        final = Path(self.build_dir) / TREE
        tree = Path(self.build_dir) / f"{TREE}.partial"
        for stale in (tree, final):
            if stale.exists():
                shutil.rmtree(stale)
        tree.mkdir(parents=True)

        # every original file, unchanged
        for folder, _dirs, files in os.walk(source, followlinks=True):
            for name in files:
                src = Path(folder) / name
                _place(src, tree / src.relative_to(source))

        games = []
        for game in self.corpus.games():
            try:
                info = game.info
            except (OSError, ValueError):
                continue
            games.append((str(info.get("date", "")), game.game_id, game, info))
        games.sort(key=lambda g: (g[0], g[1]))

        vocab = {c: Counter() for c in VOCAB_COLUMNS}
        season_rows: Counter = Counter()
        season_games: Counter = Counter()
        failures: list[str] = []
        example: list[str] = []
        handles: dict[str, Any] = {}
        (tree / "plays").mkdir(exist_ok=True)
        header = "\t".join(COLUMNS) + "\n"
        index = [("season", "stype", "date", "game_id", "team1", "team2", "score1", "score2",
                  "winner", "plays", "dir")]
        db = _create_db(tree / DB)
        checks: dict[str, Counter] = defaultdict(Counter)
        score_checks: Counter = Counter()
        try:
            for date, gid, game, info in games:
                season = str(info.get("season") or game.season)
                rows: list[dict[str, Any]] = []
                clips_path = game.files.get("clips_metadata")
                try:
                    if clips_path and Path(clips_path).is_file():
                        rows = game_plays(json.loads(Path(clips_path).read_text()), info)
                except Exception as failure:              # noqa: BLE001
                    failures.append(f"{gid}: {type(failure).__name__}: {failure}")
                game_dir = Path(game.files["game_info"]).parent.parent.relative_to(source)
                lines = [_line(r) for r in rows]
                (tree / game_dir).mkdir(parents=True, exist_ok=True)
                (tree / game_dir / "plays.tsv").write_text(header + "".join(lines))
                if season not in handles:
                    handles[season] = open(tree / "plays" / f"{season}.tsv", "w")
                    handles[season].write(header)
                handles[season].writelines(lines)
                full = _insert_plays(db, rows)
                _check_box(full, Path(game.files["game_info"]).parent / TEAM_STATS, checks)
                _check_score(full, info, score_checks)
                season_rows[season] += len(lines)
                season_games[season] += 1
                for r in rows:
                    for c in VOCAB_COLUMNS:
                        if r.get(c):
                            vocab[c][r[c]] += 1
                if not example:
                    first = next((i for i, r in enumerate(rows) if r["assist"]), None)
                    if first is not None:
                        example = lines[max(0, first - 4):first + 4]
                s1, s2 = info.get("team1_score", ""), info.get("team2_score", "")
                try:
                    winner = info["team1"] if int(s1) > int(s2) else info["team2"]
                except (KeyError, TypeError, ValueError):
                    winner = ""
                index.append((season, info.get("season_type", ""), date, gid,
                              info.get("team1", ""), info.get("team2", ""), s1, s2, winner,
                              len(lines), str(game_dir)))
                loser = (info.get("team2", "") if winner == info.get("team1") else
                         info.get("team1", "") if winner else "")
                periods = max((int(r["period"] or 0) for r in rows), default=0)
                leads = lead_summary(full)
                deficit = (leads["team2_max_lead"] if winner and winner == info.get("team1")
                           else leads["team1_max_lead"] if winner else "")
                db.execute(f"INSERT INTO games VALUES ({','.join('?' * len(DB_GAME_COLUMNS))})",
                           [_db_value(c, v) for c, v in zip(DB_GAME_COLUMNS, (
                               season, info.get("season_type", ""), date, gid,
                               info.get("team1", ""), info.get("team2", ""), s1, s2, winner,
                               loser, periods, leads["lead_changes"], leads["times_tied"],
                               leads["team1_max_lead"], leads["team2_max_lead"], deficit,
                               len(lines), str(game_dir)))])
        except BaseException:
            db.close()
            raise
        finally:
            for handle in handles.values():
                handle.close()
        (tree / "games.tsv").write_text(
            "".join("\t".join(_clean(v) for v in row) + "\n" for row in index))

        for kind, entities in (("players", self.corpus.season_players()),
                               ("teams", self.corpus.season_teams())):
            out = [("season", f"{kind[:-1]}_id", "name", "team", "games_played", "dir")]
            for entity in entities:
                try:
                    data = entity.info
                except (OSError, ValueError):
                    continue
                team = data.get("team_name") or data.get("teams") or ""
                if isinstance(team, (list, tuple)):
                    team = "; ".join(str(t) for t in team)
                elif isinstance(team, dict):
                    team = "; ".join(str(t) for t in team.values())
                folder = Path(entity.files["entity_info"]).parent.parent.relative_to(source)
                out.append((entity.season, entity.entity_id, data.get("entity_name", ""), team,
                            data.get("games_played", ""), str(folder)))
            out[1:] = sorted(out[1:], key=lambda r: (r[0], str(r[2])))
            (tree / f"{kind}.tsv").write_text(
                "".join("\t".join(_clean(v) for v in row) + "\n" for row in out))
            db.executemany(f"INSERT INTO {kind} VALUES ({','.join('?' * len(DB_ENTITY_COLUMNS))})",
                           [[_db_value(c, _clean(v)) for c, v in zip(DB_ENTITY_COLUMNS, row)]
                            for row in out[1:]])
        _load_box(db, games, self.notes)
        self.notes["note_rows_filled"] = _fill_from_notes(db)
        _finish_db(db)

        (tree / README).write_text(_readme(season_games, season_rows, vocab, example))
        tree.rename(final)
        self.notes["play_rows"] = sum(season_rows.values())
        self.notes["play_games"] = sum(season_games.values())
        self.notes["play_failures"] = len(failures)
        self.notes["db"] = DB
        # in how many team-games the totals summed from the plays equal the corpus's team box score
        self.notes["box_score_agreement"] = {
            stat: f"{c['match']}/{c['team_games']}" for stat, c in sorted(checks.items())}
        # in how many games the last row's score is the final score, how many rows moved the score
        # without scoring, and in how many games a play is marked ahead for good
        self.notes["score_checks"] = dict(score_checks)
        if failures:
            self.notes["play_failure_examples"] = failures[:5]

    def verify_build(self, out: Path) -> list[str]:
        problems = super().verify_build(out)
        tree = Path(out) / TREE
        for name in ("games.tsv", README):
            if not (tree / name).is_file():
                problems.append(f"the build wrote no {name}")
        plays = sorted((tree / "plays").glob("*.tsv")) if (tree / "plays").is_dir() else []
        if not plays or not any(p.stat().st_size > 10_000 for p in plays):
            problems.append("the build wrote no play-by-play table with any rows in it")
        if not (tree / DB).is_file():
            problems.append(f"the build wrote no {DB}")
        else:
            try:
                db = sqlite3.connect(f"file:{tree / DB}?mode=ro&immutable=1", uri=True)
                try:
                    n_plays = db.execute("SELECT COUNT(*) FROM plays").fetchone()[0]
                    n_games = db.execute("SELECT COUNT(*) FROM games").fetchone()[0]
                    n_poss = db.execute("SELECT COUNT(*) FROM possessions").fetchone()[0]
                    n_fga = db.execute("SELECT SUM(fga) FROM plays").fetchone()[0] or 0
                    n_box = db.execute("SELECT COUNT(*) FROM team_games").fetchone()[0]
                    n_pbox = db.execute("SELECT COUNT(*) FROM player_games").fetchone()[0]
                    n_good = db.execute("SELECT SUM(ahead_for_good) FROM plays").fetchone()[0] or 0
                    n_margin = db.execute("SELECT COUNT(*) FROM plays WHERE margin_after IS NOT "
                                          "NULL").fetchone()[0]
                finally:
                    db.close()
                if not n_plays or not n_games:
                    problems.append(f"{DB} has {n_plays} plays and {n_games} games")
                if n_plays and (not n_poss or not n_fga):
                    problems.append(f"{DB} has {n_poss} possessions and {n_fga} field-goal "
                                    f"attempts derived from its {n_plays} plays")
                if n_plays and (not n_good or not n_margin):
                    problems.append(f"{DB} marks {n_good} plays ahead for good and {n_margin} "
                                    f"plays with a margin among its {n_plays} plays")
                if n_games and (not n_box or not n_pbox):
                    problems.append(f"{DB} has {n_box} team box scores and {n_pbox} player box "
                                    f"scores for its {n_games} games")
            except sqlite3.Error as failure:
                problems.append(f"{DB} cannot be read: {failure}")
        return problems

    def toolset(self) -> list[Any]:
        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(["shell", SqlTool], self.backend,
                             settings=getattr(self, "tool_settings", {}))

    def env_description(self) -> str:
        original = self.corpus_description("raw_files")
        readme = Path(self.backend.corpus_root) / README
        if not readme.is_file():
            return original
        return (readme.read_text().strip()
                + "\n\n[The original source files] Everything below is still in the tree, "
                  "unchanged; the tables above are derived from it.\n\n" + original)


def _readme(season_games: Counter, season_rows: Counter, vocab: dict[str, Counter],
            example: list[str]) -> str:
    seasons = ", ".join(f"{s} ({season_games[s]:,} games, {season_rows[s]:,} plays)"
                        for s in sorted(season_games))
    lines = [
        "A corpus of NBA games on disk, with play-by-play tables built from it. You have a "
        "read-only shell and a `sql` tool; there is no search index.",
        "",
        f"[Querying] The tables below are also loaded into one SQLite database ({DB}): tables "
        "plays, games, players and teams, with the same columns plus, on plays, seq (the play's "
        "order within its game), opponent, team_score/opp_score, and the state of the game "
        "around the play (secs_left, the clock as a number; margin_before/margin_after, the "
        "acting team's margin; go_ahead and ahead_for_good flags); box-score columns worked "
        "out at build time (kind, fga/fgm/three/fta/ftm with and-ones counted as makes, tov and "
        "tov_team with steals counted as the other team's turnovers, reb off/def, and the "
        "possession: poss, offense, poss_start, chance); and a possessions table. Its full schema "
        "and what each column means are in the `sql` tool's description: count shots, turnovers, "
        "rebounds and possessions with those columns rather than by matching action text, which "
        "misses and-ones and steals. Counting, summing, ranking, and finding what came right "
        "before or after a play, within one game or across every season, is one `sql` query; "
        "awk over the TSV files does the same work in many more steps. Use the shell for the "
        "original files: game reports, season statistics. The corpus's official box scores, "
        "per player and team, per period and per game, are tables too (player_periods, "
        "player_games, team_periods, team_games): read points, rebounds, assists and shooting "
        "totals there rather than adding up plays.",
        "",
        "[Start here] Tab-separated tables at the corpus root. Each has a header line. Seasons: "
        f"{seasons}.",
        "",
        "    games.tsv                    one row per game: season stype date game_id team1 team2 "
        "score1 score2 winner plays dir",
        "    players.tsv                  one row per player-season: season player_id name team "
        "games_played dir",
        "    teams.tsv                    one row per team-season, same columns",
        "    plays/<season>.tsv           every play of every game of that season, in date order "
        "and then game order",
        "    NBA/<season>/games/<game_id>/plays.tsv   the same rows for one game (with header)",
        "",
        "[Play rows] One row per play, already deduplicated (the overlapping clip windows are "
        "merged, so count rows directly). Columns, in order (awk -F'\\t'):",
        "    " + " ".join(f"{n}={c}" for n, c in enumerate(COLUMNS, start=1)),
        "  - team1/team2 are the game's two teams as games.tsv names them (no home/away meaning); "
        "score1/score2 are their scores after the play.",
        "  - period: 1-4 are quarters, 5 and up are overtimes. clock: time left in the period "
        "(a leading ~ marks a clock estimated from the clip). gsec: game seconds elapsed at the "
        "play (quarters 720 s, overtimes 300 s), for spans and ordering.",
        "  - team/player: who made the play. pts: points the play scored. A made field goal is "
        "a row with pts 2 or 3 (and-one plays included, the free throw being its own row); a made "
        "free throw has pts 1; everything else has 0.",
        "  - assist: on a made shot, the player who assisted it (blank = unassisted). A row "
        "whose action is `assisted by` is an assist that could not be tied to a shot.",
        "  - area/finish/move/playtype/drive/hand/contest/defender: from the play's caption. "
        "defender is the opponent guarding the shooter.",
        "  - Rows with only team/player/action (and maybe area/note) are play-by-play lines no "
        "caption covers.",
        "  - A game's whole box score is its period rows added up; season averages are in the "
        "players' and teams' season_stat files.",
    ]
    if example:
        lines += ["", "[Example rows, verbatim]"] + ["    " + r.rstrip("\n") for r in example]
    lines += ["", "[Values each column takes, with how many rows have it]"]
    for column in VOCAB_COLUMNS:
        common = vocab[column].most_common(30)
        if not common:
            continue
        more = len(vocab[column]) - len(common)
        lines.append(f"  {column}: " + "; ".join(f"{v} ({n:,})" for v, n in common)
                     + (f"; ... {more} more" if more > 0 else ""))
    return "\n".join(lines) + "\n"


# ── the answer review ─────────────────────────────────────────────────────────
#
# Many wrong answers in the parent were not data the agent could not reach but a draft it never
# checked against the question: the wrong unit ("11.4 points" for a rebounding margin), a ratio
# given the other way round, the scores of four games where the question asked how each was tied,
# 279 names for "which players", a 17-point lead taken from the second quarter when the question
# placed it in the final three minutes, a "Game 1" that the evidence never showed was Game 1, a
# count of makes by label that silently dropped and-ones. Each would have shown up against the
# question's own wording or a total the agent already had.
#
# So the first draft answer is not accepted as it stands. The loop hands it back once with an
# audit — the ask, the premises, the conditions, a reconciliation, the answer's size — and takes
# whatever answer follows. In the parent, three questions in five already spent a turn on a draft
# written without <answer> tags and a bare "that was neither a call nor an answer"; that turn now
# carries the audit instead, so for those the review costs nothing extra.

ANSWER_REVIEW = """Before your answer is accepted, audit it once against the question and your \
observations. Go through each check briefly:
1. The ask: does it answer exactly what was asked — the quantity, comparison or direction \
requested, in the question's unit (points, rebounds, shots, attempts ...) and order (a ratio of X \
to Y is X:Y), and in the form asked (a "how" question wants the manner, a "which" question the \
named item or items, a "how did it change" question the values on each side)?
2. The premises: does every fact the question states — date, score, opponent, game number in a \
series, the size and timing of a lead or run, who took part, how many games there were — match \
the event and the moment you analysed? A premise that disagrees with what you found means the \
wrong game, the wrong moment or the wrong reading: resolve it rather than answering around it.
3. The conditions: is every condition in the question applied, with its stated scope (seasons, \
regular season or playoffs, team, period, where a stretch starts and ends)?
4. Reconciliation: do your counts agree with a total you can check independently — points from \
the makes and free throws you counted against the score change over the same stretch, a sum of \
parts against the whole, a percentage against its numerator and denominator?
5. Size: is the answer's size what the question's wording implies ("the only team" and "which \
player" expect one or a few; hundreds of names, or a count far from the question's own figures, \
signal a misread condition)?
If a check fails, fix it, running more queries if you need to. If every check passes, give the \
final answer now inside <answer></answer>, unchanged or corrected, with its key numbers."""

#: Said instead when the draft gives up, or comes before anything was looked up.
GIVE_UP_REVIEW = """Before you give up: the corpus holds the plays, box scores and reports of \
its games, so most questions can be answered from it. You have run {calls} tool call(s) so far. \
Restate what the question needs, find the game(s), player(s) or stretch it describes, and query \
for it; if a first approach found nothing, try another (a different table, a broader filter, the \
game reports). Answer with <answer>I cannot find the answer in the provided documents or \
videos.</answer> only if the corpus truly does not have it."""


# ── batched calls ─────────────────────────────────────────────────────────────
#
# The base loop runs one tool call per turn and drops the rest of a reply's calls with a note. In
# the parent the model wrote several calls in one reply on 318 turns (460 calls dropped, in 98 of
# 300 questions): the same box-score query for three players, three reports to read, the same
# lookup for two games. None of those calls needed another's result; each dropped one was written
# again on a later turn, which spent a turn and re-sent the whole conversation. Questions that work
# through several games or players — report searches, streaks, season comparisons — are where the
# 40-turn budget ran out.
#
# So every call in a reply runs, up to MAX_CALLS_PER_TURN, each answered by its own tool message,
# and the prompt says that independent calls may share a turn while a call that needs another's
# output waits for the next one.

#: Calls run from one reply. In the parent, replies with more than four calls were 15 of 4,416.
MAX_CALLS_PER_TURN = 4

_ONE_CALL = "   - Execute exactly ONE tool call using the system's designated format.\n"
_BATCHED = (
    "   - Make the tool call this step needs. Calls that do not depend on each other's results —\n"
    "     the same query for several players, games or seasons; several files to read; a count\n"
    "     and the rows behind it — may go in the same turn as separate calls, at most "
    f"{MAX_CALLS_PER_TURN}.\n"
    "     They all run, in order, and each result comes back on its own. A call whose input is\n"
    "     another call's output belongs in a later turn, after you have read that output.\n")
#: The seed prompt with its one-call rule replaced; added as its own section if the rule's wording
#: is not found, so the agent is never told one thing while the loop does another.
BATCHED_PROMPT = (SYSTEM_PROMPT.replace(_ONE_CALL, _BATCHED) if _ONE_CALL in SYSTEM_PROMPT
                  else SYSTEM_PROMPT.rstrip() + "\n\n# Tool calls per turn\n" + _BATCHED)


def _over_cap_note(made: int, ignored: list[dict]) -> str:
    names = ", ".join(str(c.get("name")) for c in ignored) or "the rest"
    return (f"\n\nNote: you made {made} tool calls in one turn; only the first "
            f"{MAX_CALLS_PER_TURN} ran. The last {len(ignored)} ({names}) did not — make them next "
            f"turn if you still need them.")


class ReviewedLoop:
    """The ReAct loop, with one review of the first draft answer before it is accepted.

    Mixed in ahead of the model family's own loop, which supplies `call_server`; `run` is the base
    loop's with three differences. A first draft — tagged, or written as plain text — is answered
    with the review instead of being accepted or met with the bare reminder. If the budget runs
    out after a draft was given, the draft is the answer rather than nothing. And every call in a
    reply runs (up to MAX_CALLS_PER_TURN), not only the first.
    """

    def run(self, question: str) -> tuple[str, list[Turn]]:
        self.context.reset([{"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": question}])
        self._emit("request", {"system_prompt": self.system_prompt, "question": question,
                               "tools": self.schemas, "max_turns": self.max_turns,
                               "model": self.model, "generate": self.generate})
        trajectory: list[Turn] = []
        answer = ""
        draft = ""
        reviewed = False
        calls_made = 0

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
                # Every call of the turn runs, up to MAX_CALLS_PER_TURN, in the order written, and
                # each gets its own tool message under the id the assistant message gave it.
                run, ignored = calls[:MAX_CALLS_PER_TURN], calls[MAX_CALLS_PER_TURN:]
                record["ignored_tool_calls"] = ignored
                ids = [c["id"] for c in _api_calls(calls)]
                for n, call in enumerate(run):
                    calls_made += 1
                    result = self._call_tool(call)
                    observation = result["output"]
                    if ignored and n == len(run) - 1:
                        observation += _over_cap_note(len(calls), ignored)
                        record["told_about_ignored"] = True
                    self.context.add({"role": "tool", "content": observation, "turn": turn,
                                      "tool_call_id": ids[n]})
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

            final = parsing.is_termination(content)
            if final:
                draft = _answer_from(content)
            elif content.strip():
                draft = content.strip()

            # The one review. Not on the last turn, which has to end with whatever was said.
            if not reviewed and turn < self.max_turns and (final or content.strip()):
                reviewed = True
                gave_up = parsing.NO_ANSWER_PHRASE in content
                review = (GIVE_UP_REVIEW.format(calls=calls_made)
                          if gave_up or calls_made == 0 else ANSWER_REVIEW)
                self.context.add({"role": "user", "content": review, "turn": turn})
                trajectory.append(Turn(turn=turn, role="user", content=review,
                                       reason="review of the draft answer", draft=draft))
                self._emit("reminder", trajectory[-1])
                continue

            if final:
                answer = draft
                record["final"] = True
                break

            self.context.add({"role": "user", "content": NO_ACTION_REMINDER, "turn": turn})
            trajectory.append(Turn(turn=turn, role="user", content=NO_ACTION_REMINDER,
                                   reason="no tool call and no answer"))
            self._emit("reminder", trajectory[-1])
        else:
            trajectory.append(Turn(turn=self.max_turns, role="system",
                                   content="turn budget exhausted", exhausted=True))
            # A draft was given and then the budget ran out reworking it: the draft stands.
            answer = draft

        return answer, trajectory


# ── research skills ───────────────────────────────────────────────────────────
#
# The lineage has carried no skills, so every question was worked out from the base instructions
# alone. The parent's wrong answers fall into a few recurring shapes, each a procedure the agent
# skipped rather than data it could not reach:
#   - season-wide counts, rankings and percentages (91 questions, 67% right): a population built
#     with one condition read loosely — 279 names for "which players" whose answer was two, a
#     category taken as one value when the data spells it several ways — and never checked against the counts the question itself states ("five players", "the only team");
#   - stretches inside one game (70 questions, 74%): an end point one basket off, a turnover that
#     was recorded only as the other side's steal left uncounted, points never reconciled with the
#     score change;
#   - moments described by narrative clues: the wrong 3-pointer for a milestone, a "Game 1" never
#     shown to be Game 1, a group of players named in prose assembled from the wrong evidence;
#   - a mix in one game or subset against a baseline: shares over different denominators, the wrong
#     attribute for "shot type" versus "offensive action", the subset left in or out of the baseline.
# Each is written as a procedure that does not depend on the tools that carry it out. The batched
# loop runs an activation beside the turn's first queries, so loading one need not cost a turn.

SKILLS = {
    "population_count": {
        "description": "For questions that count, rank, or take a percentage over many games, "
                       "players or plays (often across seasons): define the population exactly, "
                       "check it against the question's own facts, then compute.",
        "body": """\
1. Before computing, write down: (a) the unit being counted — a play, a possession, a player in one \
game, a team in one game, a game, a player-season; (b) every condition, one per line, keeping its \
edge words exactly (at least / more than / outright / only / every / first / last / in the same \
game / regular season or playoffs); (c) the quantity measured and the answer's form — one name, a \
set of names, a percentage, a difference in percentage points, values in chronological order.
2. For each condition naming a category (a shot type, a court area, an offensive action, a hand, a \
kind of mistake or event), first list every value the data actually records for that attribute \
with its frequency, and decide which values the question's words cover. A category may be spelled \
several ways or split across values; a similar-sounding attribute may be the wrong one.
3. Apply the conditions one at a time and note the population size after each. A condition about \
order (the next play, the first basket of a period, the last one before a buzzer, the basket that \
put a team ahead for good) must be checked on each game's ordered events, not on totals.
4. Compare those sizes with every count, uniqueness or name the question states ("five players", \
"the only team", "X and Y were the only ones", "the third such game"). A disagreement means a \
condition is read wrongly or too loosely: revise and recount before going on. Hundreds of names \
for a "which players" question, or a population far larger than the wording implies, is the same \
signal.
5. Take two or three members of the final population, including one near a cutoff, and read their \
underlying events to confirm every condition really holds for them.
6. Compute. For a percentage keep numerator and denominator; for a difference of rates compute each \
rate from its own numerator and denominator first; for "which / most" look at the top several with \
their values to see ties and the margin, and report all tied members if the question allows more \
than one.
7. Answer in the form fixed in step 1, with the key numbers behind it.""",
    },
    "game_stretch": {
        "description": "For questions about a stretch inside one game (a run, a comeback, from a "
                       "deficit or lead to a later moment, the closing minutes): pin both ends "
                       "exactly and account for every event between them.",
        "body": """\
1. Identify the game and confirm every premise the question states against it: date, opponent, \
final score, home or away, overtime, and for a playoff game its number in the series (count the \
series games before it).
2. Fix the start: the first moment the stated condition holds — the named score, the lead or \
deficit first reaching its size, the largest deficit. If the condition holds more than once, take \
the occurrence that fits the other clues (period, time left, what followed). Decide whether the \
event that created the condition belongs to the stretch; usually the stretch is what happens after it.
3. Fix the end the same way: the named basket, score or buzzer. "The basket that first put them \
ahead" is the first event after the start at which their score exceeds the opponent's; "the end of \
regulation" excludes overtime.
4. List every event between the two ends, in recorded order and unfiltered. Several events can share \
one clock time; keep their order.
5. Classify from that full list what the question asks about: points by team or player, shots made \
and missed, and how each possession of the team in question ended (a made basket, a miss the other \
team rebounded, a turnover). A lost ball may be recorded only as the opponent's steal or as an error \
that led to a basket: count each lost ball once, from whichever record exists. Note offensive \
rebounds that kept a possession alive.
6. Reconcile: each team's points in the stretch must equal its score change between the two ends; the \
two teams' possession counts should differ by at most one; any size the question gives (a 17-0 run, \
a 14-point deficit) must match. If anything fails, a boundary or a classification is wrong: fix it.
7. Report the values at both ends and the counts, in the question's unit.""",
    },
    "locate_described_moment": {
        "description": "For questions that point to a game, play, occasion or group of players by "
                       "narrative clues (a quote, a milestone, a record, an absence, a trade or "
                       "signing) rather than by date: find it and verify every clue before "
                       "analysing it.",
        "body": """\
1. List every clue: people, month or date, opponent, score, place, milestone or record, quotes, \
injuries or absences, what came before or after.
2. Search with the most selective clue first — a distinctive quote or phrase in the written game \
accounts, a rare event, an exact score — to get candidates.
3. Check every other clue on each candidate and reject any that fails one. A clue no candidate \
matches means the search was wrong, not the question; widen it (nearby dates, other phrasings, the \
other team's perspective).
4. If the clue is a threshold crossed during the game (a career mark, a record, a lead size), find \
the exact event that crossed it by counting up to it in order, not the first or last event of that \
kind.
5. For a "how" question about one play (how a player got the ball, who was beaten, how it was set up), \
read the events immediately before and around it, including its descriptive detail, and describe the \
mechanism — a pass from whom, his own rebound of whose miss, a steal — not only the outcome.
6. For a group defined in prose (players signed during an outbreak, players moved by a trade, players \
described as doing something), assemble the members from the written accounts and the rosters of \
the relevant dates, then check the list against any count the question states.
7. Only then compute what the question asks about the located moment or group.""",
    },
    "profile_comparison": {
        "description": "For questions comparing a mix or rate in a subset (one game, wins, overtime, "
                       "a stretch, a group of games) with a baseline (a season profile, other games, "
                       "regulation, everywhere else): compute both sides the same way and rank "
                       "the change.",
        "body": """\
1. Define the subset and the baseline exactly, and whether the baseline includes the subset (a \
"season profile", "his season average") or excludes it ("his other games", "everywhere else").
2. Use the same unit and denominator on both sides — shot attempts, made baskets, points, \
possessions. A share is a category's count over the total of that unit on the same side.
3. Decide which attribute the question means (shot type, offensive action, court area, hand are \
different attributes) and which of its recorded values are in scope (for instance whether free \
throws count as shots). Treat events with no recorded value the same way on both sides, and say how.
4. Compute every category on both sides in one pass, then the change — in percentage points for \
shares, in the question's unit for rates — and rank by it. Check the direction: "increased the \
most" wants the largest positive change, "gained" likewise.
5. Check each side's denominator against an independent total (the official totals for that game, \
those games or that season).
6. Report the category the question asks for, with its value on each side.""",
    },
}


class Candidate(RawFilesAgent):
    representation = GameStatePlayDatabase
    system_prompt = BATCHED_PROMPT
    skills = SKILLS

    def loop(self) -> Any:
        family = FAMILIES.get(self.model_family)
        if family is None:
            raise ValueError(f"unknown model family {self.model_family!r}; "
                             f"known: {sorted(FAMILIES)}")
        reviewed = type(f"Reviewed{family.__name__}", (ReviewedLoop, family), {})
        return reviewed(model=self.model, client=self.client, tools=self.tools,
                        system_prompt=self.prompt(), generate=self.generate,
                        max_turns=self.max_turns,
                        on_event=self.log.event if self.log is not None else None,
                        **getattr(self, "loop_kwargs", {}))
