"""Flat, self-describing tables: every line the shell matches carries its own game context.

In the seed tree a fact is spread over a nested path, a JSON object and a section header: a caption
line does not say which game, date, teams or period it belongs to, and a player's stat line does not
say which team, game or period. Any question across games therefore turns into one read per game.

This build lays out a second tree where each fact is one line of a tab-separated table, and every
line repeats the context needed to interpret it (game id, date, season type, teams, period, clock).
A single `grep | awk | sort | uniq -c` over one table then aggregates across every game at once.
The original documents are kept alongside, under their source paths, for reading in full.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Iterable, Iterator

from evosearch.representations.raw_files import RawFiles
from evosearch.representations.raw_files.agent import RawFilesAgent
from evosearch.ingest.records import Record
from evosearch.representations.raw_files.build import TREE
from evosearch.harness import parsing
from evosearch.harness.react import FAMILIES
from evosearch.harness.react.base import SERVER_UNAVAILABLE, Reply


def _clean(text: object) -> str:
    """One table cell: no tabs or newlines inside it."""
    return " ".join(str(text if text is not None else "").replace("\t", " ").split())


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _sections(text: str) -> Iterator[tuple[str, str | None, str]]:
    """(period, team-or-None, line) for each data line of a stat file with `## period` and
    optional `### team` headers."""
    period, team = "", None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("### "):
            team = line[4:].strip()
        elif line.startswith("## "):
            period, team = line[3:].strip(), None
        elif line.startswith("#"):
            continue
        else:
            yield period, team, line


class Writer:
    """Opens each table once, writes its header first."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.files: dict[str, object] = {}
        self.rows: dict[str, int] = {}
        self.example: dict[str, str] = {}
        self.columns: dict[str, list[str]] = {}

    def row(self, rel: str, columns: list[str], values: list[object]) -> None:
        handle = self.files.get(rel)
        if handle is None:
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = self.files[rel] = path.open("w", encoding="utf-8")
            handle.write("\t".join(columns) + "\n")
            self.rows[rel] = 0
            self.columns[rel] = columns
        line = "\t".join(_clean(v) for v in values)
        handle.write(line + "\n")
        self.rows[rel] += 1
        if rel not in self.example or (len(line) > len(self.example[rel])
                                       and len(line) < 700):
            self.example[rel] = line

    def close(self) -> None:
        for handle in self.files.values():
            handle.close()


GAME_COLS = ["game_id", "season", "season_type", "date", "team1", "team2", "team1_score",
             "team2_score", "video_windows", "captioned_windows", "has_report"]
VIDEO_COLS = ["game_id", "date", "season_type", "team1", "team2", "period", "clock_remaining",
              "clock_elapsed", "video_start_s", "window_id", "caption"]
PSTAT_COLS = ["game_id", "date", "season_type", "team", "opponent", "period", "player", "stats"]
TSTAT_COLS = ["game_id", "date", "season_type", "team", "opponent", "period", "stats"]
REPORT_COLS = ["game_id", "date", "team1", "team2", "paragraph", "text"]
SPLAYER_COLS = ["season", "player_id", "player", "teams", "games_played", "period",
                "per_game_stats"]
STEAM_COLS = ["season", "team_id", "team", "games_played", "period", "per_game_stats"]


class FlatTables(RawFiles):
    """The corpus as context-complete, one-fact-per-line tables, plus the original documents."""

    name = "flat_tables"

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        for _ in records:
            pass
        root = Path(self.build_dir) / TREE
        root.mkdir(parents=True, exist_ok=True)
        corpus = self.corpus
        out = Writer(root)
        source = Path(corpus.root)

        games = []
        for game in corpus.games():
            info = game.info
            games.append((str(info.get("date", "")), game.game_id, game, info))
        games.sort(key=lambda g: (g[0], g[1]))

        for date, game_id, game, info in games:
            season = game.season
            stype = info.get("season_type", "")
            t1, t2 = info.get("team1", ""), info.get("team2", "")
            files = game.files

            # keep the documents under their source paths
            for key, path in files.items():
                if key == "clips_metadata":
                    continue
                if path.is_file():
                    _link_or_copy(path, root / path.relative_to(source))

            # video windows
            windows = captioned = 0
            clips = files.get("clips_metadata")
            if clips is not None and clips.is_file():
                data = json.loads(clips.read_text())
                rows = []
                for wid, w in (data.get("windows") or {}).items():
                    meta = w.get("metadata") or {}
                    clock = meta.get("game_clock_window") or {}
                    video = w.get("video_window") or {}
                    period = w.get("period", video.get("period", ""))
                    if w.get("caption_status") == "ok":
                        caps = [e.get("caption", "") for e in (meta.get("events") or {}).values()]
                        caption = " ".join(c for c in caps if c)
                        captioned += 1
                    else:
                        caption = (f"[no caption: {w.get('caption_status', '')}; "
                                   f"{w.get('failure_reason', '')}]")
                    windows += 1
                    start = video.get("start", "")
                    rows.append((period if isinstance(period, int) else 99,
                                 float(start) if isinstance(start, (int, float)) else 0.0,
                                 [game_id, date, stype, t1, t2, f"P{period}",
                                  f"{clock.get('start_remaining', '')}-{clock.get('end_remaining', '')}",
                                  f"{clock.get('start_elapsed', '')}-{clock.get('end_elapsed', '')}",
                                  start, wid, caption]))
                rows.sort(key=lambda r: (r[0], r[1]))
                for _p, _s, values in rows:
                    out.row(f"video/{season}.tsv", VIDEO_COLS, values)

            # per-period player and team statistics
            opponent = {t1: t2, t2: t1}
            pfile = files.get("game_stat_player")
            if pfile is not None and pfile.is_file():
                for period, team, line in _sections(pfile.read_text()):
                    player, sep, stats = line.partition(": ")
                    if not sep:
                        player, stats = line, ""
                    out.row(f"game_player_stats/{season}.tsv", PSTAT_COLS,
                            [game_id, date, stype, team or "", opponent.get(team or "", ""),
                             period, player, stats])
            tfile = files.get("game_stat_team")
            if tfile is not None and tfile.is_file():
                for period, _team, line in _sections(tfile.read_text()):
                    team, sep, stats = line.partition(": ")
                    if not sep:
                        team, stats = "", line
                    out.row(f"game_team_stats/{season}.tsv", TSTAT_COLS,
                            [game_id, date, stype, team, opponent.get(team, ""), period, stats])

            # reports, one paragraph per line
            report = files.get("espn_report")
            has_report = bool(report is not None and report.is_file())
            if has_report:
                n = 0
                for para in report.read_text().splitlines():
                    if para.strip():
                        n += 1
                        out.row(f"reports/{season}.tsv", REPORT_COLS,
                                [game_id, date, t1, t2, n, para])

            out.row("games.tsv", GAME_COLS,
                    [game_id, season, stype, date, t1, t2, info.get("team1_score", ""),
                     info.get("team2_score", ""), windows, captioned,
                     "yes" if has_report else "no"])

        # season aggregates, one line per entity-season-period
        for entity in corpus.season_players():
            info = entity.info
            for path in entity.files.values():
                if path.is_file():
                    _link_or_copy(path, root / path.relative_to(source))
            teams = "; ".join(t.get("team_name", "") for t in info.get("teams") or [])
            stat = entity.files.get("season_stat_player")
            if stat is None or not stat.is_file():
                continue
            for period, _t, line in _sections(stat.read_text()):
                out.row("season_player_stats.tsv", SPLAYER_COLS,
                        [entity.season, entity.entity_id, info.get("entity_name", ""), teams,
                         info.get("games_played", ""), period, line])
        for entity in corpus.season_teams():
            info = entity.info
            for path in entity.files.values():
                if path.is_file():
                    _link_or_copy(path, root / path.relative_to(source))
            stat = entity.files.get("season_stat_team")
            if stat is None or not stat.is_file():
                continue
            for period, _t, line in _sections(stat.read_text()):
                out.row("season_team_stats.tsv", STEAM_COLS,
                        [entity.season, entity.entity_id, info.get("entity_name", ""),
                         info.get("games_played", ""), period, line])
        out.close()

        (root / "README.txt").write_text(self._readme(out))
        self.notes["tables"] = dict(sorted(out.rows.items()))
        return
        yield  # a generator that writes the tree and yields no records

    @staticmethod
    def _readme(out: Writer) -> str:
        lines = [
            "# Layout of this tree (the shell's working directory)",
            "",
            "Every table is tab-separated with a header row. Each line is one self-contained fact",
            "and repeats the context needed to read it, so a single pipeline over one table",
            "(grep, then awk -F'\\t' to pick columns, then sort | uniq -c) aggregates across all",
            "games at once, without opening games one by one. Rows are in date order.",
            "",
        ]
        groups: dict[str, list[str]] = {}
        for rel in sorted(out.rows):
            key = rel.split("/")[0] if "/" in rel else rel
            groups.setdefault(key, []).append(rel)
        for key, rels in groups.items():
            total = sum(out.rows[r] for r in rels)
            names = ", ".join(rels) if len(rels) <= 4 else f"{rels[0]} … {rels[-1]}"
            cols = "\t".join(out.columns[rels[0]])
            example = out.example[rels[0]]
            lines += [f"## {key} — {names} ({total:,} rows)",
                      f"columns: {cols}",
                      f"example: {example}", ""]
        lines += [
            "Notes:",
            "- video/<season>.tsv has one row per video window, ordered by game, period and video",
            "  time; caption is the text generated from that window's frames. clock_remaining is",
            "  the approximate game clock (counting down from 20:00) at the window's start-end.",
            "  Overlapping windows can show the same play, so count distinct plays with care.",
            "- game_player_stats and game_team_stats have one row per player (or team) per period",
            "  of a game; sum the periods yourself for a full-game figure.",
            "- season_*_stats rows are per-game averages for that period; games_played is the",
            "  denominator.",
            "- The original per-game documents and per-season entity files are also present under",
            "  NHL/<season>/games/<game_id>/documents/, NHL/<season>/players/<id>/documents/ and",
            "  NHL/<season>/teams/<id>/documents/ for reading in full. The clips JSON is not kept:",
            "  every field of it is in video/<season>.tsv.",
        ]
        return "\n".join(lines) + "\n"

    def env_description(self) -> str:
        source = self.corpus_description("raw_files")
        readme = ""
        root = getattr(getattr(self, "backend", None), "corpus_root", None)
        if root is not None and (Path(root) / "README.txt").is_file():
            readme = (Path(root) / "README.txt").read_text()
        return (f"## What the corpus holds\n\n{source}\n\n"
                f"## How it is laid out for you (this build's own tree)\n\n{readme}").strip()


# ---------------------------------------------------------------------------------------------
# Scoresheet tables: the official statistics, one column per fact, reconciled with the captions.
#
# The per-period statistics are the record of who scored, assisted, erred, was penalised and in
# which period. The captions are generated from frames: they often put the wrong name on a play,
# and sometimes describe a goal the statistics do not record. These tables make the statistics the
# first place to look, with one numeric column per stat so a filter or a sum is one awk expression,
# and they attach the caption goal moments to each period only as approximate timing, each one
# marked by whether its named scorer agrees with that period's statistics.
# ---------------------------------------------------------------------------------------------

#: The plain `N key` counts of a stat line, renamed to column names.
COUNT_KEYS = {
    "goals": "goals", "assists": "assists", "errors leading to goal": "errors_leading_to_goal",
    "hits": "hits", "blocks": "blocks", "takeaways": "takeaways", "puck losses": "puck_losses",
    "puck battles": "puck_battles", "faceoffs": "faceoffs", "fouls": "fouls", "icings": "icings",
    "offsides": "offsides", "chances": "chances", "shots_on_goal_faced": "goalie_shots_faced",
    "saves": "goalie_saves", "goals_allowed": "goalie_goals_allowed",
}
PG_NUMERIC = ["goals", "assists", "first_assists", "second_assists", "points",
              "errors_leading_to_goal", "shots_attempted", "shots_on_goal", "shots_blocked",
              "shots_wide", "hits", "blocks", "takeaways", "puck_losses", "puck_battles", "faceoffs",
              "fouls", "penalties_taken", "icings", "offsides", "chances", "passes",
              "goalie_shots_faced", "goalie_saves", "goalie_goals_allowed",
              "shootout_attempts", "shootout_goals"]
PG_COLS = (["game_id", "season", "date", "season_type", "team", "opponent", "team_score",
            "opp_score", "result", "decided_in", "has_video", "player"] + PG_NUMERIC
           + ["goal_periods", "first_assist_periods", "second_assist_periods",
              "error_periods", "penalties", "goals_allowed_periods"])
PERIOD_COLS = ["game_id", "season", "date", "season_type", "team1", "team2", "final", "decided_in",
               "has_video", "period", "team1_goals", "team2_goals", "score_after", "state_after",
               "scorers", "first_assists", "second_assists", "errors_leading_to_goal",
               "penalties", "goalies", "shootout", "video_goal_moments"]

_SCORE_VERB = re.compile(r"\bscor(?:ed|es|ing)\b", re.I)
_NOT_A_GOAL = re.compile(r"scoring (?:chance|opportunit)|attempt\w* to score|tried to score", re.I)


def _top_parts(stats: str) -> list[str]:
    """`a; b [c; d]; e` -> [a, b [c; d], e]: split on the semicolons outside brackets."""
    parts, depth, cur = [], 0, []
    for ch in stats:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == ";" and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _parse_stats(stats: str) -> tuple[dict[str, int], list[str]]:
    """One stat line -> (numeric columns, penalty names, one per penalty taken)."""
    out: dict[str, int] = {}
    penalties: list[str] = []
    for part in _top_parts(stats):
        head, _, inner = part.partition("[")
        head = head.strip()
        inner = inner.rstrip("]")
        if not inner:
            m = re.match(r"(\d+) (.+)$", head)
            if m and m.group(2) in COUNT_KEYS:
                out[COUNT_KEYS[m.group(2)]] = out.get(COUNT_KEYS[m.group(2)], 0) + int(m.group(1))
            continue
        items = [re.match(r"(\d+) (.+)$", x.strip()) for x in inner.split(";")]
        items = [(int(m.group(1)), m.group(2).strip()) for m in items if m]
        if head == "shots":
            for n, k in items:
                key = {"attempted": "shots_attempted", "on goal": "shots_on_goal",
                       "blocked": "shots_blocked", "wide": "shots_wide"}.get(k)
                if key:
                    out[key] = out.get(key, 0) + n
        elif head == "passes":
            out["passes"] = out.get("passes", 0) + sum(n for n, _ in items)
        elif head == "assists by order":
            for n, k in items:
                key = {"first assist": "first_assists", "second assist": "second_assists"}.get(
                    k.lower())
                if key:
                    out[key] = out.get(key, 0) + n
        elif head == "penalty violations":
            for n, k in items:
                penalties += [k] * n
        elif head == "shootout":
            for n, k in items:
                key = {"attempts": "shootout_attempts", "successes": "shootout_goals"}.get(k)
                if key:
                    out[key] = out.get(key, 0) + n
    return out, penalties


def _period_list(counts: dict[str, int]) -> str:
    """{'P1': 1, 'P3': 2} -> 'P1, P3x2' in period order."""
    return ", ".join(p if n == 1 else f"{p}x{n}" for p, n in sorted(counts.items(), key=_porder)
                     if n)


def _porder(item) -> tuple[int, str]:
    p = item[0] if isinstance(item, tuple) else item
    if p.startswith("P"):
        return (0, p)
    if p.startswith("OT"):
        return (1, p.rjust(4, "0"))
    return (2, p)


def _clock_s(text: object) -> int | None:
    try:
        m, s = str(text).split(":")
        return int(m) * 60 + int(s)
    except (ValueError, AttributeError):
        return None


def _mmss(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


def _mentions(sentence: str, roster: dict[str, str]) -> list[tuple[int, str]]:
    """(position, full name) for each roster player named in a sentence, by full name or by a
    surname that only one player in this game has."""
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, str]] = []
    for name in sorted(roster, key=len, reverse=True):
        for m in re.finditer(re.escape(name), sentence):
            if not any(a <= m.start() < b for a, b in taken):
                taken.append((m.start(), m.end()))
                found.append((m.start(), name))
    surnames: dict[str, list[str]] = {}
    for name in roster:
        surnames.setdefault(name.split()[-1], []).append(name)
    for surname, names in surnames.items():
        if len(names) != 1:
            continue
        for m in re.finditer(r"\b" + re.escape(surname) + r"\b", sentence):
            if not any(a <= m.start() < b for a, b in taken):
                taken.append((m.start(), m.end()))
                found.append((m.start(), names[0]))
    return sorted(found)


def _video_goal_moments(windows: dict, roster: dict[str, str]) -> dict[int, list[dict]]:
    """Per regulation period, the moments at which captions describe a goal: overlapping windows
    that describe the same goal are merged when their clocks are within 45 seconds."""
    hits: dict[int, list[tuple[int, int, str | None]]] = {}
    for w in windows.values():
        if w.get("caption_status") != "ok":
            continue
        meta = w.get("metadata") or {}
        clock = meta.get("game_clock_window") or {}
        start, end = _clock_s(clock.get("start_remaining")), _clock_s(clock.get("end_remaining"))
        period = w.get("period")
        if start is None or not isinstance(period, int):
            continue
        end = start if end is None else end
        text = " ".join(e.get("caption", "") for e in (meta.get("events") or {}).values())
        for sentence in re.split(r"(?<=[.!])\s+", text):
            verb = _SCORE_VERB.search(sentence)
            if not verb or _NOT_A_GOAL.search(sentence):
                continue
            named = [n for pos, n in _mentions(sentence, roster) if pos < verb.start()]
            hits.setdefault(period, []).append((start, end, named[-1] if named else None))
    moments: dict[int, list[dict]] = {}
    for period, items in hits.items():
        items.sort(key=lambda h: -h[0])
        groups: list[list[tuple[int, int, str | None]]] = []
        for h in items:
            if groups and groups[-1][-1][0] - h[0] <= 45:
                groups[-1].append(h)
            else:
                groups.append([h])
        for g in groups:
            names: dict[str, int] = {}
            for _s, _e, n in g:
                if n:
                    names[n] = names.get(n, 0) + 1
            moments.setdefault(period, []).append({
                "from": max(h[0] for h in g), "to": min(h[1] for h in g),
                "names": sorted(names, key=lambda n: -names[n])})
    return moments


class Scoresheet(FlatTables):
    """FlatTables plus two tables built from the official statistics: one row per player-game with
    a column per stat, and one row per game-period with its scoring, penalties, running score and
    the caption goal moments checked against it."""

    name = "flat_tables_scoresheet"

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        yield from super().derive(records)
        root = Path(self.build_dir) / TREE
        out = Writer(root)
        games = []
        for game in self.corpus.games():
            info = game.info
            games.append((str(info.get("date", "")), game.game_id, game, info))
        games.sort(key=lambda g: (g[0], g[1]))
        agree = moments_total = 0
        for date, game_id, game, info in games:
            a, m = self._game(out, game, info)
            agree, moments_total = agree + a, moments_total + m
        out.close()
        self.notes["scoresheet_tables"] = dict(sorted(out.rows.items()))
        self.notes["video_goal_moments"] = {"total": moments_total, "name_agrees": agree}
        readme = root / "README.txt"
        readme.write_text(readme.read_text() + self._readme_scoresheet(out))

    def _game(self, out: Writer, game, info: dict) -> tuple[int, int]:
        files = game.files
        season, game_id = game.season, game.game_id
        date, stype = str(info.get("date", "")), info.get("season_type", "")
        t1, t2 = info.get("team1", ""), info.get("team2", "")
        s1, s2 = info.get("team1_score", ""), info.get("team2_score", "")

        # per player per period
        per: dict[tuple[str, str], dict[str, dict]] = {}     # (team, player) -> period -> stats
        pens: dict[tuple[str, str], list[tuple[str, str]]] = {}
        periods: list[str] = []
        pfile = files.get("game_stat_player")
        if pfile is not None and pfile.is_file():
            for period, team, line in _sections(pfile.read_text()):
                player, sep, stats = line.partition(": ")
                if not sep or not team:
                    continue
                if period not in periods:
                    periods.append(period)
                values, penalties = _parse_stats(stats)
                slot = per.setdefault((team, player), {}).setdefault(period, {})
                for k, v in values.items():
                    slot[k] = slot.get(k, 0) + v
                pens.setdefault((team, player), []).extend((period, p) for p in penalties)
        tfile = files.get("game_stat_team")
        team_goals: dict[str, dict[str, int]] = {}
        team_so: dict[str, dict[str, int]] = {}
        if tfile is not None and tfile.is_file():
            for period, _t, line in _sections(tfile.read_text()):
                team, sep, stats = line.partition(": ")
                if not sep:
                    continue
                if period not in periods:
                    periods.append(period)
                values, _p = _parse_stats(stats)
                team_goals.setdefault(period, {})[team] = values.get("goals", 0)
                if "shootout_attempts" in values:
                    team_so[team] = values
        periods.sort(key=_porder)
        decided = ("SO" if "SO" in periods else
                   "OT" if any(p.startswith("OT") for p in periods) else "REG")

        clips = files.get("clips_metadata")
        windows = {}
        if clips is not None and clips.is_file():
            windows = json.loads(clips.read_text()).get("windows") or {}
        has_video = "yes" if windows else "no"
        roster = {player: team for team, player in per}
        moments = _video_goal_moments(windows, roster) if windows else {}

        score = {t1: s1, t2: s2}
        opponent = {t1: t2, t2: t1}
        for (team, player), by_period in per.items():
            total: dict[str, int] = {}
            for vals in by_period.values():
                for k, v in vals.items():
                    total[k] = total.get(k, 0) + v
            total["points"] = total.get("goals", 0) + total.get("assists", 0)
            taken = pens.get((team, player), [])
            total["penalties_taken"] = len(taken)
            ts, os_ = score.get(team, ""), score.get(opponent.get(team, ""), "")
            result = ""
            if isinstance(ts, int) and isinstance(os_, int):
                result = "W" if ts > os_ else "L" if ts < os_ else "T"

            def by(key: str) -> str:
                return _period_list({p: v.get(key, 0) for p, v in by_period.items()})

            out.row(f"player_games/{season}.tsv", PG_COLS,
                    [game_id, season, date, stype, team, opponent.get(team, ""), ts, os_, result,
                     decided, has_video, player]
                    + [total.get(k, 0) for k in PG_NUMERIC]
                    + [by("goals"), by("first_assists"), by("second_assists"),
                       by("errors_leading_to_goal"),
                       "; ".join(f"{p} {k}" for p, k in sorted(taken, key=_porder)),
                       by("goalie_goals_allowed")])

        # per period of the game
        run = {t1: 0, t2: 0}
        agree = n_moments = 0
        for period in periods:
            g1 = team_goals.get(period, {}).get(t1, 0)
            g2 = team_goals.get(period, {}).get(t2, 0)
            if period != "SO":
                run[t1] += g1
                run[t2] += g2
            lead = run[t1] - run[t2]
            state = ("tied" if lead == 0 else
                     f"{t1} lead by {lead}" if lead > 0 else f"{t2} lead by {-lead}")

            def names(key: str) -> str:
                cells = []
                for (team, player), by_period in sorted(per.items()):
                    n = by_period.get(period, {}).get(key, 0)
                    if n:
                        cells.append(f"{player} ({team}){'' if n == 1 else f' x{n}'}")
                return "; ".join(cells)

            penalties = "; ".join(f"{player} ({team}) {k}"
                                  for (team, player), taken in sorted(pens.items())
                                  for p, k in taken if p == period)
            goalies = "; ".join(
                f"{player} ({team}) {v.get('goalie_shots_faced', 0)} SA/"
                f"{v.get('goalie_saves', 0)} SV/{v.get('goalie_goals_allowed', 0)} GA"
                for (team, player), by_period in sorted(per.items())
                for v in [by_period.get(period, {})] if "goalie_shots_faced" in v)
            shootout = ""
            if period == "SO":
                shootout = "; ".join(f"{t}: {v.get('shootout_goals', 0)} of "
                                     f"{v.get('shootout_attempts', 0)}"
                                     for t, v in team_so.items())
            scorers_here = {player for (team, player), bp in per.items()
                            if bp.get(period, {}).get("goals", 0)}
            cells = []
            num = int(period[1:]) if period.startswith("P") and period[1:].isdigit() else None
            for mo in moments.get(num, []) if num is not None else []:
                n_moments += 1
                if mo["names"]:
                    who = mo["names"][0]
                    ok = who in scorers_here
                    agree += ok
                    tag = (f"caption says {who} ({roster.get(who, '?')}), "
                           f"{'a' if ok else 'NOT a'} {period} scorer")
                else:
                    tag = "caption names no player of this game"
                span = (_mmss(mo["from"]) if mo["from"] == mo["to"]
                        else f"{_mmss(mo['from'])}-{_mmss(mo['to'])}")
                cells.append(f"~{span} left ({tag})")
            out.row(f"game_periods/{season}.tsv", PERIOD_COLS,
                    [game_id, season, date, stype, t1, t2, f"{s1}-{s2}", decided, has_video,
                     period, g1, g2, f"{run[t1]}-{run[t2]}", state, names("goals"),
                     names("first_assists"), names("second_assists"),
                     names("errors_leading_to_goal"), penalties, goalies, shootout,
                     " | ".join(cells)])
        return agree, n_moments

    @staticmethod
    def _readme_scoresheet(out: Writer) -> str:
        lines = ["", "# Scoresheet tables (built from the official game statistics)", ""]
        groups: dict[str, list[str]] = {}
        for rel in sorted(out.rows):
            groups.setdefault(rel.split("/")[0], []).append(rel)
        for key, rels in groups.items():
            total = sum(out.rows[r] for r in rels)
            cols = "\t".join(out.columns[rels[0]])
            lines += [f"## {key} — {', '.join(rels)} ({total:,} rows)",
                      "columns (numbered for awk -F'\\t' '$N'): " + "  ".join(
                          f"{i}={c}" for i, c in enumerate(out.columns[rels[0]], 1)),
                      f"example: {out.example[rels[0]]}", ""]
        lines += [
            "Which source to trust for what:",
            "- The game statistics (game_player_stats, game_team_stats, player_games, game_periods)",
            "  are the record of WHO scored, assisted (first/second), committed the error leading",
            "  to a goal, took which penalty, faced how many shots, and in WHICH PERIOD.",
            "- Video captions are generated automatically from frames. They often attach the wrong",
            "  player's name to a play, and sometimes describe a goal the statistics do not record.",
            "  Use them for WHEN within a period and HOW a play happened, never as the source of",
            "  who scored or how many; check any name a caption gives against that period's",
            "  statistics before using it.",
            "- Within a period the statistics do not order the goals; only the captions' clocks do.",
            "",
            "Notes:",
            "- player_games: one row per player per game, all periods summed (overtime included,",
            "  shootout attempts separate). *_periods columns say in which periods, e.g. 'P1, P3x2'.",
            "  penalties lists each penalty taken as '<period> <type>'. result is the player's",
            "  team's result; decided_in is REG, OT or SO. goalie_* columns are non-zero only for",
            "  goalies. has_video says whether the game has captioned footage.",
            "- game_periods: one row per game per period (P1-P3, OT1.., SO). team1_goals/team2_goals",
            "  are goals in that period; score_after and state_after are the running score after it.",
            "  Name lists are 'Player (Team)', with ' xN' when more than one.",
            "- game_periods.video_goal_moments lists, for P1-P3, each moment at which captions",
            "  describe a goal (approximate clock remaining), and whether the name the caption gives",
            "  is one of that period's scorers in the statistics. Most caption names disagree with",
            "  the statistics, and periods often show more moments than goals: treat a moment as a",
            "  goal's time only when the counts or names line up, and as unconfirmed otherwise.",
        ]
        return "\n".join(lines) + "\n"


BUDGET_PROMPT = """# Turn Budget (Strict)
You have {max_turns} turns for this question, and every tool call uses one. Each Observation ends
with a note saying how many turns remain. The last turn has no tools at all: on it you can only
answer, from what you have already observed.
- Plan the research to fit the budget. Prefer one command that answers a whole sub-question across
  every game over many commands that each look at one game.
- Answer as soon as the evidence is sufficient; do not spend remaining turns re-checking what is
  already settled.
- When few turns remain, stop opening new lines of inquiry. Finish only the lookup the answer most
  depends on, then answer. A best answer stated from partial evidence is worth more than none.
"""

#: Replaces the harness's own last-turn warning in the model's view. The tools are withdrawn on
#: this turn, so the warning says so rather than leaving the model to discover it.
LAST_TURN_NOTE = (
    "This is your last turn and no tools are available on it. Give your final answer now, inside "
    "<answer></answer>, from the Observations you already have. State your best answer even if some "
    "of it is unconfirmed. Only if you found nothing relevant at all, say exactly "
    "<answer>I cannot find the answer in the provided documents or videos.</answer>")


def _budget_note(turn: int, max_turns: int) -> str:
    left = max_turns - turn
    if left <= 1:
        return (f"\n\n[Turn {turn} of {max_turns}. Only the answer turn is left: next turn has no "
                f"tools, so give your final answer then.]")
    if left <= 5:
        return (f"\n\n[Turn {turn} of {max_turns}: {left} turns left, the last of which is answer-only. "
                f"Stop broadening; make only the lookup your answer most depends on, or answer now.]")
    return f"\n\n[Turn {turn} of {max_turns}: {left} turns left.]"


def _strip_calls(text: str) -> str:
    """Prose without any tool-call markup the model wrote as text."""
    import re

    text = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.DOTALL)
    return re.sub(r"<function=.*?(</function>|$)", "", text, flags=re.DOTALL).strip()


class _BudgetedLoop:
    """Mixed in ahead of the family's loop: the agent sees its remaining turns after every
    Observation, and the final turn is sent without tools so it can only be an answer."""

    def call_server(self, messages):
        self._turn = getattr(self, "_turn", 0) + 1
        if self._turn < self.max_turns:
            return super().call_server(messages)

        # The last turn: tools withdrawn, and the harness warning reworded to say so.
        messages = [dict(m) for m in messages]
        for message in reversed(messages):
            if message.get("role") == "user":
                if "last turn" in str(message.get("content", "")):
                    message["content"] = LAST_TURN_NOTE
                break
        schemas, self.schemas = self.schemas, []
        try:
            reply = super().call_server(messages)
        finally:
            self.schemas = schemas
        if reply.get("content") == SERVER_UNAVAILABLE:
            # A server that will not take a request without tools must not turn the question into
            # an infrastructure failure: ask as before, and keep only what was said.
            reply = super().call_server(messages)
        content = reply.get("content", "")
        if content.startswith("\x00"):            # unreachable or silent: the loop's own sentinels
            return reply
        if parsing.is_termination(content):
            return Reply(content=content, calls=[], finish_reason=reply.get("finish_reason"),
                         usage=reply.get("usage"), reasoning=reply.get("reasoning", ""))
        # No <answer> tags: whatever the model concluded is still the answer, so it is wrapped
        # rather than discarded. Prose first; the end of its reasoning when it wrote none.
        text = _strip_calls(content)
        if not text:
            text = _strip_calls(reply.get("reasoning", ""))[-1500:].strip()
        text = text or parsing.NO_ANSWER_PHRASE
        return Reply(content=f"<answer>{text}</answer>", calls=[], finish_reason="stop",
                     usage=reply.get("usage"), reasoning=reply.get("reasoning", ""))

    def _call_tool(self, call):
        result = super()._call_tool(call)
        result["output"] = str(result.get("output", "")) + _budget_note(
            getattr(self, "_turn", 0), self.max_turns)
        return result


# ---------------------------------------------------------------------------------------------
# A query tool over the same tables.
#
# Every table above is one fact per row, but a shell can only join them one grep at a time: a
# question like "which skater scored three goals against the same goalie in two games" becomes a
# loop over candidates, one turn each, with awk column numbers to get right on every step. The same
# tables loaded into SQLite, with typed columns, make each such step one query, with joins,
# grouping, ranking (window functions) and intermediate results (WITH) in a single turn. Nothing
# about the build changes: the database is made at query time from the build's own TSV files.
# ---------------------------------------------------------------------------------------------

import csv
import hashlib
import sqlite3
import tempfile
import threading
import time

from evosearch.tools.base import Tool, ToolError

SQL_VERSION = "sql-tables-v4-goal-links"
SQL_TIMEOUT_S = 30
SQL_MAX_ROWS = 200
SQL_MAX_CHARS = 20_000

#: Columns that hold identifiers: kept as text however numeric they look.
ID_COLUMNS = {"game_id", "player_id", "team_id", "window_id"}
#: Tables whose packed `stats` string is also given one numeric column per stat.
EXPLODED = ("game_player_stats", "game_team_stats")
EXPLODE_COLS = PG_NUMERIC + ["penalties"]

_INT = re.compile(r"-?\d+\Z")
_FLOAT = re.compile(r"-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?\Z")
_DB_GUARD = threading.Lock()
_DB_PATHS: dict[str, str] = {}
_MEMORY: dict[str, sqlite3.Connection] = {}
_MEMORY_LOCK = threading.Lock()


def _tsv_tables(root: Path) -> dict[str, list[tuple[str | None, Path]]]:
    """table name -> [(season or None, file)]: a top-level `x.tsv` is table `x`; a directory of
    per-season files `x/<season>.tsv` is table `x`, with the season taken from each file name."""
    found: dict[str, list[tuple[str | None, Path]]] = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix == ".tsv":
            found[path.stem] = [(None, path)]
        elif path.is_dir():
            files = sorted(path.glob("*.tsv"))
            if files:
                found[path.name] = [(f.stem, f) for f in files]
    return found


def _explode(stats: str) -> list[object]:
    values, penalties = _parse_stats(stats)
    values["points"] = values.get("goals", 0) + values.get("assists", 0)
    values["penalties_taken"] = len(penalties)
    return [values.get(k, 0) for k in PG_NUMERIC] + ["; ".join(penalties)]


def _load_table(conn: sqlite3.Connection, name: str,
                files: list[tuple[str | None, Path]]) -> None:
    header: list[str] | None = None
    rows: list[list[object]] = []
    for season, path in files:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            cols = next(reader, None)
            if not cols:
                continue
            add_season = season is not None and "season" not in cols
            explode = name in EXPLODED and "stats" in cols
            stats_at = cols.index("stats") if explode else -1
            if header is None:
                header = (cols + (["season"] if add_season else [])
                          + (EXPLODE_COLS if explode else []))
            for row in reader:
                row = (row + [""] * len(cols))[:len(cols)]
                extra: list[object] = [season] if add_season else []
                if explode:
                    extra += _explode(row[stats_at])
                rows.append(row + extra)
    if header is None:
        return
    types = []
    for i, col in enumerate(header):
        values = [r[i] for r in rows if r[i] != "" and r[i] is not None]
        if col in ID_COLUMNS or not values:
            types.append("TEXT")
        elif all(isinstance(v, int) or _INT.match(str(v)) for v in values):
            types.append("INTEGER")
        elif all(isinstance(v, (int, float)) or _FLOAT.match(str(v)) for v in values):
            types.append("REAL")
        else:
            types.append("TEXT")
    cast = {"INTEGER": int, "REAL": float}
    for r in rows:
        for i, t in enumerate(types):
            if t in cast:
                r[i] = None if r[i] == "" or r[i] is None else cast[t](r[i])
            elif r[i] is None:
                r[i] = ""
    conn.execute(f'CREATE TABLE "{name}" ('
                 + ", ".join(f'"{c}" {t}' for c, t in zip(header, types)) + ")")
    conn.executemany(f'INSERT INTO "{name}" VALUES ({",".join("?" * len(header))})', rows)
    for col in ("game_id", "player", "team"):
        if col in header:
            conn.execute(f'CREATE INDEX "{name}_{col}" ON "{name}" ("{col}")')


# ---------------------------------------------------------------------------------------------
# A goal ledger: one row per goal, reconstructed from the per-period statistics.
#
# The statistics say, per player and period, how many goals, first and second assists, errors
# leading to a goal and goals allowed each player had, but not which of them belong to the same
# goal. Many questions are about single goals (who set up whose goal, who was at fault on it, which
# goalie it beat, whether it tied the game or won it). Within one team-period the per-player counts
# constrain the answer: an assister cannot assist his own goal, a second assist needs a first, a goal
# by a team's only scorer in a period carries all of that period's credits. Enumerating every
# assignment the counts allow and keeping what all of them agree on gives each goal the links the
# record determines, and the options it leaves open where it does not. Goal order inside a period is
# not recorded, so the score situation of a goal is filled in only when every order the period's
# goals could have come in gives the same one.
# ---------------------------------------------------------------------------------------------

import itertools
from collections import Counter, defaultdict

GOAL_COLS = ["game_id", "season", "date", "season_type", "team", "opponent", "period", "scorer",
             "team_goals_in_period", "first_assist", "second_assist", "assists_determined",
             "assist_options", "goalie", "goalie_determined", "goalie_options", "at_fault",
             "at_fault_determined", "at_fault_options", "score_before", "score_after", "effect",
             "effect_determined", "effect_options", "game_winning_goal", "clock_remaining",
             "game_second", "order_in_period", "timing", "caption_goal_text", "team_final",
             "opp_final", "result", "decided_in", "has_video"]
_ENUM_CAP = 20_000


def _assist_groups(scorers: list[str], firsts: list[str],
                   seconds: list[str]) -> dict[str, tuple[bool, list, set, set]]:
    """scorer -> (determined, [(first, second)] per goal of his, possible firsts, possible
    seconds), from every way the period's first and second assists can be spread over its goals."""
    k = len(scorers)
    seen: set = set()
    tried = 0
    if len(firsts) <= k and len(seconds) <= len(firsts):
        for fslots in itertools.permutations(range(k), len(firsts)):
            fa: list = [None] * k
            if any(scorers[g] == n for n, g in zip(firsts, fslots)):
                continue
            for n, g in zip(firsts, fslots):
                fa[g] = n
            have = [g for g in range(k) if fa[g]]
            for sslots in itertools.permutations(have, len(seconds)):
                tried += 1
                if any(scorers[g] == n or fa[g] == n for n, g in zip(seconds, sslots)):
                    continue
                sa: list = [None] * k
                for n, g in zip(seconds, sslots):
                    sa[g] = n
                groups: dict[str, list] = defaultdict(list)
                for g in range(k):
                    groups[scorers[g]].append((fa[g] or "none", sa[g] or "none"))
                seen.add(tuple(sorted((s, tuple(sorted(v))) for s, v in groups.items())))
                if tried > _ENUM_CAP:
                    break
            if tried > _ENUM_CAP:
                break
    out = {}
    for s in dict.fromkeys(scorers):
        n = scorers.count(s)
        options = {dict(a)[s] for a in seen}
        if len(options) == 1 and tried <= _ENUM_CAP:
            pairs = list(next(iter(options)))
            out[s] = (True, pairs, {p[0] for p in pairs}, {p[1] for p in pairs})
        else:
            pf = {p[0] for o in options for p in o} or set(firsts) | {"none"}
            ps = {p[1] for o in options for p in o} or set(seconds) | {"none"}
            out[s] = (False, [("?", "?")] * n, pf, ps)
    return out


def _effect(us: int, them: int) -> str:
    if us + 1 == them:
        return "tying"
    if us == them:
        return "go-ahead"
    return "extends lead" if us > them else "cuts deficit"


def _situations(run: dict[str, int], counts: dict[str, int],
                groups: dict[str, list[str]]) -> dict[tuple[str, str], tuple]:
    """(team, scorer) -> (score_before per goal or None, effect per goal or None, possible
    effects), over every order in which the period's goals could have come: a value is given only
    when every order gives the same one to this scorer's goals."""
    teams = list(counts)
    n = sum(counts.values())
    seen: dict[tuple[str, str], dict[str, set]] = defaultdict(lambda: defaultdict(set))
    if len(teams) == 1:
        orders = [[teams[0]] * n]
    else:
        a, b = teams
        orders = ([a if i in pos else b for i in range(n)]
                  for pos in itertools.combinations(range(n), counts[a]))
    for order in orders:
        score = dict(run)
        slots: dict[str, list] = defaultdict(list)
        for t in order:
            o = next(x for x in score if x != t)
            slots[t].append((f"{score[t]}-{score[o]}", _effect(score[t], score[o])))
            score[t] += 1
        for t, names in groups.items():
            several = len(set(names)) > 1
            for s in set(names):
                c = names.count(s)
                for j, field in enumerate(("before", "effect")):
                    values = [slot[j] for slot in slots[t]]
                    if not several:          # all of the team's goals in this period are his
                        seen[(t, s)][field].add(tuple(sorted(values)))
                    elif len(set(values)) == 1:
                        seen[(t, s)][field].add(tuple(values[:c]))
                    else:
                        seen[(t, s)][field].add(None)
                seen[(t, s)]["options"].update(slot[1] for slot in slots[t])
    out = {}
    for key, fields in seen.items():
        known = [next(iter(fields[f])) if len(fields[f]) == 1 else None
                 for f in ("before", "effect")]
        out[key] = (known[0], known[1], fields["options"])
    return out


def _read_rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        cols = next(reader, None) or []
        for row in reader:
            yield dict(zip(cols, row + [""] * len(cols)))


# ---------------------------------------------------------------------------------------------
# A clock for each goal, from the caption goal moments.
#
# The statistics do not order the goals inside a period; the captions do carry a game clock, and a
# caption that describes a goal falls close to the real goal time, but the names captions give are
# mostly wrong, and periods often show goal moments that are not goals. Two things the captions get
# right far more often than names: which side a moment favours (players named as scorer or assister
# count for their team, players named as at fault and goalies for the other), and the restart that
# follows a real goal (the next captioned window opens with a faceoff at centre ice). For every
# regulation period the goal moments are matched to that period's official goals: the choice of
# moments and of their teams that fits the per-team goal counts best (restart first, then team
# evidence) fixes the order of the period's goals by team and gives each a clock. A scorer's goal
# takes a slot's clock when the period's counts leave only one slot for it (or a caption names him
# at that slot); otherwise the slots he could have are listed.
# ---------------------------------------------------------------------------------------------

_GOAL_SENT = re.compile(r"\bscor(?:ed|es|ing)\b|\berrors?\b[^.]*\bgoal\b|\b(?:first|second) assist",
                        re.I)
_GOAL_WORD = re.compile(r"\bscor(?:ed|es|ing)\b|\bgoal\b", re.I)
_NOT_GOAL = re.compile(r"scoring (?:chance|opportunit)|(?:attempt|tr(?:y|ie)|look)\w* to score",
                       re.I)
_CLAUSE = re.compile(r",\s+|;\s+|\bwhile\b")
_FACEOFF = re.compile(r"\bface", re.I)
_CENTRE = re.compile(r"Neutral Zone")
RESTART_BONUS = 5.0
NAMED_BONUS = 1.0
MERGE_S = 20
_SLOT_CAP = 5_000


def _clock_pair(text: str) -> tuple[int | None, int | None]:
    start, _, end = str(text).partition("-")
    s, e = _clock_s(start), _clock_s(end)
    return s, (s if e is None else e)


def _caption_goal_windows(tables: dict) -> dict[str, list[tuple]]:
    """game -> [(period number, clock start, clock end, caption, restart follows)] for every
    captioned window that describes a goal; restart is whether the next captioned window of the
    same period opens with a centre-ice faceoff."""
    found: dict[str, list[tuple]] = defaultdict(list)
    for _s, path in tables.get("video", []):
        pending = None                                   # (game, period, item) awaiting next window
        for r in _read_rows(path):
            caption = r.get("caption", "")
            if caption.startswith("[no caption"):
                continue
            game, period = r.get("game_id", ""), r.get("period", "")
            if pending is not None:
                if (pending[0], pending[1]) == (game, period):
                    head = caption[:200]
                    pending[2][4] = bool(_FACEOFF.search(head) and _CENTRE.search(head))
                pending = None
            if not _GOAL_SENT.search(caption):
                continue
            num = period[1:] if period.startswith("P") else ""
            start, end = _clock_pair(r.get("clock_remaining", ""))
            if not num.isdigit() or start is None:
                continue
            item = [int(num), start, end, caption, False]
            found[game].append(item)
            pending = (game, period, item)
    return found


def _mentions_in(text: str, names: dict[str, str]) -> list[str]:
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, str]] = []
    for name in sorted(names, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(name) + r"\b", text):
            if not any(a <= m.start() < b for a, b in taken):
                taken.append((m.start(), m.end()))
                found.append((m.start(), name))
    return [n for _p, n in sorted(found)]


def _goal_moments(windows: list[tuple], names: dict[str, str], full: dict[str, str],
                  goalies: set[str]) -> dict[int, list[dict]]:
    """period -> goal moments in clock order. names maps every way a player of this game can be
    named (full name, or a surname no one else in the game has) to his full name; full maps the
    full name to his team."""
    teams = sorted(set(full.values()))
    other = {t: next((x for x in teams if x != t), None) for t in teams}
    hits: dict[int, list[dict]] = defaultdict(list)
    for period, start, end, caption, restart in windows:
        sents = [s for s in re.split(r"(?<=[.!])\s+", caption)
                 if _GOAL_SENT.search(s) and not _NOT_GOAL.search(s)]
        if not sents or not any(_GOAL_WORD.search(s) for s in sents):
            continue
        votes: Counter = Counter()
        scorers: list[str] = []
        for s in sents:
            verb = re.search(r"\bscor(?:ed|es|ing)\b", s, re.I)
            if verb:
                before = _mentions_in(s[:verb.start()], names)
                if before:
                    scorers.append(names[before[-1]])
            for clause in _CLAUSE.split(s):
                fault = re.search(r"\berror", clause, re.I) is not None
                assist = re.search(r"assist", clause, re.I) is not None
                for alias in _mentions_in(clause, names):
                    player = names[alias]
                    team = full[player]
                    side = other.get(team) if fault or (player in goalies and not assist) else team
                    if side:
                        votes[side] += 1
        hits[period].append({"from": start, "to": end, "votes": votes, "scorers": scorers,
                             "restart": restart, "text": " ".join(sents)})
    out: dict[int, list[dict]] = {}
    for period, items in hits.items():
        items.sort(key=lambda h: -h["from"])
        groups: list[list[dict]] = []
        for h in items:
            if groups and groups[-1][-1]["from"] - h["from"] <= MERGE_S:
                groups[-1].append(h)
            else:
                groups.append([h])
        moments = []
        for g in groups:
            votes = Counter()
            for h in g:
                votes.update(h["votes"])
            moments.append({"from": g[0]["from"], "votes": votes,
                            "scorers": [n for h in g for n in h["scorers"]],
                            "restart": any(h["restart"] for h in g),
                            "text": " / ".join(h["text"] for h in g)})
        out[period] = moments
    return out


def _align(counts: dict[str, int], moments: list[dict],
           scorers: dict[str, list[str]]) -> list[tuple[int, str]] | None:
    """The period's goal moments matched to its official goals: [(moment index, team)] in clock
    order, or None when the captions show fewer goal moments than goals or do not single out one
    order of teams."""
    teams = list(counts)
    k = sum(counts.values())
    if k == 0 or len(moments) < k or k > 10:
        return None

    def side(m: dict, team: str) -> float:
        named = NAMED_BONUS if any(n in scorers.get(team, ()) for n in m["scorers"]) else 0.0
        return named + m["votes"][team] - sum(v for t, v in m["votes"].items() if t != team)

    scored: list[tuple[float, tuple]] = []
    tried = 0
    for subset in itertools.combinations(range(len(moments)), k):
        base = sum(RESTART_BONUS if moments[i]["restart"] else 0.0 for i in subset)
        if len(teams) == 1:
            labelings = [tuple((i, teams[0]) for i in subset)]
        else:
            a, b = teams
            labelings = [tuple((i, a if i in pick else b) for i in subset)
                         for pick in itertools.combinations(subset, counts[a])]
        for lab in labelings:
            tried += 1
            scored.append((base + sum(side(moments[i], t) for i, t in lab), lab))
        if tried > _SLOT_CAP:
            return None
    scored.sort(key=lambda s: -s[0])
    best = scored[0]
    order = tuple(t for _i, t in best[1])
    rival = next((s for s in scored[1:] if tuple(t for _i, t in s[1]) != order), None)
    if rival is not None and best[0] - rival[0] < 1:
        return None
    return list(best[1])


def _slot_options(slots: list[int], names: list[str], links: dict[int, str]) -> list[tuple]:
    """Every distinct way the team's scorers (a multiset) can fill its slots, keeping the caption
    links when some assignment honours them all."""
    distinct = dict.fromkeys(itertools.islice(itertools.permutations(names), _SLOT_CAP))
    perms = [dict(zip(slots, p)) for p in distinct]
    kept = [p for p in perms if all(p[j] == n for j, n in links.items() if j in p)]
    return kept or perms


def _aligned(run: dict[str, int], seq: list[str], clocks: list[int], texts: list[str],
             scorers: dict[str, list[str]], links: dict[int, str]) -> tuple[dict, dict]:
    """With the period's order of teams fixed: (team, scorer) -> per-goal values, and slot ->
    possible scorers. Values per goal are (clock, order, score before, effect, caption text);
    a field is None where the scorer's slots are not fixed and it differs between them."""
    score = dict(run)
    before, effect = [], []
    for t in seq:
        o = next(x for x in score if x != t)
        before.append(f"{score[t]}-{score[o]}")
        effect.append(_effect(score[t], score[o]))
        score[t] += 1
    out: dict[tuple[str, str], dict] = {}
    possible: dict[int, set[str]] = {}
    for team, names in scorers.items():
        if not names:
            continue
        slots = [j for j, t in enumerate(seq) if t == team]
        options = _slot_options(slots, names, links)
        for j in slots:
            possible[j] = {p[j] for p in options}
        for s in set(names):
            ways = {tuple(sorted(j for j, n in p.items() if n == s)) for p in options}
            if len(ways) == 1:
                mine = next(iter(ways))
                out[(team, s)] = {"slots": mine, "fixed": True, "effect_options": set(),
                                  "before": [before[j] for j in mine],
                                  "effect": [effect[j] for j in mine]}
            else:
                cand = sorted({j for w in ways for j in w})
                eff = {tuple(effect[j] for j in w) for w in ways}
                bef = {tuple(before[j] for j in w) for w in ways}
                out[(team, s)] = {"slots": cand, "fixed": False,
                                  "effect_options": {effect[j] for j in cand},
                                  "before": list(next(iter(bef))) if len(bef) == 1 else None,
                                  "effect": list(next(iter(eff))) if len(eff) == 1 else None}
    for v in out.values():
        v["clock"] = [clocks[j] for j in v["slots"]]
        v["text"] = [texts[j] for j in v["slots"]]
    return out, possible


def _goal_rows(root: Path) -> Iterator[list[object]]:
    tables = _tsv_tables(root)
    if "games" not in tables or "game_player_stats" not in tables:
        return
    games = {r["game_id"]: r for _s, f in tables["games"] for r in _read_rows(f)}
    # game -> period -> team -> player -> parsed stats
    stats: dict[str, dict[str, dict[str, dict[str, dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict)))
    for _s, f in tables["game_player_stats"]:
        for r in _read_rows(f):
            if r.get("team"):
                values, _pen = _parse_stats(r.get("stats", ""))
                stats[r["game_id"]][r["period"]][r["team"]][r["player"]] = values
    captions = _caption_goal_windows(tables)
    for game_id, by_period in stats.items():
        g = games.get(game_id)
        if g is None:
            continue
        t1, t2 = g.get("team1", ""), g.get("team2", "")
        try:
            final = {t1: int(g.get("team1_score", "")), t2: int(g.get("team2_score", ""))}
        except ValueError:
            continue
        periods = sorted(by_period, key=_porder)
        decided = ("SO" if "SO" in periods else
                   "OT" if any(p.startswith("OT") for p in periods) else "REG")
        has_video = "yes" if str(g.get("video_windows", "0")) not in ("", "0") else "no"
        winner = (t1 if final[t1] > final[t2] else t2 if final[t2] > final[t1] else None)
        loser = (t2 if winner == t1 else t1) if winner else None

        # who can be named in this game's captions, and the goal moments they describe
        full: dict[str, str] = {}
        goalies: set[str] = set()
        for teams in by_period.values():
            for team, players in teams.items():
                for player, v in players.items():
                    full[player] = team
                    if "goalie_shots_faced" in v or "goalie_saves" in v:
                        goalies.add(player)
        names = {n: n for n in full}
        by_surname: dict[str, set[str]] = defaultdict(set)
        for n in full:
            by_surname[n.split()[-1]].add(n)
        for surname, owners in by_surname.items():
            if len(owners) == 1 and surname not in names:
                names[surname] = next(iter(owners))
        moments = (_goal_moments(captions.get(game_id, []), names, full, goalies)
                   if game_id in captions else {})

        rows: list[dict] = []
        run = {t1: 0, t2: 0}
        clocked: dict[str, tuple[list[str], dict[int, set[str]], int]] = {}
        for period in periods:
            if period == "SO":
                continue
            teams = by_period[period]
            scorers = {t: [p for p, v in teams.get(t, {}).items()
                           for _ in range(v.get("goals", 0))] for t in (t1, t2)}
            counts = {t: len(s) for t, s in scorers.items() if s}
            if not counts:
                continue
            num = int(period[1:]) if period.startswith("P") and period[1:].isdigit() else None
            period_moments = moments.get(num, []) if num is not None else []
            match = _align(counts, period_moments, scorers) if period_moments else None
            aligned: dict = {}
            if match is not None:
                seq = [t for _i, t in match]
                clocks = [period_moments[i]["from"] for i, _t in match]
                texts = [period_moments[i]["text"] for i, _t in match]
                links: dict[int, str] = {}
                for j, (i, t) in enumerate(match):
                    named = {n for n in period_moments[i]["scorers"] if n in scorers[t]}
                    if len(named) == 1:
                        links[j] = next(iter(named))
                aligned, possible = _aligned(run, seq, clocks, texts,
                                             {t: scorers[t] for t in counts}, links)
                clocked[period] = (seq, possible, num)
                situ = {}
            elif sum(counts.values()) <= 12:
                situ = _situations(run, counts, {t: scorers[t] for t in counts})
            else:
                situ = {}
            timing = ("aligned" if match is not None else
                      "not aligned" if period_moments else
                      "no caption goal moment" if num is not None and has_video == "yes" else
                      "no video" if num is not None else "overtime (no video)")
            for team in counts:
                opp = t2 if team == t1 else t1
                mine, theirs = teams.get(team, {}), teams.get(opp, {})
                k = counts[team]
                firsts = [p for p, v in mine.items() for _ in range(v.get("first_assists", 0))]
                seconds = [p for p, v in mine.items() for _ in range(v.get("second_assists", 0))]
                links_ = _assist_groups(scorers[team], firsts, seconds)
                errors = Counter({p: v.get("errors_leading_to_goal", 0) for p, v in theirs.items()
                                  if v.get("errors_leading_to_goal", 0)})
                allowed = [p for p, v in theirs.items()
                           for _ in range(v.get("goalie_goals_allowed", 0))]
                allowed = (allowed + ["empty net"] * max(0, k - len(allowed)))[:k]
                one_group = len(set(scorers[team])) == 1
                for s in dict.fromkeys(scorers[team]):
                    c = scorers[team].count(s)
                    det, pairs, pf, ps = links_[s]
                    al = aligned.get((team, s))
                    clock = ["?"] * c
                    order = ["?"] * c
                    text = [""] * c
                    if al is not None:
                        befores, effects, effs = al["before"], al["effect"], al["effect_options"]
                        if al["fixed"]:
                            clock = [_mmss(x) for x in al["clock"]]
                            order = [str(j + 1) for j in al["slots"]]
                            text = list(al["text"])
                        else:
                            clock = [" | ".join(_mmss(x) for x in al["clock"])] * c
                            order = [" | ".join(str(j + 1) for j in al["slots"])] * c
                    else:
                        befores, effects, effs = situ.get((team, s), (None, None, set()))
                    befores, edet = befores or ["?"] * c, effects is not None
                    effects = effects or ["?"] * c
                    if len(set(allowed)) == 1:
                        goalies_, goalie_det = allowed[:c], True
                    elif one_group:     # his goals are the period's goals: the multiset is known
                        goalies_, goalie_det = sorted(allowed), True
                    else:
                        goalies_, goalie_det = ["?"] * c, False
                    for i in range(c):
                        fault_det = k == 1
                        game_second = ""
                        if num is not None and _clock_s(clock[i]) is not None:
                            game_second = (num - 1) * 1200 + 1200 - _clock_s(clock[i])
                        rows.append({
                            "team": team, "opponent": opp, "period": period, "scorer": s,
                            "k": k, "first": pairs[i][0], "second": pairs[i][1],
                            "assists_determined": "yes" if det else "no",
                            "assist_options": "" if det else (
                                "first: " + " | ".join(sorted(pf)) + "; second: "
                                + " | ".join(sorted(ps))),
                            "goalie": goalies_[i],
                            "goalie_determined": "yes" if goalie_det else "no",
                            "goalie_options": "" if goalie_det
                            else " | ".join(sorted(set(allowed))),
                            "at_fault": ", ".join(f"{p}{'' if n == 1 else f' x{n}'}"
                                                  for p, n in sorted(errors.items()))
                            or "none" if fault_det else "?",
                            "at_fault_determined": "yes" if fault_det else "no",
                            "at_fault_options": "" if fault_det else " | ".join(sorted(errors)),
                            "before": befores[i], "effect": effects[i],
                            "effect_determined": "yes" if edet else "no",
                            "effect_options": "" if edet else " | ".join(sorted(effs)),
                            "clock": clock[i], "order": order[i], "game_second": game_second,
                            "timing": timing, "text": text[i][:600],
                        })
            for t, n in counts.items():
                run[t] += n
        # the game-winning goal: the winner's goal that took it one past the loser's final total
        gw: dict[int, str] = {}
        if winner and decided != "SO":
            need, seen = final[loser] + 1, 0
            for period in periods:
                mine = [i for i, r in enumerate(rows) if r["period"] == period
                        and r["team"] == winner]
                if seen + len(mine) >= need:
                    names_ = {rows[i]["scorer"] for i in mine}
                    if period in clocked and len(names_) > 1:
                        seq, possible, _num = clocked[period]
                        slots = [j for j, t in enumerate(seq) if t == winner]
                        slot = slots[need - seen - 1]
                        who = possible.get(slot, set())
                        for i in mine:
                            if rows[i]["scorer"] in who:
                                gw[i] = "possible" if len(who) > 1 else "no"
                        if len(who) == 1:
                            exact = [i for i in mine if rows[i]["scorer"] in who
                                     and rows[i]["order"] == str(slot + 1)]
                            pick = exact[0] if exact else next(
                                i for i in mine if rows[i]["scorer"] in who)
                            gw[pick] = "yes"
                    elif len(names_) == 1:
                        gw[mine[0]] = "yes"
                    else:
                        for i in mine:
                            gw[i] = "possible"
                    break
                seen += len(mine)
        for i, r in enumerate(rows):
            team, opp = r["team"], r["opponent"]
            result = ("W" if final[team] > final[opp] else "L" if final[team] < final[opp]
                      else "T")
            after = "?"
            if r["before"] != "?":
                us, them = (int(x) for x in r["before"].split("-"))
                after = f"{us + 1}-{them}"
            yield [game_id, g.get("season", ""), g.get("date", ""), g.get("season_type", ""),
                   team, opp, r["period"], r["scorer"], r["k"], r["first"], r["second"],
                   r["assists_determined"], r["assist_options"], r["goalie"],
                   r["goalie_determined"], r["goalie_options"], r["at_fault"],
                   r["at_fault_determined"], r["at_fault_options"], r["before"], after,
                   r["effect"], r["effect_determined"], r["effect_options"],
                   gw.get(i, "no"), r["clock"], r["game_second"], r["order"], r["timing"],
                   r["text"], final[team], final[opp], result, decided, has_video]


def _load_goals(conn: sqlite3.Connection, root: Path) -> None:
    rows = list(_goal_rows(root))
    if not rows:
        return
    ints = {"team_goals_in_period", "team_final", "opp_final", "game_second"}
    conn.execute('CREATE TABLE "goals" ('
                 + ", ".join(f'"{c}" {"INTEGER" if c in ints else "TEXT"}' for c in GOAL_COLS)
                 + ")")
    conn.executemany(f'INSERT INTO "goals" VALUES ({",".join("?" * len(GOAL_COLS))})',
                     [[str(v) if c not in ints else (None if v == "" else v)
                       for c, v in zip(GOAL_COLS, r)]
                      for r in rows])
    for col in ("game_id", "scorer", "team"):
        conn.execute(f'CREATE INDEX "goals_{col}" ON "goals" ("{col}")')


# ---------------------------------------------------------------------------------------------
# Link counts: how many of a scorer's goals each partner had a hand in, as bounds.
#
# A goal row can only say '?' when its period's counts allow several assignments, yet questions
# that count across goals ("on how many of X's goals did Y assist / err / play in goal") often do
# not need the per-goal answer: when a scorer's goals are all of his team's goals in a period, every
# error and assist of the period is his, whatever the pairing; when an assister had two first
# assists among three goals, at least one of them is on any scorer's pair of goals. For each
# scorer's goals in one team-period and each partner and role, the count of those goals on which
# the partner had that role is bounded over every assignment the period's counts allow (min, max)
# and averaged over them (expected). Summing min and max over periods and games bounds any
# cross-game count; summing expected ranks partners when the bounds overlap.
# ---------------------------------------------------------------------------------------------

LINK_COLS = ["game_id", "season", "date", "season_type", "team", "opponent", "period", "scorer",
             "scorer_goals_in_period", "team_goals_in_period", "role", "partner", "partner_team",
             "min_goals", "max_goals", "expected_goals", "determined", "result", "decided_in",
             "has_video"]


def _assist_link_counts(scorers: list[str], firsts: list[str], seconds: list[str]
                        ) -> dict[tuple[str, str, str], tuple[int, int, float]] | None:
    """(scorer, role, partner) -> (min, max, mean) over every distinct assignment of the period's
    first and second assists to its goals; roles first_assist, second_assist, assist (either);
    partner 'none' under first_assist / second_assist counts goals without that assist. None when
    the counts admit no assignment or there are too many to enumerate."""
    k = len(scorers)
    if len(firsts) > k or len(seconds) > len(firsts):
        return None
    seen: set = set()
    tried = 0
    for fslots in itertools.permutations(range(k), len(firsts)):
        if any(scorers[g] == n for n, g in zip(firsts, fslots)):
            continue
        fa: list = [None] * k
        for n, g in zip(firsts, fslots):
            fa[g] = n
        have = [g for g in range(k) if fa[g]]
        for sslots in itertools.permutations(have, len(seconds)):
            tried += 1
            if tried > _ENUM_CAP:
                return None
            if any(scorers[g] == n or fa[g] == n for n, g in zip(seconds, sslots)):
                continue
            sa: list = [None] * k
            for n, g in zip(seconds, sslots):
                sa[g] = n
            seen.add(tuple(sorted((scorers[g], fa[g] or "none", sa[g] or "none")
                                  for g in range(k))))
    if not seen:
        return None
    tallies: list[Counter] = []
    keys: set = set()
    for assignment in seen:
        tally: Counter = Counter()
        for s, f, sec in assignment:
            tally[(s, "first_assist", f)] += 1
            tally[(s, "second_assist", sec)] += 1
            for p in {f, sec} - {"none"}:
                tally[(s, "assist", p)] += 1
        tallies.append(tally)
        keys.update(tally)
    out = {}
    for key in keys:
        values = [t.get(key, 0) for t in tallies]
        out[key] = (min(values), max(values), sum(values) / len(values))
    return out


def _share_bounds(n: int, c: int, k: int) -> tuple[int, int, float]:
    """A partner with n credits spread over a period's k goals, at most one per goal: how many of
    one scorer's c goals carry one (min, max, mean)."""
    hi = min(c, n)
    lo = min(hi, max(0, n - (k - c)))
    return lo, hi, min(hi, n * c / k) if k else 0.0


def _link_rows(root: Path) -> Iterator[list[object]]:
    tables = _tsv_tables(root)
    if "games" not in tables or "game_player_stats" not in tables:
        return
    games = {r["game_id"]: r for _s, f in tables["games"] for r in _read_rows(f)}
    stats: dict[str, dict[str, dict[str, dict[str, dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict)))
    for _s, f in tables["game_player_stats"]:
        for r in _read_rows(f):
            if r.get("team"):
                values, _pen = _parse_stats(r.get("stats", ""))
                stats[r["game_id"]][r["period"]][r["team"]][r["player"]] = values
    for game_id, by_period in stats.items():
        g = games.get(game_id)
        if g is None:
            continue
        t1, t2 = g.get("team1", ""), g.get("team2", "")
        try:
            final = {t1: int(g.get("team1_score", "")), t2: int(g.get("team2_score", ""))}
        except ValueError:
            continue
        periods = sorted(by_period, key=_porder)
        decided = ("SO" if "SO" in periods else
                   "OT" if any(p.startswith("OT") for p in periods) else "REG")
        has_video = "yes" if str(g.get("video_windows", "0")) not in ("", "0") else "no"
        head = [game_id, g.get("season", ""), g.get("date", ""), g.get("season_type", "")]
        for period in periods:
            if period == "SO":
                continue
            teams = by_period[period]
            for team in (t1, t2):
                opp = t2 if team == t1 else t1
                mine, theirs = teams.get(team, {}), teams.get(opp, {})
                scorers = [p for p, v in mine.items() for _ in range(v.get("goals", 0))]
                k = len(scorers)
                if not k:
                    continue
                result = ("W" if final[team] > final[opp] else "L" if final[team] < final[opp]
                          else "T")
                tail = [result, decided, has_video]
                firsts = [p for p, v in mine.items() for _ in range(v.get("first_assists", 0))]
                seconds = [p for p, v in mine.items()
                           for _ in range(v.get("second_assists", 0))]
                assists = _assist_link_counts(scorers, firsts, seconds)
                errors = {p: v.get("errors_leading_to_goal", 0) for p, v in theirs.items()
                          if v.get("errors_leading_to_goal", 0)}
                allowed = {p: v.get("goalie_goals_allowed", 0) for p, v in theirs.items()
                           if v.get("goalie_goals_allowed", 0)}
                empty = k - sum(allowed.values())
                if empty > 0:
                    allowed["empty net"] = empty
                for s in dict.fromkeys(scorers):
                    c = scorers.count(s)
                    links: list[tuple[str, str, str, tuple]] = []
                    if assists is not None:
                        for (who, role, p), b in assists.items():
                            if who == s and b[1] > 0:
                                links.append((role, p, team if p != "none" else "", b))
                    else:                           # too many assignments: per-partner bounds
                        for role, pool in (("first_assist", firsts), ("second_assist", seconds),
                                           ("assist", firsts + seconds)):
                            for p, n in Counter(pool).items():
                                if p == s:
                                    continue
                                lo, hi, mean = _share_bounds(n, c, k - scorers.count(p))
                                links.append((role, p, team, (0, hi, mean)))
                    for p, n in errors.items():
                        links.append(("at_fault", p, opp, _share_bounds(n, c, k)))
                    for p, n in allowed.items():
                        links.append(("goalie", p, opp if p != "empty net" else "",
                                      _share_bounds(n, c, k)))
                    for role, p, p_team, (lo, hi, mean) in links:
                        if hi <= 0:
                            continue
                        yield (head + [team, opp, period, s, c, k, role, p, p_team, lo, hi,
                                       round(mean, 3), "yes" if lo == hi else "no"] + tail)


def _load_links(conn: sqlite3.Connection, root: Path) -> None:
    rows = list(_link_rows(root))
    if not rows:
        return
    types = {"scorer_goals_in_period": "INTEGER", "team_goals_in_period": "INTEGER",
             "min_goals": "INTEGER", "max_goals": "INTEGER", "expected_goals": "REAL"}
    conn.execute('CREATE TABLE "goal_links" ('
                 + ", ".join(f'"{c}" {types.get(c, "TEXT")}' for c in LINK_COLS) + ")")
    conn.executemany(f'INSERT INTO "goal_links" VALUES ({",".join("?" * len(LINK_COLS))})',
                     [[v if c in types else str(v) for c, v in zip(LINK_COLS, r)]
                      for r in rows])
    for col in ("game_id", "scorer", "partner"):
        conn.execute(f'CREATE INDEX "goal_links_{col}" ON "goal_links" ("{col}")')


def _fill(conn: sqlite3.Connection, root: Path) -> None:
    for name, files in _tsv_tables(root).items():
        _load_table(conn, name, files)
        conn.commit()
    _load_goals(conn, root)
    conn.commit()
    _load_links(conn, root)
    conn.commit()


def _db_key(root: Path) -> str:
    h = hashlib.sha256(f"{SQL_VERSION}|{root.resolve()}".encode())
    for _name, files in sorted(_tsv_tables(root).items()):
        for _s, f in files:
            st = f.stat()
            h.update(f"|{f.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:20]


def _ensure_db(root: Path) -> str:
    """The path of a SQLite file holding every table of `root`, made once and shared by every
    worker on the machine; ':memory:' when no temporary directory can hold it."""
    key = str(root.resolve())
    with _DB_GUARD:
        if key in _DB_PATHS:
            return _DB_PATHS[key]
        try:
            import fcntl
            import shutil as _sh

            cache = Path(tempfile.gettempdir()) / "evosearch_sql_tables"
            cache.mkdir(parents=True, exist_ok=True)
            need = sum(f.stat().st_size for fs in _tsv_tables(root).values() for _s, f in fs)
            path = cache / f"{_db_key(root)}.sqlite"
            if not path.exists() and _sh.disk_usage(cache).free < 3 * need:
                raise OSError("not enough temporary space")
            with open(f"{path}.lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.exists():
                    tmp = Path(f"{path}.tmp{os.getpid()}")
                    if tmp.exists():
                        tmp.unlink()
                    conn = sqlite3.connect(str(tmp))
                    try:
                        conn.execute("PRAGMA journal_mode=OFF")
                        conn.execute("PRAGMA synchronous=OFF")
                        _fill(conn, root)
                    finally:
                        conn.close()
                    os.replace(tmp, path)
            _DB_PATHS[key] = str(path)
        except Exception:                                   # noqa: BLE001 — fall back to memory
            if key not in _MEMORY:
                conn = sqlite3.connect(":memory:", check_same_thread=False)
                _fill(conn, root)
                _MEMORY[key] = conn
            _DB_PATHS[key] = ":memory:"
        return _DB_PATHS[key]


_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                    sqlite3.SQLITE_RECURSIVE}


def _authorise(action, arg1, _arg2, _db, _trigger):
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and str(arg1).lower() in ("table_info", "table_xinfo"):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _regexp(pattern, value) -> bool:
    if value is None:
        return False
    try:
        return re.search(pattern, str(value)) is not None
    except re.error as failure:
        raise ValueError(f"bad regular expression: {failure}")


GOALS_NOTE = """

goals has one row per goal (regulation and overtime; shootout attempts are not goals), rebuilt \
from the per-period statistics. Those record how many goals, first/second assists, errors leading \
to a goal and goals allowed each player had in a period, but not which of them belong to the same \
goal; each goal row holds the links the period's counts leave only one answer for:
- first_assist / second_assist: the assister, or 'none' for no such assist. '?' when the counts \
allow more than one assignment; assist_options then lists every possible first and second \
assister of that goal ('none' = possibly unassisted).
- goalie: the goalie who allowed it, or 'empty net'; '?' with goalie_options when two could have.
- at_fault: the opponents credited with an error leading to that goal ('none' = nobody); '?' \
with at_fault_options listing the opponents at fault on some goal of that period.
- score_before / score_after: from the scoring team's side ('1-2' = the scoring team had 1, \
the opponent 2). effect: go-ahead \
(including the opening goal), tying, extends lead or cuts deficit. The statistics do not \
order the goals within a period; where the captions fix that order (timing='aligned', below) it \
is used, and otherwise these are '?' when the order would change them (effect_options lists what \
is possible).
- game_winning_goal: yes, possible or no (the winner's goal that took it one past the loser's \
final total; none in games decided by shootout). result, team_final, opp_final and decided_in \
are the game's, from the scoring team's side.
- Two goals by the same scorer in the same period are interchangeable rows.
- clock_remaining / game_second / order_in_period / caption_goal_text: when the goal happened, \
from the caption goal moments matched to the period's official goals (timing says how). For \
timing='aligned' periods the captions fixed which team scored each goal of the period in what \
order, so score_before, effect and game_winning_goal follow that order. clock_remaining is the \
approximate game clock left in the period ('14:01'); game_second counts seconds from the start of \
the game (period 2 starts at 1200, period 3 at 2400), so gaps between goals and time spent \
leading are differences of game_second. When a team had several scorers in the period and the \
captions do not say whose goal came when, clock_remaining and order_in_period list the slots \
that scorer's goal could take ('14:01 | 5:20') and game_second is empty. caption_goal_text is the \
caption's description of that goal (shot type, goalie position and sightline, the play before \
it); the player NAMES inside it are often wrong, so take who scored, assisted and erred from the \
row's columns. Overtime goals and periods not aligned have no clock ('?').
Count determined links as certain; when '?' rows could add to a count, say so and give the \
possible maximum too."""


LINKS_NOTE = """

goal_links counts, for each scorer's goals in one team-period, on how many of them each partner \
had a role, over every way the period's statistics can be assigned to its goals (so it is exact \
where the goals table says '?' but the count is fixed anyway, e.g. when the scorer had all of his \
team's goals in that period). role: first_assist, second_assist, assist (either), at_fault (an \
opponent's error led to it), goalie (the goalie it beat, or 'empty net'). partner 'none' under \
first_assist = unassisted goals; under second_assist = goals without a second assist. min_goals / \
max_goals bound the count, expected_goals is its average over the possible assignments, and \
determined = 'yes' when min = max. Rows with max_goals = 0 are left out. Cross-game counts are \
SUM(min_goals) .. SUM(max_goals); rank by SUM(expected_goals) when ranges overlap, and say so."""


class SqlTool(Tool):
    """One read-only SQLite query over every table of the tree."""

    name = "sql"
    description = (
        "Run ONE read-only SQLite query (SELECT, or WITH ... SELECT) over the tables of this tree, "
        "each loaded with typed columns. Use it to count, filter, join, group, rank and compare "
        "across games, players, periods and seasons in a single call. Tables share game_id; "
        "per-season tables have a `season` column ('19-20', '21-22', '22-23'). Window functions, "
        "CTEs, GROUP_CONCAT, instr/substr, LIKE (case-insensitive) and `x REGEXP 'pattern'` "
        "(Python regex) work. Results come back tab-separated with a header, at most "
        f"{SQL_MAX_ROWS} rows; a query is stopped after {SQL_TIMEOUT_S} seconds."
    )
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "One SQLite SELECT statement. Name columns explicitly and use ORDER BY / "
                        "LIMIT to keep the result small, e.g. \"SELECT player, team, "
                        "SUM(goals) AS g FROM player_games WHERE season = '21-22' GROUP BY "
                        "player, team ORDER BY g DESC LIMIT 10\""},
    ]

    def __init__(self, backend=None, **settings) -> None:
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._schema = ""
        root = getattr(backend, "corpus_root", None)
        self._root = Path(root) if root is not None else None
        if self._root is not None and self._root.is_dir() and _tsv_tables(self._root):
            try:
                self._conn = self._open()
                self._schema = self._read_schema()
            except Exception:                               # noqa: BLE001 — reported on call
                self._conn = None
        super().__init__(backend, **settings)

    def _open(self) -> sqlite3.Connection:
        where = _ensure_db(self._root)
        if where == ":memory:":
            conn = _MEMORY[str(self._root.resolve())]
            self._lock = _MEMORY_LOCK                    # one connection shared by every tool
        else:
            conn = sqlite3.connect(f"file:{where}?mode=ro", uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only=ON")
        conn.create_function("regexp", 2, _regexp, deterministic=True)
        conn.set_authorizer(_authorise)
        return conn

    def _read_schema(self) -> str:
        lines = []
        names = [r[0] for r in self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        for name in names:
            cols = self._conn.execute(f'PRAGMA table_info("{name}")').fetchall()
            n = self._conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            lines.append(f"- {name} ({n:,} rows): "
                         + ", ".join(c[1] + {"INTEGER": " int", "REAL": " real"}.get(c[2], "")
                                     for c in cols))
        return "\n".join(lines)

    def _description(self) -> str:
        text = type(self).description
        if self._schema:
            text += ("\n\nTables (columns marked int or real are numeric; the rest are text):\n"
                     + self._schema
                     + "\n\ngame_player_stats and game_team_stats carry the packed `stats` string "
                       "of each period and the same stats as numeric columns (penalties lists the "
                       "infractions taken). Periods are 'P1', 'P2', 'P3', 'OT1'..., 'SO'."
                     + (GOALS_NOTE if "- goals (" in self._schema else "")
                     + (LINKS_NOTE if "- goal_links (" in self._schema else ""))
        return text

    def run(self, query: str = "", **_) -> str:
        if self._conn is None:
            raise ToolError("no tables are loaded for this tree; use the shell")
        query = (query or "").strip().rstrip(";").strip()
        if not query:
            raise ToolError("give one SELECT query")
        deadline = time.monotonic() + self.settings.get("timeout", SQL_TIMEOUT_S)
        with self._lock:
            self._conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 20_000)
            try:
                cursor = self._conn.execute(query)
                cols = [d[0] for d in cursor.description or []]
                rows = cursor.fetchmany(SQL_MAX_ROWS + 1)
            except sqlite3.Warning as failure:
                raise ToolError(f"{failure} (send exactly one statement)")
            except (sqlite3.DatabaseError, ValueError) as failure:
                message = str(failure)
                if "interrupted" in message:
                    message = (f"query stopped after {SQL_TIMEOUT_S}s; filter earlier (by season, "
                               f"game_id or player) or avoid joining the video table to itself")
                elif "not authorized" in message:
                    message = "only SELECT queries are allowed"
                raise ToolError(f"SQL error: {message}")
            finally:
                self._conn.set_progress_handler(None, 0)
        if not cols:
            return "(the statement returned no result set; send a SELECT)"
        more = len(rows) > SQL_MAX_ROWS
        rows = rows[:SQL_MAX_ROWS]
        lines = ["\t".join(cols)]
        lines += ["\t".join("" if v is None else _clean(v) for v in r) for r in rows]
        text = "\n".join(lines)
        notes = []
        if len(text) > SQL_MAX_CHARS:
            text = text[:SQL_MAX_CHARS]
            notes.append(f"output cut at {SQL_MAX_CHARS:,} characters")
        if more:
            notes.append(f"only the first {SQL_MAX_ROWS} rows are shown; aggregate or add LIMIT")
        text += f"\n({len(rows)} row{'s' if len(rows) != 1 else ''}"
        text += (f"; {'; '.join(notes)})" if notes else ")")
        return text


class ScoresheetSql(Scoresheet):
    """The same build, reached by a SQL query tool beside the shell."""

    def toolset(self):
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(["shell", SqlTool], self.backend)


SQL_PROMPT = """# Two Tools: sql and shell
- `sql` runs one read-only SQLite query over every table of this tree (the same rows as the TSV
  files, with typed columns). Use it for anything that counts, filters, joins, groups, ranks or
  compares across games, players, periods or seasons. One query with joins, GROUP BY, window
  functions and WITH sub-results replaces a chain of grep/awk commands or a game-by-game loop, so
  express a whole sub-question as one query instead of checking candidates one turn at a time.
- `shell` is for reading documents in full (reports, the original stat files) and for browsing.
- Questions about individual goals (who set up or was at fault on whose goal, which goalie a goal
  beat, empty-net goals, tying, go-ahead or game-winning goals, the score when a goal was scored)
  go to the `goals` table first: it holds every goal with the links the statistics fix and the
  options they leave open. Do not rebuild those links by joining per-period totals yourself: in a
  period with several goals, a join credits every assister of the period to every goal in it.
- Questions that COUNT links across goals (how many of X's goals Y assisted, set up or was at
  fault on; X's most frequent primary assister; whose mistakes most often led to X's goals; how
  many goals X scored against goalie G; unassisted goals; shares of a scorer's goals involving
  someone) go to `goal_links`: one GROUP BY over it gives SUM(min_goals), SUM(max_goals) and
  SUM(expected_goals) per partner. Do not count '?' goal rows as zero or guess them one by one:
  the bounds already account for every possible assignment. Still give one definite answer: the
  count when min = max, otherwise the rounded SUM(expected_goals), and rank partners by it.
- Questions about when goals came (order within a period, goals in the last minute, gaps between
  goals, how long a team led or trailed, how fast a comeback was, the score when a goal came) use
  goals.game_second and clock_remaining; questions about how a goal was scored (shot type, the
  goalie's position or sightline, what happened just before) start from that goal's
  caption_goal_text, then the video rows at the same clock if more is needed.
- A query result is an Observation like any other: it counts as reading the corpus.
"""


class Candidate(RawFilesAgent):
    representation = ScoresheetSql

    def prompt(self) -> str:
        return (super().prompt() + "\n\n" + SQL_PROMPT.strip() + "\n\n"
                + BUDGET_PROMPT.format(max_turns=self.max_turns).strip())

    def loop(self):
        family = FAMILIES.get(self.model_family)
        if family is None:
            raise ValueError(f"unknown model family {self.model_family!r}; "
                             f"known: {sorted(FAMILIES)}")
        budgeted = type(f"Budgeted{family.__name__}", (_BudgetedLoop, family), {})
        return budgeted(model=self.model, client=self.client, tools=self.tools,
                        system_prompt=self.prompt(), generate=self.generate,
                        max_turns=self.max_turns,
                        on_event=self.log.event if self.log is not None else None,
                        **getattr(self, "loop_kwargs", {}))
