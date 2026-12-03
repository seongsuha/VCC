"""The soccer corpora's descriptions: what the agent is told about a soccer corpus, one text per representation. Used by
write_corpus_descriptions.py for a corpus whose metadata.json says "sport": "soccer"; the basketball text stays there.

Oracle and Default have Flat and Coding-agent (raw_files) descriptions here. Graph's and Hierarchy's
are written by their own scripts.

The examples are read from the corpus being described, verbatim, rather than copied in here, so they always show the files as
they are. They come from one game, Manchester United 0 - 1 Aston Villa (EPL 21-22, game 5234867), and its scorer's and the
winner's season records; no soccer question names the game or the scorer. A corpus without that game cannot be described by
this module.
"""
from __future__ import annotations

import json
from pathlib import Path

EXAMPLE_GAME, EXAMPLE_LEAGUE, EXAMPLE_SEASON = "5234867", "EPL", "21-22"
EXAMPLE_PLAYER, EXAMPLE_TEAM = "227771", "1614"         # K. Hause, Aston Villa
EXAMPLE_WINDOW = "5234867_315"                          # the corner, the aerial duel and the header that won the game
EXAMPLE_TEAM_IN_BOX = "Aston Villa"


def _indent(text: str) -> str:
    return "\n".join("    " + line if line else "" for line in text.splitlines())


def _box_head(text: str, team: str | None, players: int) -> str:
    """A box score's title, its first half's heading and, for a player box, that team's heading and first `players` lines."""
    lines = text.splitlines(); out = [lines[0], lines[2]]
    if team is None:
        return "\n".join(out + [lines[3]])
    start = lines.index(f"### {team}")
    return "\n".join(out + lines[start:start + 1 + players])


def _season_head(text: str) -> str:
    """A season document's title, games played and first half."""
    lines = text.splitlines()
    return "\n".join(lines[:5])


def _examples(root: Path) -> dict[str, tuple[str, str]]:
    """{source: (path, excerpt)} for the example game and its season records, read from the corpus."""
    md = json.loads((root / "metadata.json").read_text())
    if EXAMPLE_GAME not in md["games"]:
        raise ValueError(f"{root} does not hold the example game {EXAMPLE_GAME}")
    g = md["games"][EXAMPLE_GAME]
    p = md["season_players"][EXAMPLE_LEAGUE][EXAMPLE_PLAYER][EXAMPLE_SEASON]
    t = md["season_teams"][EXAMPLE_LEAGUE][EXAMPLE_TEAM][EXAMPLE_SEASON]
    read = lambda rel: (root / rel).read_text()
    report = "\n".join(read(g["espn_report"]).splitlines()[:2])
    return {
        "espn_report": (g["espn_report"], report),
        "game_stat_player": (g["game_stat_player"], _box_head(read(g["game_stat_player"]), EXAMPLE_TEAM_IN_BOX, 2)),
        "game_stat_team": (g["game_stat_team"], _box_head(read(g["game_stat_team"]), None, 0)),
        "season_stat_player": (p["season_stat_player"], _season_head(read(p["season_stat_player"]))),
        "season_stat_team": (t["season_stat_team"], _season_head(read(t["season_stat_team"]))),
    }


def _window(root: Path) -> dict:
    md = json.loads((root / "metadata.json").read_text())
    return json.loads((root / md["games"][EXAMPLE_GAME]["clips_metadata"]).read_text())["windows"][EXAMPLE_WINDOW]


def _extent(root: Path, season_span) -> dict:
    md = json.loads((root / "metadata.json").read_text())
    games = md["games"].values(); seasons = sorted({g["season"] for g in games})
    size = (root / "metadata.json").stat().st_size
    return dict(seasons=(f"Seasons are {season_span(seasons)}" if len(seasons) > 1 else f"The season is {season_span(seasons)}"),
                games=len(md["games"]), video=sum("clips_metadata" in g for g in games),
                reports=sum("espn_report" in g for g in games),
                metadata_size=f"{round(size / 1e6)} MB" if size >= 1e6 else f"{round(size / 1e3, -1):.0f} KB")


SOURCES = (
    "- [espn_report]: Post-game news reports and summaries, containing narrative descriptions of games that highlight "
    "interesting moments and noteworthy highlights. About two thirds of the games have one.",

    "- [game_stat_player, game_stat_team]: Total counts of performance metrics (goals, shots, passes, duels) for players and "
    "teams in a game, broken down by half. The numbers are not about certain plays. They are total counts of the metrics, "
    "listed in an arbitrary order, unrelated to the sequence of plays.",

    "- [season_stat_player, season_stat_team]: Average performance metrics per game (goals per game, average passes) across "
    "one league's season, including averages for each half. Each document covers a single player or a single team for one "
    "season in one league.",

    "- [video clips]: Game play clips for the games that have video, about a third of them, a few hundred per game, each "
    "covering a short stretch of play. A clip's event captions are its recorded play-by-play, one line per event, each ending "
    "with the score after it. Each clip carries two different times, and they are not the same thing: a video timestamp, "
    "which is a position in the game's video, and a game clock, which is where the play sits in its half. The game clock is "
    "an estimate of where the clip falls, not its exact span. Consecutive clips can overlap, so the same play may appear in "
    "two of them. Count each play once.",
)


def flat_es(mode: str, root: Path) -> str:
    if mode == "default":
        return _default_flat_es(root)
    if mode != "oracle":
        raise ValueError(f"no soccer text for video mode {mode!r}")
    ex = _examples(root)
    captions = "\n".join(e["caption"] for e in _window(root)["metadata"]["events"].values())
    examples = "\n\n".join(f"{name}\n{_indent(text)}" for name, (_, text) in ex.items())
    return ("A corpus of soccer games from the English Premier League (EPL) and Spain's LaLiga. Each game has:\n\n"
            + "\n\n".join(SOURCES) + "\n\n{paging}\n\n[Examples] One real record of each source.\n\n" + examples
            + "\n\nvideo clip\n" + _indent(captions))


def _oracle_raw_files(mode: str, root: Path, season_span) -> str:
    if mode != "oracle":
        raise ValueError(f"no soccer text for video mode {mode!r}")
    x = _extent(root, season_span); ex = _examples(root); w = _window(root)
    shown = json.dumps({"windows": {EXAMPLE_WINDOW: w}}, indent=2, ensure_ascii=False)
    n_windows = len(json.loads((root / json.loads((root / "metadata.json").read_text())["games"][EXAMPLE_GAME]["clips_metadata"]).read_text())["windows"])
    return (
        "A corpus of soccer games from the English Premier League (EPL) and Spain's LaLiga, on disk. You have a read-only "
        "shell and no search index — find things by navigating and reading files.\n\n"
        f"[Layout] Paths are relative to the corpus root. {x['seasons']}:\n\n"
        "    metadata.json                     every game, and each league's players and teams, with the path to each of "
        f"its files ({x['metadata_size']})\n"
        f"    <league>/<season>/games/<game_id>/   one directory per game, <league> being EPL or LaLiga; {x['games']:,} games "
        f"in all, {x['video']:,} with video\n"
        "        documents/game_info.json      date, both teams, both final scores, season, season type, league; team1 is "
        "the home team\n"
        f"        documents/espn_report.txt     the written recap of that game, for {x['reports']:,} of the games\n"
        "        documents/game_stat_player.txt   per-player counts, by half only — a whole game is its halves added "
        "together\n"
        "        documents/game_stat_team.txt     the same for each team\n"
        "        clips/clips_metadata.json     every clip of the game, with a caption per event and the play-by-play lines "
        "it covers; only in the games with video\n"
        "    <league>/<season>/players/<player_id>/documents/\n"
        "        entity_info.json              the player's name, teams and games played that season in that league\n"
        "        season_stat_player.txt        that player's per-half season averages\n"
        "    <league>/<season>/teams/<team_id>/documents/       the same two files for a team\n\n"
        "A player who moved between the leagues during a season has a season record in each.\n\n"
        "[Sizes] A recap, a box score and a season record can each be read whole; the longest, a player box score, is about "
        f"18 KB. Two are far larger than one reply can carry: `clips_metadata.json` is around 900 KB per game, and the root "
        f"`metadata.json` is {x['metadata_size']}. Reading either whole returns the first fragment and a note saying it was cut. "
        "Search inside them instead, or read a named part.\n\n"
        "[Inside clips_metadata.json] It is indented JSON, so searching it returns one line at a time. That is enough, "
        "because each `caption` is whole on its own line: who, what the player did and how, who the ball went to, the assist "
        "for a goal, and the score after it — `Following a corner, K. Hause scored with a header into the left side of the "
        "net past David de Gea (Score: Manchester United 0 - 1 Aston Villa).` Each event also carries its match `minute` and "
        "`second`. `game_logs` repeats the events, one line each in the same order, as the caption without the score after the "
        "match clock and the team: `[2H 87:32] [Aston Villa] Following a corner, K. Hause scored with a header into the left "
        "side of the net past David de Gea.` The match clock counts from kick-off: the second half starts at 45:00, and "
        "stoppage time runs on past 45:00 or 90:00, so a clock is read with its half. "
        "The clip's `game_clock_window` counts within its half instead: `start_elapsed` and `end_elapsed` from that half's "
        "kick-off, `start_remaining` and `end_remaining` the time left of its 45 minutes, `00:00` in stoppage time. "
        "Consecutive clips can overlap, so the same play may appear in two of them. Count each play once.\n\n"
        "[Examples] One real example of each source, headed by where it came from.\n\n"
        + "\n\n".join(f"{path}\n{_indent(text)}" for path, text in ex.values())
        + f"\n\n{json.loads((root / 'metadata.json').read_text())['games'][EXAMPLE_GAME]['clips_metadata']} — one of its "
        f"{n_windows} windows, verbatim\n" + _indent(shown))


DEFAULT_VIDEO_SOURCE = (
    "- [video clips]: Short game-play clips for the games with video, a few hundred per game. "
    "Each clip has one caption generated offline from its video frames by a video captioning model. "
    "Video timestamps locate the window in the game's video; game_clock_window gives its approximate "
    "clock range within the half. Consecutive clips can overlap, so count each play once. "
    "A clip without a generated caption remains recorded as unavailable."
)


def _default_flat_es(root: Path) -> str:
    ex = _examples(root)
    captions = "\n".join(e["caption"] for e in _window(root)["metadata"]["events"].values())
    examples = "\n\n".join(f"{name}\n{_indent(text)}" for name, (_, text) in ex.items())
    return ("A corpus of soccer games from the English Premier League (EPL) and Spain's LaLiga. "
            "Games retain their available documents; some games have no video clips.\n\n"
            + "\n\n".join((*SOURCES[:3], DEFAULT_VIDEO_SOURCE))
            + "\n\n{paging}\n\n[Examples] One real record of each source.\n\n" + examples
            + "\n\nvideo clip\n" + _indent(captions))


def raw_files(mode: str, root: Path, season_span) -> str:
    if mode == "oracle":
        return _oracle_raw_files(mode, root, season_span)
    if mode != "default":
        raise ValueError(f"no soccer text for video mode {mode!r}")
    x = _extent(root, season_span)
    ex = _examples(root)
    window = _window(root)
    md = json.loads((root / "metadata.json").read_text())
    clip_path = md["games"][EXAMPLE_GAME]["clips_metadata"]
    clip_size = (root / clip_path).stat().st_size
    n_windows = len(json.loads((root / clip_path).read_text())["windows"])
    shown = json.dumps({"windows": {EXAMPLE_WINDOW: window}}, indent=2, ensure_ascii=False)
    return (
        "A corpus of soccer games from the English Premier League (EPL) and Spain's LaLiga, on disk. "
        "You have a read-only shell and no search index; navigate and read the files.\n\n"
        f"[Layout] Paths are relative to the corpus root. {x['seasons']}:\n\n"
        f"    metadata.json                     games and league-specific player/team season records ({x['metadata_size']})\n"
        f"    <league>/<season>/games/<game_id>/   EPL or LaLiga; {x['games']:,} games, {x['video']:,} with video\n"
        "        documents/game_info.json      date, teams, final score, season, season type and league; team1 is home\n"
        f"        documents/espn_report.txt     written recap, available for {x['reports']:,} games\n"
        "        documents/game_stat_player.txt   player totals by half; add halves for whole-game totals\n"
        "        documents/game_stat_team.txt     team totals by half\n"
        "        clips/clips_metadata.json     one generated caption per video window; only in games with video\n"
        "    <league>/<season>/players/<player_id>/documents/\n"
        "        entity_info.json              player's name, teams and games played in that league-season\n"
        "        season_stat_player.txt        per-half season averages per game\n"
        "    <league>/<season>/teams/<team_id>/documents/\n"
        "        entity_info.json              team identity and games played in that league-season\n"
        "        season_stat_team.txt          per-half season averages per game\n\n"
        "Games without video retain their available documents and have no clips_metadata entry. "
        "A player who moved between leagues has a separate season record in each league. "
        "Statistics are aggregate counts/averages, not an ordered sequence of plays.\n\n"
        "[Sizes] Recaps, box scores and season records can each be read whole. "
        f"The example game's clips_metadata.json is {clip_size / 1000:.0f} KB with {n_windows} windows; "
        f"the root metadata.json is {x['metadata_size']}. Search these larger files or read named parts.\n\n"
        "[Inside clips_metadata.json] A window has one generated paragraph, stored on one line at "
        "metadata.events.<window_id>.caption. Read that caption for the clip's video evidence. "
        "The window's period, video_window, and game_clock_window give its placement. "
        "Game-clock elapsed values count within the half; remaining values count down from 45 minutes "
        "and are 00:00 in stoppage time. A caption_failed window has a failure_reason and empty events. "
        "Consecutive windows can overlap, so count each play once.\n\n"
        "[Examples] Real corpus excerpts, headed by their file paths.\n\n"
        + "\n\n".join(f"{path}\n{_indent(text)}" for path, text in ex.values())
        + f"\n\n{clip_path} — one window, verbatim\n" + _indent(shown))
