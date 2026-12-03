"""Write a corpus's Flat and Coding-agent descriptions: what the agent is told about that corpus,
one file per representation, in `<corpus root>.descriptions/`.

    python scripts/write_corpus_descriptions.py --root <corpus root> --mode oracle|default \
        --names flat_es raw_files

**A corpus describes itself.** At attach, a representation reads its description from the corpus
the build was created for (`corpus.description`), so a corpus of four seasons, a smoke subset or a
Default corpus each says what is true of it, and no code changes when a corpus does. This script
writes a new corpus's first descriptions; after that the files are the source, and are edited where
they are. A file that exists is never written over, so a corpus gains a representation's
description by naming only that one.

    <root>.descriptions/flat_es.txt     Flat's: each source, what it cannot tell you, one example
                                        of each. Its `{paging}` line is filled at attach with the
                                        search tools' paging note, which is about the tools rather
                                        than the corpus.
    <root>.descriptions/raw_files.txt   the Coding agent's: the tree's layout, seasons and game
                                        count, which files are too large to read whole, what a
                                        window holds, one example of each.

Graph's and Hierarchy's are written by `write_graph_description.py`,
`write_graph_default_description.py` and `write_hierarchy_description.py`.

The seasons, the game count and `metadata.json`'s size are read from the corpus being described;
the rest of the text is fixed here for basketball, and in `descriptions_soccer.py` and
`descriptions_hockey.py` for the other sports, per video mode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import descriptions_hockey
import descriptions_soccer
from evosearch.corpus import descriptions_root, season_span

VIDEO_MODES = ("oracle", "default")

#: The representations whose descriptions this script writes. Graph's and Hierarchy's have their
#: own scripts.
NAMES = ("flat_es", "raw_files")

#: One real record of each source, copied out of the corpus; the clip is in `FLAT_VIDEO_EXAMPLES`,
#: by mode. The prose in `flat_es()` says what each source is; this is the only place the agent is
#: shown one, and a paragraph cannot say that a box score is per period, per team, per player, with
#: no clock and no individual plays in it.
#:
#: All from one game — 19-20, Pelicans 104 - Raptors 122 — with the season sheets belonging to a player
#: and a team who played in it. One game because six records of the same evening read as one thing
#: rather than six, and that game because no question in any set asks about it: nothing here is an
#: answer the agent would otherwise have had to search for.
FLAT_EXAMPLES = """[Examples] One real record of each source.

espn_report
    NEW ORLEANS --  TheToronto Raptorstried to balance celebrating an impressive performance byPascal Siakamand concern over injuries to two of their top players.
    Siakam matched a career high with 44 points in the Raptors' 122-104 win over theNew Orleans Pelicanson Friday night.

game_stat_player
    # PLAYER STATS
    ## Period 1
    ### New Orleans Pelicans
    Brandon Ingram: 8 points, 2 rebounds, 1 assists, 2 fouls, 3 field goals made, 8 field goals attempted, 1 free throws made, 1 free throws attempted, 2 two pointers made, 5 two pointers attempted, 1 three pointers made, 3 three pointers attempted
    Derrick Favors: 4 points, 5 rebounds, 1 assists, 2 field goals made, 4 field goals attempted, 2 two pointers made, 4 two pointers attempted
    JJ Redick: 1 assists

game_stat_team
    # TEAM STATS
    ## Period 1
    New Orleans Pelicans: 30 points, 17 rebounds, 9 assists, 3 steals, 2 turnovers, 4 fouls, 12 field goals made, 28 field goals attempted, 3 free throws made, 3 free throws attempted, 9 two pointers made, 18 two pointers attempted, 3 three pointers made, 10 three pointers attempted

season_stat_player
    # SEASON STATS - Pascal Siakam(Toronto Raptors)
    ## games played: 58

    ## Period 1
    6.7 points, 2.0 rebounds, 1.4 assists, 0.2 steals, 0.2 turnovers, 0.5 fouls, 2.5 field goals made, 5.3 field goals attempted, 0.8 free throws made, 1.0 free throws attempted, 1.6 two pointers made, 3.2 two pointers attempted, 0.9 three pointers made, 2.1 three pointers attempted

season_stat_team
    # SEASON TEAM STATS - Toronto Raptors
    ## games played: 68

    ## Period 1
    28.4 points, 11.6 rebounds, 8.4 assists, 1.9 steals, 1.7 turnovers, 4.4 fouls, 10.5 field goals made, 22.6 field goals attempted, 3.6 free throws made, 4.4 free throws attempted, 6.7 two pointers made, 12.7 two pointers attempted, 3.8 three pointers made, 10.0 three pointers attempted"""

#: The same game's first clip, 176182_0, as each video mode holds it.
FLAT_VIDEO_EXAMPLES = {
    "oracle": """video clip
    Pascal Siakam (#43) assisted by Fred VanVleet (Score: New Orleans Pelicans 0 - 0 Toronto Raptors).
    Pascal Siakam (#43) performed 2 PT Made from Restricted Area with a Floater during a Hand offs involving a Drives Left with the Right hand while contested guarded by Brandon Ingram (Score: New Orleans Pelicans 0 - 2 Toronto Raptors).""",
    "default": """video clip
    Derrick Jones Jr. assisted Rodney McGruder, who made a 3-point jumper from the wing during a catch-and-shoot with his right hand, uncontested by defender Kenrich Williams. The teams are the New Orleans Pelicans and the Miami Heat, with the current score at 10 - 13 following the shot.""",
}

#: What a clip's event captions are, per video mode.
FLAT_VIDEO_TEXT = {
    "oracle": "A clip's event captions are its recorded play-by-play, one line per event.",
    "default": "A clip has one event caption, generated from the clip's frames by a video "
               "captioning model.",
}


#: One real example of each source in the tree. The layout in `raw_files()` says where the files
#: are; this says what is inside them, and for this arm it is the only account of that there is — a
#: search tool at least advertises its fields, and a shell advertises nothing.
#:
#: Headed by the path each came from, so an example doubles as a worked instance of the layout. From one
#: game — 19-20, Pelicans 104 - Raptors 122 — which no question in any set asks about.
#:
#: The documents are the same files in both video modes; the clip example, `CLIP_EXAMPLES`, is not.
RAW_FILES_EXAMPLES = """[Examples] One real example of each source, headed by where it came from.

NBA/19-20/games/176182/documents/espn_report.txt
    NEW ORLEANS --  TheToronto Raptorstried to balance celebrating an impressive performance byPascal Siakamand concern over injuries to two of their top players.
    Siakam matched a career high with 44 points in the Raptors' 122-104 win over theNew Orleans Pelicanson Friday night.

NBA/19-20/games/176182/documents/game_stat_player.txt
    # PLAYER STATS
    ## Period 1
    ### New Orleans Pelicans
    Brandon Ingram: 8 points, 2 rebounds, 1 assists, 2 fouls, 3 field goals made, 8 field goals attempted, 1 free throws made, 1 free throws attempted, 2 two pointers made, 5 two pointers attempted, 1 three pointers made, 3 three pointers attempted
    Derrick Favors: 4 points, 5 rebounds, 1 assists, 2 field goals made, 4 field goals attempted, 2 two pointers made, 4 two pointers attempted
    JJ Redick: 1 assists

NBA/19-20/games/176182/documents/game_stat_team.txt
    # TEAM STATS
    ## Period 1
    New Orleans Pelicans: 30 points, 17 rebounds, 9 assists, 3 steals, 2 turnovers, 4 fouls, 12 field goals made, 28 field goals attempted, 3 free throws made, 3 free throws attempted, 9 two pointers made, 18 two pointers attempted, 3 three pointers made, 10 three pointers attempted

NBA/19-20/players/7486/documents/season_stat_player.txt
    # SEASON STATS - Pascal Siakam(Toronto Raptors)
    ## games played: 58

    ## Period 1
    6.7 points, 2.0 rebounds, 1.4 assists, 0.2 steals, 0.2 turnovers, 0.5 fouls, 2.5 field goals made, 5.3 field goals attempted, 0.8 free throws made, 1.0 free throws attempted, 1.6 two pointers made, 3.2 two pointers attempted, 0.9 three pointers made, 2.1 three pointers attempted

NBA/19-20/teams/78/documents/season_stat_team.txt
    # SEASON TEAM STATS - Toronto Raptors
    ## games played: 68

    ## Period 1
    28.4 points, 11.6 rebounds, 8.4 assists, 1.9 steals, 1.7 turnovers, 4.4 fouls, 10.5 field goals made, 22.6 field goals attempted, 3.6 free throws made, 4.4 free throws attempted, 6.7 two pointers made, 12.7 two pointers attempted, 3.8 three pointers made, 10.0 three pointers attempted"""

#: The same game's first window, 176182_0, as each video mode's `clips_metadata.json` holds it.
#:
#: Shown as one window rather than as the head of the file, because the head is only the brackets
#: around the collection. The window is verbatim, since this agent reads the file and will see what
#: is in it.
CLIP_EXAMPLES = {
    "oracle": """NBA/19-20/games/176182/clips/clips_metadata.json — one of its 283 windows, verbatim
    {
      "windows": {
        "176182_0": {
          "window_id": "176182_0",
          "game_id": "176182",
          "period": 1,
          "video_window": {
            "start": 13.879999999999999,
            "end": 23.88,
            "period": 1
          },
          "metadata": {
            "window_id": "176182_0",
            "game_id": "176182",
            "game_clock_window": {
              "start_elapsed": "00:00",
              "end_elapsed": "00:10",
              "start_remaining": "12:00",
              "end_remaining": "11:49"
            },
            "game_logs": "[Q1 11:50] [Toronto Raptors] Pascal Siakam (#43) assisted by Fred VanVleet\\n[Q1 11:50] [Toronto Raptors] Pascal Siakam (#43) Hand offs\\n[Q1 11:50] [Toronto Raptors] Pascal Siakam (#43) 2 PT Made from Restricted Area (Floater, Right Hand, Drives Left, Contested) - Score: New Orleans Pelicans 0-2 Toronto Raptors",
            "events": {
              "141704956": {
                "second": 18.88,
                "caption": "Pascal Siakam (#43) assisted by Fred VanVleet (Score: New Orleans Pelicans 0 - 0 Toronto Raptors).",
                "score": {
                  "New Orleans Pelicans": 0,
                  "Toronto Raptors": 0
                }
              },
              "141672081": {
                "second": 18.88,
                "caption": "Pascal Siakam (#43) performed 2 PT Made from Restricted Area with a Floater during a Hand offs involving a Drives Left with the Right hand while contested guarded by Brandon Ingram (Score: New Orleans Pelicans 0 - 2 Toronto Raptors).",
                "score": {
                  "New Orleans Pelicans": 0,
                  "Toronto Raptors": 2
                }
              }
            },
            "teams": {
              "3279": "New Orleans Pelicans",
              "78": "Toronto Raptors"
            }
          },
          "event_ids": [
            141704956,
            141672081
          ]
        }
      }
    }""",
    "default": """NBA/19-20/games/176182/clips/clips_metadata.json — one of its 283 windows, verbatim
    {
      "windows": {
        "176182_0": {
          "window_id": "176182_0",
          "game_id": "176182",
          "period": 1,
          "video_window": {
            "start": 13.879999999999999,
            "end": 23.88,
            "period": 1
          },
          "caption_status": "ok",
          "metadata": {
            "window_id": "176182_0",
            "game_id": "176182",
            "game_clock_window": {
              "start_elapsed": "00:00",
              "end_elapsed": "00:10",
              "start_remaining": "12:00",
              "end_remaining": "11:49"
            },
            "events": {
              "176182_0": {
                "caption": "Derrick Jones Jr. assisted Rodney McGruder, who made a 3-point jumper from the wing during a catch-and-shoot with his right hand, uncontested by defender Kenrich Williams. The teams are the New Orleans Pelicans and the Miami Heat, with the current score at 10 - 13 following the shot."
              }
            }
          }
        }
      }
    }""",
}

#: What differs between the modes in the account of the tree: the clip files in the layout, which
#: files are too large to read whole, and what a window of `clips_metadata.json` holds. Everything
#: else is the same tree.
CLIP_LAYOUT = {
    "oracle": (
        "        clips/clips_metadata.json     every clip of the game, with a caption per event "
        "and the play-by-play lines it covers\n"),
    "default": (
        "        clips/clips_metadata.json     every clip of the game, with one caption per clip\n"),
}
LARGE_FILES = {
    "oracle": (
        "Two are far larger than one reply can carry: `clips_metadata.json` is around 400 KB per "
        "game, and the root `metadata.json` is {metadata_size}. Reading either whole returns the "
        "first fragment and a note saying it was cut."),
    "default": (
        "Two are far larger than one reply can carry: `clips_metadata.json` is around 200 KB per "
        "game, and the root `metadata.json` is {metadata_size}. Reading either whole returns the "
        "first fragment and a note saying it was cut."),
}
INSIDE_CLIPS = {
    "oracle": (
        "That is enough, because each `caption` is a whole sentence on its own line: who, what he "
        "did, where on the floor, how he was guarded, who assisted, and the score after it — `Trae "
        "Young performed 2 PT Made from Restricted Area with a Floater during a Transition with the "
        "Right hand while contested guarded by Anthony Davis (Score: Atlanta Hawks 99 - 105 Los "
        "Angeles Lakers).` A caption carries no game clock. The same events also appear as "
        "`game_logs`, which are `[Q1 9:46] [Team] Player Action` lines and do carry the clock, but "
        "say less about each play."),
    "default": (
        "That is enough, because each clip has one event, and its `caption` is a whole paragraph "
        "on its own line, generated from the clip's frames by a video captioning model: who, what "
        "he did, where on the floor, how he was guarded, who assisted, the two teams and the score "
        "after it — `Kent Bazemore assisted Alex Len, who executed a 2-point layup from the "
        "restricted area during a right-hand drive off a handoff, contested by Mike Scott. The "
        "teams are the Philadelphia 76ers and Atlanta Hawks, with the current score at 67-55 "
        "following the shot.` A caption carries no game clock; the clip's `game_clock_window`, a "
        "few lines above it, says where in the quarter the clip falls. A clip whose video could "
        "not be captioned has a `caption_status` other than `ok`, a `failure_reason` and no "
        "events."),
}


def by_mode(mode: str, texts: dict[str, str]) -> str:
    """The text for this mode. Raises for a mode there is none for."""
    if mode not in texts:
        raise ValueError(f"no text for video mode {mode!r}; there is text for {sorted(texts)}")
    return texts[mode]


def flat_es(mode: str) -> str:
    """Flat's description of a corpus of this mode."""
    sources = [
        "- [espn_report]: Post-game news reports and summaries, containing narrative "
        "descriptions of games that highlight interesting moments and noteworthy highlights.",

        "- [game_stat_player, game_stat_team]: Total counts of performance metrics (points, "
        "shots attempted, assists) for players and teams in a game, broken down by quarter. "
        "The numbers are not about certain plays. They are total counts of the metrics, listed "
        "in an arbitrary order, unrelated to the sequence of plays.",

        "- [season_stat_player, season_stat_team]: Average performance metrics (points per "
        "game, average assists) across an entire season, including averages for each quarter. "
        "Each document covers a single player or a single team for one season.",

        "- [video clips]: Game play clips for each game, a few hundred per game, each covering "
        "a short stretch of play. " + by_mode(mode, FLAT_VIDEO_TEXT) + " Each clip carries two "
        "different times, and they are not the same thing: a video timestamp, which is a "
        "position in the clip file, and a game clock, which is where the play sits in its "
        "quarter. The game clock is an estimate, good to a few seconds. Consecutive clips can "
        "overlap, so the same play may appear in two of them. Count each play once.",
    ]
    return ("A corpus of NBA games. Each game has:\n\n" + "\n\n".join(sources)
            + "\n\n" + "{paging}" + "\n\n" + FLAT_EXAMPLES + "\n\n"
            + by_mode(mode, FLAT_VIDEO_EXAMPLES))


def corpus_extent(root: Path) -> tuple[str, int, str]:
    """The seasons, the number of games and the size of `metadata.json` in the corpus at `root`,
    as the layout names them: every game in the tree, since the shell can reach all of it."""
    metadata = Path(root) / "metadata.json"
    games = json.loads(metadata.read_text())["games"]
    seasons = {game["season"] for game in games.values()}
    named = season_span(seasons)
    size = metadata.stat().st_size
    shown = f"{round(size / 1e6)} MB" if size >= 1e6 else f"{round(size / 1e3, -1):.0f} KB"
    return ((f"Seasons are {named}" if len(seasons) > 1 else f"The season is {named}"),
            len(games), shown)


def raw_files(mode: str, root: Path) -> str:
    """The Coding agent's (raw_files) description of the corpus at `root`, of this mode."""
    seasons, games, metadata_size = corpus_extent(root)
    return (
        "A corpus of NBA games on disk. You have a read-only shell and no search index — find "
        "things by navigating and reading files.\n\n"
        f"[Layout] Paths are relative to the corpus root. {seasons}:\n\n"
        "    metadata.json                     every game, player and team id, with the path "
        f"to each of its files ({metadata_size})\n"
        f"    NBA/<season>/games/<game_id>/    one directory per game; {games:,} games in all\n"
        "        documents/game_info.json      date, both teams, both final scores, season, "
        "season type\n"
        "        documents/espn_report.txt     the written recap of that game\n"
        "        documents/game_stat_player.txt   per-player counts, by period only — a whole "
        "game is its periods added together\n"
        "        documents/game_stat_team.txt     the same for each team\n"
        + by_mode(mode, CLIP_LAYOUT) +
        "    NBA/<season>/players/<player_id>/documents/\n"
        "        entity_info.json              the player's name, team and games played that "
        "season\n"
        "        season_stat_player.txt        that player's per-period season averages\n"
        "    NBA/<season>/teams/<team_id>/documents/       the same two files for a team\n\n"
        "[Sizes] A recap is about 4 KB and a box score about 10 KB, so either can be read "
        "whole. " + by_mode(mode, LARGE_FILES).format(metadata_size=metadata_size)
        + " Search inside them instead, or read a named part.\n\n"
        "[Inside clips_metadata.json] It is indented JSON, so searching it returns one line at "
        "a time. " + by_mode(mode, INSIDE_CLIPS) + " Consecutive clips can overlap, so the "
        "same play may appear in two of them. Count each play once.\n\n"
        + RAW_FILES_EXAMPLES + "\n\n" + by_mode(mode, CLIP_EXAMPLES))


def description(name: str, mode: str, root: Path) -> str:
    """The sport-specific description of this corpus and video mode."""
    sport = json.loads((Path(root) / "metadata.json").read_text()).get("sport")
    if sport == "soccer":
        text = descriptions_soccer
    elif sport == "hockey":
        text = descriptions_hockey
    elif sport == "basketball":
        return flat_es(mode) if name == "flat_es" else raw_files(mode, root)
    else:
        raise ValueError(f"no descriptions for sport {sport!r}")
    if name == "flat_es":
        return text.flat_es(mode, Path(root))
    return text.raw_files(mode, Path(root), season_span)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=VIDEO_MODES, required=True)
    parser.add_argument("--names", nargs="+", choices=NAMES, required=True,
                        help="the representations whose descriptions to write")
    args = parser.parse_args()
    folder = descriptions_root(args.root)
    texts = {name: description(name, args.mode, args.root) for name in args.names}
    existing = [name for name in texts if (folder / f"{name}.txt").exists()]
    if existing:
        raise SystemExit(f"{folder} already holds {existing}; a description is edited where it is, "
                         f"never written over")
    folder.mkdir(exist_ok=True)
    for name, text in texts.items():
        (folder / f"{name}.txt").write_text(text.rstrip("\n") + "\n")
        print(f"wrote {folder / name}.txt ({len(text)} characters)")


if __name__ == "__main__":
    main()
