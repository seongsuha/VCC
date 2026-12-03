"""Render a supported Hierarchy corpus description to a new file.

This is an offline corpus-preparation command, not part of representation attach or evaluation.
The caller chooses the output path; an existing file is never replaced.
"""

from __future__ import annotations

import argparse
from pathlib import Path


#: The document-source introduction shared with the Flat corpus description.
DOCUMENT_SOURCES = """A corpus of NBA games. Each game has:

- [espn_report]: Post-game news reports and summaries, containing narrative descriptions of games that highlight interesting moments and noteworthy highlights.

- [game_stat_player, game_stat_team]: Total counts of performance metrics (points, shots attempted, assists) for players and teams in a game, broken down by quarter. The numbers are not about certain plays. They are total counts of the metrics, listed in an arbitrary order, unrelated to the sequence of plays.

- [season_stat_player, season_stat_team]: Average performance metrics (points per game, average assists) across an entire season, including averages for each quarter. Each document covers a single player or a single team for one season."""

#: The written-document examples shared with the Flat corpus description.
DOCUMENT_EXAMPLES = """[Examples] One real record of each source.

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

#: The Segment evidence unit and its temporal navigation structure.
SEGMENT_SOURCES = """- [segments]: Game play for each game, compiled from video event captions into fixed intervals of the period's game clock. Each Segment contains one event per line. Regulation quarters are divided into four three-minute Segments, and overtime periods are divided into two two-and-a-half-minute Segments. The game clock is an estimate, good to a few seconds.

The Segments are organized in a temporal hierarchy of seasons, phases, regular-season months or postseason series, games, periods, and Segments. Regular-season games are grouped by calendar month, postseason games by playoff series, and play-in games directly under the play-in phase."""

#: Opening event lines from the same game as the written-document examples.
SEGMENT_EXAMPLE = """segment — opening lines from 176182#p1#s1
    [Q1 11:50] [Toronto Raptors] Pascal Siakam (#43) assisted by Fred VanVleet (Score: New Orleans Pelicans 0 - 0 Toronto Raptors).
    [Q1 11:50] [Toronto Raptors] Pascal Siakam (#43) performed 2 PT Made from Restricted Area with a Floater during a Hand offs involving a Drives Left with the Right hand while contested guarded by Brandon Ingram (Score: New Orleans Pelicans 0 - 2 Toronto Raptors)."""


#: The generated-caption evidence unit and its temporal navigation structure.
DEFAULT_SEGMENT_SOURCES = """- [segments]: Game play for each game, compiled from clip captions into fixed intervals of the period's game clock. Each clip caption is generated from the clip's frames by a video captioning model and is shown with its game-clock range. Regulation quarters are divided into four three-minute Segments, and overtime periods are divided into two two-and-a-half-minute Segments. The game clock is an estimate, good to a few seconds. The n_captions field counts clip captions in a Segment. Clips and adjacent Segments can overlap, so the same play may appear more than once. Count each play once.

The Segments are organized in a temporal hierarchy of seasons, phases, regular-season months or postseason series, games, periods, and Segments. Regular-season games are grouped by calendar month, postseason games by playoff series, and play-in games directly under the play-in phase."""

#: Opening generated captions from the written-document example game.
DEFAULT_SEGMENT_EXAMPLE = """segment — opening captions from 176182#p1#s1
    [Q1 12:00–11:49] Derrick Jones Jr. assisted Rodney McGruder, who made a 3-point jumper from the wing during a catch-and-shoot with his right hand, uncontested by defender Kenrich Williams. The teams are the New Orleans Pelicans and the Miami Heat, with the current score at 10 - 13 following the shot.
    [Q1 11:45–11:31] Anthony Davis delivered a precise assist to Julius Randle as Danny Green committed a foul. The matchup features the New Orleans Pelicans against the Toronto Raptors, with the current score standing at 2 - 0."""


#: The Soccer document-source introduction shared with Flat.
SOCCER_DOCUMENT_SOURCES = """A corpus of soccer games from the English Premier League (EPL) and Spain's LaLiga. Each game has:

- [espn_report]: Post-game news reports and summaries, containing narrative descriptions of games that highlight interesting moments and noteworthy highlights. About two thirds of the games have one.

- [game_stat_player, game_stat_team]: Total counts of performance metrics (goals, shots, passes, duels) for players and teams in a game, broken down by half. The numbers are not about certain plays. They are total counts of the metrics, listed in an arbitrary order, unrelated to the sequence of plays.

- [season_stat_player, season_stat_team]: Average performance metrics per game (goals per game, average passes) across one league's season, including averages for each half. Each document covers a single player or a single team for one season in one league."""


#: The Soccer Segment unit and temporal hierarchy.
SOCCER_SEGMENT_SOURCES = """- [segments]: Game play for the games that have video, about a third of them, compiled from video event captions into five-minute intervals of the match clock within each half. Each Segment contains the event captions for its interval. The game clock is approximate. The first half starts at 00:00 and the second half at 45:00; additional Segments cover recorded events in added time.

The Segments are organized in a temporal hierarchy of leagues, seasons, calendar months, games, halves, and Segments."""


#: The Soccer written-document examples shared with Flat.
SOCCER_DOCUMENT_EXAMPLES = """[Examples] One real record of each source.

espn_report
    Manchester United were beaten 1-0 at Old Trafford by Aston Villa on Saturday as Bruno Fernandes missed a stoppage-time penalty in their Premier League clash.
    With the game petering out to a goalless draw, Kortney Hause headed home in the 88th minute to seal the victory for the visitors.

game_stat_player
    # PLAYER STATS
    ## 1st Half
    ### Aston Villa
    D. Ings: 8/14 passes (57.1%, 1 long), 1 crosses, 4 defensive duels (0 won), 3 interceptions, 2/2 dribbles, 0/2 aerial duels, 1 fouls, positions [SS], Zones: [Attacking Midfield (Center): 2P; Attacking Midfield (Left): 1P; Attacking Third (Center): 3P; Attacking Third (Left): 4P; Center Midfield (Left): 1P; Defensive Midfield (Center): 1P; Penalty Area (Left): 2P]
    Douglas Luiz: 1 shots (0 on target), 10/11 passes (90.9%, 1 long), 4 defensive duels (2 won), 4 interceptions, 0/1 dribbles, 1/2 aerial duels, positions [CDM], Zones: [Attacking Midfield (Center): 4P; Attacking Third (Center): 1S/2P; Center Midfield (Center): 3P; Defensive Third (Center): 1P; Penalty Area (Left): 1P]

game_stat_team
    # TEAM STATS
    ## 1st Half
    Aston Villa: 4 shots (1 on target), 118/158 passes (74.7%, 16 long), 6 crosses, 37 defensive duels (7 won), 34 interceptions, 1 clearances, 8/9 dribbles, 7/14 aerial duels, 6 fouls, 1 corners, Zones: [Attacking Midfield (Center): 16P; Attacking Midfield (Left): 10P; Attacking Midfield (Right): 6P; Attacking Third (Center): 1S/11P; Attacking Third (Left): 18P; Attacking Third (Right): 2P; Center Midfield (Center): 17P; Center Midfield (Left): 17P; Center Midfield (Right): 6P; Defensive Midfield (Center): 8P; Defensive Midfield (Left): 3P; Defensive Midfield (Right): 9P; Defensive Third (Center): 23P; Defensive Third (Left): 1P; Defensive Third (Right): 1P; Penalty Area (Center): 3S/1P; Penalty Area (Left): 8P; Penalty Area (Right): 1P]

season_stat_player
    # SEASON STATS - K. Hause(Aston Villa)
    ## games played: 4

    ## 1st Half
    8.2/11.2 passes (73.3%, 3.0 long), 3.0 defensive duels (1.2 won), 1.2 interceptions, 2.0/2.8 aerial duels, 0.5 fouls, Zones: [Attacking Midfield (Center): 0.2P; Attacking Midfield (Left): 0.5P; Attacking Third (Left): 0.2P; Center Midfield (Center): 1.8P; Center Midfield (Left): 3.2P; Defensive Midfield (Center): 1.5P; Defensive Midfield (Left): 2.0P; Defensive Midfield (Right): 0.2P; Defensive Third (Center): 0.5P; Defensive Third (Left): 1.0P]

season_stat_team
    # SEASON TEAM STATS - Aston Villa
    ## games played: 19

    ## 1st Half
    0.7 goals, 0.5 assists, 5.0 shots (2.1 on target), 165.2/202.0 passes (81.8%, 21.2 long), 8.1 crosses, 30.6 defensive duels (6.2 won), 24.2 interceptions, 2.9 clearances, 7.7/11.1 dribbles, 7.7/17.3 aerial duels, 5.0 fouls, 0.8 yellow cards, 2.6 corners, 0.5 offsides, Zones: [Attacking Midfield (Center): 13.1P; Attacking Midfield (Left): 19.7P; Attacking Midfield (Right): 11.1P; Attacking Third (Center): 0.1G/1.6S/7.1P; Attacking Third (Left): 0.2S/15.5P; Attacking Third (Right): 0.1S/8.1P; Center Midfield (Center): 18.4P; Center Midfield (Left): 21.2P; Center Midfield (Right): 11.7P; Defensive Midfield (Center): 17.3P; Defensive Midfield (Left): 13.4P; Defensive Midfield (Right): 8.0P; Defensive Third (Center): 15.3P; Defensive Third (Left): 4.0P; Defensive Third (Right): 2.4P; Penalty Area (Center): 0.6G/2.7S/1.5P; Penalty Area (Left): 0.3S/8.2P; Penalty Area (Right): 0.1S/6.2P]"""


#: Opening Segment lines from the Soccer document-example game.
SOCCER_SEGMENT_EXAMPLE = """segment — opening lines from 5234867#p1#s1
    [1H 00:03] [Aston Villa] D. Ings made a backward pass to K. Hause (Score: Manchester United 0 - 0 Aston Villa).
    [1H 00:06] [Aston Villa] K. Hause made a lateral pass to E. Konsa (Score: Manchester United 0 - 0 Aston Villa)."""


#: The generated-caption unit in the Soccer hierarchy.
SOCCER_DEFAULT_SEGMENT_SOURCES = """- [segments]: Game play for games that have video, compiled from generated clip captions into five-minute intervals within each half. Captions are generated from video frames and are not recorded event logs. Each caption retains its full text and approximate time range and appears in every Segment its range intersects. Segment metadata reports n_captions, the number of included captions. Empty Segments contain no available captions.

The first half starts at 00:00 and the second half at 45:00 on the match clock. Additional Segments cover caption ranges in added time. The hierarchy consists of leagues, seasons, calendar months, games, halves, and Segments. Games without video remain Game leaves with their written documents."""


#: Complete captions from an added-time Soccer Segment.
SOCCER_DEFAULT_SEGMENT_EXAMPLE = """segment — captions from 5234873#p2#s11
    [2H 94:49–95:05] K. Schmeichel, the goalkeeper for Leicester City, executed a goal kick as J. Ayew, playing as a right winger for Crystal Palace, engaged in a duel with K. Dewsbury-Hall, the left central midfielder for Leicester City, but lost possession.
    [2H 95:00–95:10] The ball went out of play as J. Ayew, playing as a right winger for Crystal Palace, executed a throw-in during the match against Leicester City."""


def render(sport: str, video_mode: str) -> str:
    """Return the description template; reject unsupported sports and video modes."""
    if sport not in ("basketball", "soccer") or video_mode not in ("oracle", "default"):
        raise ValueError("hierarchy_es requires basketball or soccer with oracle or default video")
    if sport == "soccer":
        segment_sources = (SOCCER_DEFAULT_SEGMENT_SOURCES if video_mode == "default"
                           else SOCCER_SEGMENT_SOURCES)
        segment_example = (SOCCER_DEFAULT_SEGMENT_EXAMPLE if video_mode == "default"
                           else SOCCER_SEGMENT_EXAMPLE)
        return "\n\n".join((SOCCER_DOCUMENT_SOURCES, segment_sources, "{paging}",
                            SOCCER_DOCUMENT_EXAMPLES, segment_example))
    if video_mode == "default":
        return "\n\n".join((DOCUMENT_SOURCES, DEFAULT_SEGMENT_SOURCES, "{paging}",
                            DOCUMENT_EXAMPLES, DEFAULT_SEGMENT_EXAMPLE))
    return "\n\n".join((DOCUMENT_SOURCES, SEGMENT_SOURCES, "{paging}",
                        DOCUMENT_EXAMPLES, SEGMENT_EXAMPLE))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sport", required=True, choices=["basketball", "soccer"])
    parser.add_argument("--video-mode", required=True, choices=["oracle", "default"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        text = render(args.sport, args.video_mode)
    except ValueError as failure:
        parser.error(str(failure))
    with args.output.open("x", encoding="utf-8") as output:
        output.write(text + "\n")


if __name__ == "__main__":
    main()
