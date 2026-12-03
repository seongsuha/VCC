"""Public corpus text for the Default Event–Player graph interface."""

SOURCE_CONTEXT_PREFIX = "\n\nSource caption context:\n"

#: Corpus description published separately for the Default Graph interface.
CORPUS_DESCRIPTION = r'''A corpus of NBA games. Each game has:

- [espn_report]: Post-game news reports and summaries, containing narrative descriptions of games that highlight interesting moments and noteworthy highlights.

- [game_stat_player, game_stat_team]: Total counts of performance metrics (points, shots attempted, assists) for players and teams in a game, broken down by quarter. The numbers are not about certain plays. They are total counts of the metrics, listed in an arbitrary order, unrelated to the sequence of plays.

- [season_stat_player, season_stat_team]: Average performance metrics (points per game, average assists) across an entire season, including averages for each quarter. Each document covers a single player or a single team for one season.

- [events]: Game play represented as individual Events compiled from generated video captions. Each Event describes one action and carries its source clip's period and game-clock range. The game clock is an estimate, good to a few seconds. Repeated observations are merged conservatively, so some duplicate actions may remain. Source-caption context accompanying an action is labeled separately.

Events and Players form a graph within each game. Events connect to the Players explicitly identified in their actions through the supported involvement relations. A participant without a unique public player identity has no Player connection. Each Player node represents a player in that game, and all connections stay within the same game. Events also have previous and next Event links.

{paging}

[Examples] One example of each source.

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
    28.4 points, 11.6 rebounds, 8.4 assists, 1.9 steals, 1.7 turnovers, 4.4 fouls, 10.5 field goals made, 22.6 field goals attempted, 6.7 two pointers made, 12.7 two pointers attempted, 3.8 three pointers made, 10.0 three pointers attempted, 3.6 free throws made, 4.4 free throws attempted

event — 176182:event:176182_94#a1
    Fred VanVleet secured a rebound.

    Source caption context:
    The teams competing are the New Orleans Pelicans and the Toronto Raptors, with the current score at 33 - 50 following the shot.'''
