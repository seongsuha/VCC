"""Descriptions of the files and evidence in a Hockey inference corpus."""

import json
from pathlib import Path


def _corpus_description(mode: str, root: Path) -> str:
    md = json.loads((root / "metadata.json").read_text())
    if mode not in {"oracle", "default"}: raise ValueError(mode)
    seasons = ", ".join(sorted({g["season"] for g in md["games"].values()}))
    video = ("recorded event captions" if mode == "oracle" else
             "one caption generated from the video frames, or an explicit unavailable status")
    return (
        f"This NHL Hockey corpus contains {len(md['games'])} games from seasons {seasons}.\n"
        "Game documents contain available reports and player/team statistics by period. "
        "Season documents contain per-game averages by period; games played is the aggregation denominator. "
        "Statistics explicitly marked unavailable are not zeros.\n"
        f"Video windows cover regulation periods P1, P2, and P3 and contain {video}. "
        "The video timestamp locates the window in that period's video. The approximate game clock counts down "
        "from 20:00 within each regulation period and stops during stoppages. Overlapping windows can show the same play.\n"
        "Full-game statistics and final scores include annotated overtime and shootout handling. "
        "Shootout successes are separate from ordinary player/team goals. Regulation video scores need not equal the final score. "
        "Team1/team2 ordering does not identify home and away teams.\n"
    )


def flat_es(mode: str, root: Path) -> str:
    return _corpus_description(mode, root) + "\n{paging}\n"


def raw_files(mode: str, root: Path, season_span=None) -> str:
    return _corpus_description(mode, root) + (
        "\nFiles are located through metadata.json, with game, player-season, and team-season entries.\n"
        "NHL/<season>/games/<game_id>/documents/: game_info.json, game_stat_player.txt, "
        "game_stat_team.txt, and espn_report.txt when available.\n"
        "NHL/<season>/games/<game_id>/clips/clips_metadata.json exists only for games with video. "
        "Its windows contain period and video_window; metadata holds game_clock_window and events. "
        "Game-clock fields are start_elapsed, end_elapsed, start_remaining, and end_remaining.\n"
        "NHL/<season>/players/<player_id>/documents/ and teams/<team_id>/documents/ contain entity_info.json "
        "and the corresponding season_stat_player.txt or season_stat_team.txt.\n"
    )
