"""Default caption inputs and public documents for graph derivation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Iterator

from evosearch.corpus import SOCCER_LEAGUES, CorpusSpec, Game
from evosearch.ingest import chunk, sources
from evosearch.ingest.records import Record
from evosearch.ingest.video_sources import InvalidWindow, VideoCoverage, read_default_windows
from . import clock as clocks
from .events import GameInput, SourceClip, UnavailableClip

#: Internal record types consumed before indexable graph records are emitted.
PLAYER_INPUT = "player_input"
GAME_INPUT = "game_input"


@dataclass(frozen=True, slots=True)
class Inventory:
    """Public document types and video availability within a corpus scope."""

    document_types: frozenset[str]
    has_video: bool


def _require_default(corpus: CorpusSpec) -> None:
    if corpus.sport not in ("basketball", "soccer") or corpus.video_mode != "default":
        raise ValueError("graph_es in default video mode requires Basketball or Soccer")
    if corpus.metadata.get("sport") != corpus.sport:
        raise ValueError("Default Graph corpus sport disagrees with its metadata")


def inventory(corpus: CorpusSpec) -> Inventory:
    """Return source availability without reading evidence text."""
    _require_default(corpus)
    games = tuple(corpus.games())
    documents = {kind for game in games for kind in sources.DOCUMENT_TYPES if kind in game.files}
    for entities, kind in ((corpus.season_players(), "season_stat_player"),
                           (corpus.season_teams(), "season_stat_team")):
        if next(entities, None) is not None:
            documents.add(kind)
    return Inventory(frozenset(documents), any("clips_metadata" in game.files for game in games))


def records(corpus: CorpusSpec) -> Iterator[Record]:
    """Yield document chunks, public identities and ordered per-game caption inputs."""
    _require_default(corpus)
    yield from chunk.sentences(sources.iter_records(corpus, sources.DOCUMENT_TYPES),
                               window=chunk.DEFAULT_WINDOW)
    for player in corpus.season_players():
        info = player.info
        if (info.get("entity_type") != "player" or info.get("entity_id") != player.entity_id
                or info.get("season") != player.season):
            raise ValueError(f"{player.entity_id}: conflicting public player identity")
        meta = {"player_id": player.entity_id, "name": info["entity_name"]}
        prefix = player.season
        if corpus.sport == "soccer":
            league = info.get("league")
            teams = info.get("teams")
            if (league not in corpus.leagues or player.id_league not in (None, league)
                    or not isinstance(teams, list) or not teams
                    or any(not isinstance(team, dict) or not isinstance(team.get("team_name"), str)
                           or not team["team_name"].strip() for team in teams)):
                raise ValueError(f"{player.entity_id}: conflicting public Soccer player metadata")
            meta.update(league=league, teams=[team["team_name"] for team in teams])
            prefix = f"{league}/{player.season}"
        yield Record(doc_id=f"{prefix}/{player.entity_id}#player", doc_type=PLAYER_INPUT,
                     text="", sport=player.sport, season=player.season, meta=meta)
    for game in corpus.games():
        windows = (json.loads(game.files["clips_metadata"].read_text())
                   if "clips_metadata" in game.files else None)
        value = read_game(game, windows)
        yield Record(doc_id=f"{game.game_id}#input", doc_type=GAME_INPUT, text="",
                     sport=game.sport, season=game.season, game_id=game.game_id,
                     meta={"input": value})


def read_game(game: Game, windows: dict[str, Any] | None) -> GameInput:
    """Return validated original captions and coverage without semantic extraction."""
    info = game.info
    if game.sport == "soccer" and (
            game.league not in SOCCER_LEAGUES or info.get("league") != game.league
            or info.get("game_id") != game.game_id or info.get("season") != game.season):
        raise ValueError(f"{game.game_id}: conflicting Soccer game identity")
    has_video = "clips_metadata" in game.files
    if not has_video:
        if game.sport == "basketball":
            raise ValueError(f"{game.game_id}: no Default clips metadata")
        if windows is not None:
            raise ValueError(f"{game.game_id}: unexpected clips for a no-video game")
        return GameInput(game_id=game.game_id, season=game.season, date=info["date"],
                         teams=(info["team1"], info["team2"]), clips=(), source_windows=0,
                         unavailable=(), sport=game.sport, league=game.league, has_video=False)
    if not isinstance(windows, dict) or windows.get("game_id") != game.game_id:
        raise InvalidWindow(f"{game.game_id}: clips metadata names a different game")
    stored = windows.get("windows")
    if not isinstance(stored, dict):
        raise InvalidWindow(f"{game.game_id}: clips metadata has no windows mapping")
    positions = {}
    previous = None
    for position, (clip_id, window) in enumerate(stored.items(), 1):
        order = _placement(clip_id, window, sport=game.sport)
        if previous is not None and order < previous:
            raise InvalidWindow(f"{clip_id}: clip windows are not in video order")
        previous = order
        positions[clip_id] = position

    coverage = VideoCoverage(video_mode="default")
    clips = []
    for record in read_default_windows(game, windows, coverage):
        meta = record.meta
        clock = stored[record.doc_id]["metadata"]["game_clock_window"]
        clips.append(SourceClip(
            clip_id=record.doc_id, game_id=game.game_id, season=game.season,
            date=meta["date"], teams=tuple(meta["game_teams"]), position=positions[record.doc_id],
            period=meta["period"], video_start=meta["video_window_start"],
            video_end=meta["video_window_end"], start_remaining=clock["start_remaining"],
            end_remaining=clock["end_remaining"], remaining_min=meta["time_remaining_min"],
            remaining_max=meta["time_remaining_max"], caption=record.text,
            sport=game.sport, league=game.league,
            start_elapsed=clock["start_elapsed"] if game.sport == "soccer" else None,
            end_elapsed=clock["end_elapsed"] if game.sport == "soccer" else None))
    unavailable = tuple(UnavailableClip(clip_id=clip_id, status=value["status"],
                                        reason=value["reason"])
                        for clip_id, value in coverage.unavailable.items())
    info = game.info
    return GameInput(game_id=game.game_id, season=game.season, date=info["date"],
                     teams=(info["team1"], info["team2"]), clips=tuple(clips),
                     source_windows=coverage.windows, unavailable=unavailable,
                     sport=game.sport, league=game.league, has_video=has_video)


def _placement(clip_id: str, window: Any, *, sport: str) -> tuple[int, float]:
    """Validate temporal placement and return its stable source-order key."""
    if not isinstance(clip_id, str) or not clip_id or not isinstance(window, dict):
        raise InvalidWindow("a Default window requires a nonempty ID and an object value")
    period = window.get("period")
    try:
        clocks.validate_period(period, sport=sport)
    except ValueError as error:
        raise InvalidWindow(f"{clip_id}: {error}") from None
    video, metadata = window.get("video_window"), window.get("metadata")
    if not isinstance(video, dict) or not isinstance(metadata, dict):
        raise InvalidWindow(f"{clip_id}: video_window and metadata must be objects")
    if type(video.get("period")) is not int or video["period"] != period:
        raise InvalidWindow(f"{clip_id}: video period disagrees with window period")
    start, end = video.get("start"), video.get("end")
    if (any(isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) for value in (start, end)) or not 0 <= start <= end):
        raise InvalidWindow(f"{clip_id}: invalid video interval")
    clock = metadata.get("game_clock_window")
    if not isinstance(clock, dict):
        raise InvalidWindow(f"{clip_id}: game_clock_window must be an object")
    duration = clocks.period_seconds(period, sport=sport)
    for name in ("start_remaining", "end_remaining"):
        value = clock.get(name)
        if not isinstance(value, str) or value.count(":") != 1:
            raise InvalidWindow(f"{clip_id}: {name} must be minutes:seconds")
        minutes, seconds = value.split(":")
        if (not minutes.isdigit() or not seconds.isdigit() or int(seconds) >= 60
                or int(minutes) * 60 + int(seconds) > duration):
            raise InvalidWindow(f"{clip_id}: {name} is outside the period clock")
    if sport == "soccer":
        try:
            clocks.interval(clock.get("start_elapsed"), clock.get("end_elapsed"),
                            period=period, sport=sport)
        except ValueError as error:
            raise InvalidWindow(f"{clip_id}: {error}") from None
    return period, float(start)
