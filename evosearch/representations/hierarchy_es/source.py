"""Corpus inputs for the temporal hierarchy.

This module fixes the schedule topology from game metadata and reads one game's periods and
mode-specific video entries at a time. It does not create hierarchy records.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Iterator

from evosearch.corpus import SOCCER_LEAGUES, CorpusSpec, Game
from evosearch.ingest import playbyplay, sources
from evosearch.ingest.records import Record
from evosearch.representations.hierarchy_es import default, soccer
from evosearch.representations.hierarchy_es.content import Entry

__all__ = ["GAME_INPUT", "GamePlan", "Inventory", "game_inputs", "inventory", "schedule",
           "validate_mode"]

#: The internal source type that carries one game's hierarchy compilation inputs.
GAME_INPUT = "game_input"

#: Source season types and the hierarchy phases they name.
PHASES = {
    "regular-season": "regular",
    "play-in-season": "play-in",
    "post-season": "post",
}

#: The order in which a season exposes its phases.
PHASE_ORDER = ("regular", "play-in", "post")

#: A period section heading in either basketball box-score document.
PERIOD_HEADING = re.compile(r"^## Period (?P<period>\d+)$")


#: Period numbers named by Soccer box-score section headings.
SOCCER_HALVES = {"## 1st Half": 1, "## 2nd Half": 2}

#: The sport and caption-mode combinations supported by the hierarchy.
SUPPORTED_CORPORA = frozenset({
    ("basketball", "oracle"), ("basketball", "default"), ("soccer", "oracle"),
    ("soccer", "default"),
})


@dataclass(frozen=True, slots=True)
class GamePlan:
    """One game's fixed place in the hierarchy and its source metadata."""

    game_id: str
    sport: str
    season: str
    date: str
    phase: str | None
    teams: tuple[str, str]
    final_scores: dict[str, int]
    parent_id: str
    position: int
    league: str
    has_video: bool
    video_mode: str


@dataclass(frozen=True, slots=True)
class Inventory:
    """The node and document availability declared by a public corpus scope."""

    sport: str
    phases: frozenset[str]
    has_video: bool
    document_types: frozenset[str]
    video_mode: str


def schedule(corpus: CorpusSpec) -> tuple[GamePlan, ...]:
    """Return the scoped games with deterministic parents and sibling positions."""
    _validate_corpus(corpus)

    games: list[dict] = []
    for game in corpus.games():
        info = game.info
        played = info.get("date")
        try:
            date.fromisoformat(played)
        except (TypeError, ValueError):
            raise ValueError(f"{game.game_id}: invalid game date {played!r}") from None
        phase = _phase(game) if corpus.sport == "basketball" else None
        if corpus.sport == "soccer" and game.league not in SOCCER_LEAGUES:
            raise ValueError(f"{game.game_id}: unsupported Soccer league {game.league!r}")
        teams = (info.get("team1"), info.get("team2"))
        if any(not isinstance(team, str) or not team for team in teams):
            raise ValueError(f"{game.game_id}: game teams must be non-empty strings")
        scores = (info.get("team1_score"), info.get("team2_score"))
        if any(not isinstance(score, int) or isinstance(score, bool) for score in scores):
            raise ValueError(f"{game.game_id}: final scores must be integers")
        games.append({
            "game_id": game.game_id,
            "sport": game.sport,
            "season": game.season,
            "date": played,
            "phase": phase,
            "league": game.league,
            "has_video": "clips_metadata" in game.files,
            "video_mode": corpus.video_mode,
            "teams": teams,
            "final_scores": dict(zip(teams, scores)),
        })
    if not games:
        raise ValueError("hierarchy_es requires at least one scoped game")

    placed: dict[str, tuple[str, int]] = {}
    if corpus.sport == "soccer":
        groups = _group(games, lambda game: (
            game["league"], game["season"], game["date"][:7],
        ))
        for (league, season, month), members in groups.items():
            _place(placed, members, f"{league}/{season}/{month}")
    else:
        _place_basketball(placed, games)
    return tuple(GamePlan(parent_id=placed[game["game_id"]][0],
                          position=placed[game["game_id"]][1], **game)
                 for game in games)


def inventory(corpus: CorpusSpec) -> Inventory:
    """Return scoped availability from metadata without reading evidence text."""
    _validate_corpus(corpus)
    games = tuple(corpus.games())
    if not games:
        raise ValueError("hierarchy_es requires at least one scoped game")
    phases = frozenset(_phase(game) for game in games) if corpus.sport == "basketball" else frozenset()
    document_types = {kind for game in games for kind in sources.DOCUMENT_TYPES if kind in game.files}
    for entities, kind in ((corpus.season_players(), "season_stat_player"),
                           (corpus.season_teams(), "season_stat_team")):
        if next(entities, None) is not None:
            document_types.add(kind)
    return Inventory(sport=corpus.sport, phases=phases,
                     has_video=any("clips_metadata" in game.files for game in games),
                     document_types=frozenset(document_types), video_mode=corpus.video_mode)


def _validate_corpus(corpus: CorpusSpec) -> None:
    """Require a supported sport and caption-mode combination."""
    validate_mode(corpus.sport, corpus.video_mode)


def validate_mode(sport: str, video_mode: str) -> None:
    """Require one of the hierarchy's supported corpus combinations."""
    if (sport, video_mode) not in SUPPORTED_CORPORA:
        raise ValueError(f"hierarchy_es does not support {sport!r} with video mode {video_mode!r}")


def _phase(game: Game) -> str:
    """Return the Basketball phase named by a game's metadata."""
    season_type = game.info.get("season_type")
    if season_type not in PHASES:
        raise ValueError(
            f"{game.game_id}: unknown season_type {season_type!r}; known: {sorted(PHASES)}"
        )
    return PHASES[season_type]


def _place_basketball(placed: dict[str, tuple[str, int]], games: list[dict]) -> None:
    """Place Basketball games under their phase, month or series."""
    by_season = _group(games, lambda game: game["season"])
    seasons = sorted(by_season, key=lambda season: (min(g["date"] for g in by_season[season]),
                                                    season))
    for season in seasons:
        by_phase = _group(by_season[season], lambda game: game["phase"])
        for phase in (name for name in PHASE_ORDER if name in by_phase):
            phase_id = f"{season}/{phase}"
            phase_games = by_phase[phase]
            if phase == "play-in":
                _place(placed, phase_games, phase_id)
                continue
            key = ((lambda game: game["date"][:7]) if phase == "regular"
                   else (lambda game: _series_id(game["teams"])))
            groups = _group(phase_games, key)
            if phase == "regular":
                ordered = sorted(groups)
            else:
                ordered = sorted(groups, key=lambda node: (
                    min(game["date"] for game in groups[node]), node,
                ))
            for node in ordered:
                _place(placed, groups[node], f"{phase_id}/{node}")


def game_inputs(corpus: CorpusSpec, plans: tuple[GamePlan, ...]) -> Iterator[Record]:
    """Yield one internal source record per planned game."""
    for plan in plans:
        if plan.sport != corpus.sport or plan.video_mode != corpus.video_mode:
            raise ValueError(f"{plan.game_id}: plan sport or video mode disagrees with the corpus")
        game = corpus.game(plan.game_id)
        periods, entries, audit = _game_content(game, plan.teams, video_mode=corpus.video_mode)
        meta = {"plan": plan, "periods": periods, "entries": entries}
        if audit is not None:
            meta["source_audit"] = audit
        yield Record(
            doc_id=f"{game.game_id}#input",
            doc_type=GAME_INPUT,
            text="",
            sport=game.sport,
            season=game.season,
            game_id=game.game_id,
            meta=meta,
        )


def _game_content(game: Game, teams: tuple[str, str], *,
                  video_mode: str) -> tuple[tuple[int, ...], tuple[Entry, ...], dict | None]:
    """Read one game's expected periods, video entries and optional source audit."""
    if game.sport == "soccer" and "clips_metadata" not in game.files:
        audit = ({"source_windows": 0, "source_captioned": 0, "unavailable": {}}
                 if video_mode == "default" else None)
        return (), (), audit
    team_periods = _periods(game.files["game_stat_team"].read_text(),
                            f"{game.game_id} team box", game.sport)
    player_periods = _periods(game.files["game_stat_player"].read_text(),
                              f"{game.game_id} player box", game.sport)
    if set(team_periods) != set(player_periods):
        raise ValueError(
            f"{game.game_id}: the box scores disagree on periods "
            f"{sorted(team_periods)} and {sorted(player_periods)}"
        )
    clips = json.loads(game.files["clips_metadata"].read_text())
    periods = tuple(sorted(team_periods))
    if video_mode == "default":
        entries, audit = default.read_entries(game, clips, periods)
        return periods, entries, audit
    entries = (soccer.assemble(clips, game.game_id, teams) if game.sport == "soccer"
               else playbyplay.assemble(clips, game.game_id))
    return periods, entries, None


def _periods(text: str, source: str, sport: str) -> tuple[int, ...]:
    """Return the period headings in a box score."""
    if sport == "soccer":
        headings = [line for line in text.splitlines() if line.startswith("## ")]
        if len(headings) != 2 or set(headings) != set(SOCCER_HALVES):
            raise ValueError(f"{source}: expected first- and second-half headings")
        return tuple(SOCCER_HALVES[line] for line in headings)
    if sport != "basketball":
        raise ValueError(f"{source}: unsupported hierarchy sport {sport!r}")
    periods: list[int] = []
    for line in text.splitlines():
        if not line.startswith("## Period "):
            continue
        match = PERIOD_HEADING.fullmatch(line)
        if match is None:
            raise ValueError(f"{source}: malformed period heading {line!r}")
        period = int(match.group("period"))
        if period < 1:
            raise ValueError(f"{source}: period must be positive, got {period}")
        periods.append(period)
    if not periods:
        raise ValueError(f"{source}: no period headings")
    if len(periods) != len(set(periods)):
        raise ValueError(f"{source}: duplicate period headings {periods}")
    return tuple(periods)


def _group(rows: list[dict], key) -> dict[str | tuple, list[dict]]:
    """Group rows without changing their order within a group."""
    grouped: dict[str | tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault(key(row), []).append(row)
    return grouped


def _place(placed: dict[str, tuple[str, int]], games: list[dict], parent_id: str) -> None:
    """Record each game's position under one parent."""
    for position, game in enumerate(sorted(games, key=lambda row: (row["date"], row["game_id"]))):
        placed[game["game_id"]] = parent_id, position


def _series_id(teams: tuple[str, str]) -> str:
    """Return the deterministic ID component for a pair of postseason teams."""
    normalized = [re.sub(r"\s+", "_", team.strip()) for team in sorted(teams)]
    return "_vs_".join(normalized)
