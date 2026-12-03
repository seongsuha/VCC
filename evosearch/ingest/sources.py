"""Corpus files → records. The only code in the system that opens a corpus file.

Everything above works with `Record` objects. This module is deliberately **policy-free**: it
reads what is on disk and labels it. *Which* record types enter an index is
`Representation.sources()` selecting, one layer up.

    read_espn_report          ─┐
    read_game_stat_player      │
    read_game_stat_team        ├─  document records
    read_season_stat_player    │
    read_season_stat_team     ─┘
    clip windows              ──  one per clip, its text as the mode says

The clip readers live next door in `video_sources.py`, one per video mode — they are the only ones
that have to understand game clocks and window placement. Which one runs is the corpus's mode.

**A document's teams and players come from the documents.** A game's two teams are in its
`game_info.json` and its players are in its box score, so nothing about a document depends on what
a clip's text happens to be in either mode.

Three things this deliberately does not do:

  · No `home_team` / `away_team`. The corpus names a game's teams `team1` / `team2`, a pair that
    says nothing about venue, and nothing here infers venue.
  · No rewriting of document text, such as turning line breaks into sentence ends. The text is
    kept as written, and splitting it into sentences is `chunk.py`'s job.
  · Season stats come from the `season_players` / `season_teams` sections of `metadata.json`
    rather than from entity-typed entries mixed into the game map.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from evosearch.corpus import CorpusSpec, Entity, Game
from evosearch.ingest.records import Record, entity_doc_id, game_doc_id
from evosearch.ingest.video_sources import (VIDEO_TYPE, WINDOWS_FILE, VideoCoverage,
                                            read_default_windows, read_oracle_windows)

__all__ = [
    "DOCUMENT_TYPES", "VIDEO_TYPE", "ALL_TYPES",
    "read_espn_report", "read_game_stat_player", "read_game_stat_team",
    "read_season_stat_player", "read_season_stat_team",
    "records_for_game", "records_for_entity", "iter_records",
]

DOCUMENT_TYPES = ("espn_report", "game_stat_player", "game_stat_team",
                  "season_stat_player", "season_stat_team")
ALL_TYPES = DOCUMENT_TYPES + (VIDEO_TYPE,)

_GAME_DOC_TYPES = ("espn_report", "game_stat_player", "game_stat_team")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _players_from_stat_text(text: str) -> list[str]:
    """The player roster in a game_stat_player body, in the order it lists them.

    A player is a `Player Name: <stats>` line in a team's block: after a `### Team` header and
    before the next header or blank line. A line outside every block, such as a closing legend,
    names no player.
    """
    seen: set[str] = set()
    out: list[str] = []
    in_team = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("###"):
            in_team = True
            continue
        if not s or s.startswith("#"):
            in_team = False
            continue
        if not in_team or ":" not in s:
            continue
        name = s.split(":", 1)[0].strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _game_meta(game: Game) -> dict[str, Any]:
    """What every document of a game carries: when it was, who played it, how it ended.

    `game_info.json` is metadata, never a record: it is structured data rather than prose, and
    indexing it as text would put a JSON blob in the search results. Its fields ride along on every
    record instead, so they are filterable and visible on any hit.
    """
    info = game.info
    return {
        "date": info["date"],
        "season_type": info["season_type"],
        "teams": [info["team1"], info["team2"]],
        "final_score": {info["team1"]: info["team1_score"],
                        info["team2"]: info["team2_score"]},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Document readers
# ─────────────────────────────────────────────────────────────────────────────

#: The one game document that carries a player list: the per-game player sheet, labelled with the
#: roster it lists itself.
#:
#: A team sheet names no players at all. **A press recap is the subtle one.** Labelled with the
#: game's whole roster it would claim to be "about" every player who appeared, so filtering recaps by
#: a player would return every game they played in — hundreds — rather than recaps about them, and
#: the filter would read as meaningful while meaning almost nothing. The per-season player sheet
#: carries exactly one name, which is a filter worth having.
_WITH_PLAYERS = "game_stat_player"


def _game_document(game: Game, doc_type: str, meta: dict[str, Any]) -> Record:
    text = game.files[doc_type].read_text(encoding="utf-8")
    meta = dict(meta)
    if doc_type == _WITH_PLAYERS:
        meta["players"] = _players_from_stat_text(text)
    return Record(
        doc_id=game_doc_id(game.game_id, doc_type),
        doc_type=doc_type,
        text=text,
        sport=game.sport,
        season=game.season,
        game_id=game.game_id,
        meta=meta,
    )


def read_espn_report(game: Game, meta: dict[str, Any]) -> Record:
    return _game_document(game, "espn_report", meta)


def read_game_stat_player(game: Game, meta: dict[str, Any]) -> Record:
    return _game_document(game, "game_stat_player", meta)


def read_game_stat_team(game: Game, meta: dict[str, Any]) -> Record:
    return _game_document(game, "game_stat_team", meta)


def _entity_document(entity: Entity, doc_type: str) -> Record:
    info = entity.info
    meta: dict[str, Any] = {
        "entity_type": entity.entity_type,
        "entity_id": entity.entity_id,
        "entity_name": info["entity_name"],
        "games_played": info.get("games_played"),
    }
    if entity.entity_type == "player" and "teams" in info:
        # a corpus whose players can play for several teams in one season lists each of them
        meta["players"] = [info["entity_name"]]
        meta["teams"] = [team["team_name"] for team in info["teams"]]
    elif entity.entity_type == "player":
        meta["players"] = [info["entity_name"]]
        meta["teams"] = [info["team_name"]] if info.get("team_name") else []
    else:
        meta["teams"] = [info["entity_name"]]
    if "merged_from" in info:
        # this record combines two entity ids that shared a name
        meta["merged_from"] = info["merged_from"]
    return Record(
        doc_id=entity_doc_id(entity.entity_type, entity.entity_id, entity.season, doc_type,
                             entity.id_league),
        doc_type=doc_type,
        text=entity.files[doc_type].read_text(encoding="utf-8"),
        sport=entity.sport,
        season=entity.season,
        game_id=None,
        meta=meta,
    )


def read_season_stat_player(entity: Entity) -> Record:
    return _entity_document(entity, "season_stat_player")


def read_season_stat_team(entity: Entity) -> Record:
    return _entity_document(entity, "season_stat_team")


# ─────────────────────────────────────────────────────────────────────────────
# Iteration
# ─────────────────────────────────────────────────────────────────────────────

def records_for_game(game: Game, doc_types: Iterable[str],
                     coverage: VideoCoverage | None = None) -> Iterator[Record]:
    """Every record belonging to one game.

    A game has a record for each file its `metadata.json` entry names: a soccer game with no recap
    has no `espn_report` record, and one with no video has no clip records.

    Clip records need `coverage`, whose mode chooses the reader and which collects the windows that
    reader leaves out; asking for clips without it raises. The windows file is the expensive read in
    the corpus, so it is opened only when clips are wanted.
    """
    wanted = set(doc_types)
    meta = _game_meta(game)

    for doc_type in _GAME_DOC_TYPES:
        if doc_type in wanted and doc_type in game.files:
            yield _game_document(game, doc_type, meta)

    if VIDEO_TYPE not in wanted:
        return
    if coverage is None:
        raise ValueError(f"{game.game_id}: clip records were asked for with no coverage to report to")
    if WINDOWS_FILE not in game.files:
        return
    windows = json.loads(game.files[WINDOWS_FILE].read_text())
    if coverage.video_mode == "oracle":
        yield from read_oracle_windows(game, windows, coverage)
    else:
        yield from read_default_windows(game, windows, coverage)


def records_for_entity(entity: Entity) -> Iterator[Record]:
    yield _entity_document(entity, f"season_stat_{entity.entity_type}")


def iter_records(corpus: CorpusSpec, doc_types: Iterable[str],
                 coverage: VideoCoverage | None = None) -> Iterator[Record]:
    """Every record in scope.

    Clip records need `coverage`, of the corpus's own mode.
    """
    wanted = set(doc_types)
    unknown = wanted - set(ALL_TYPES)
    if unknown:
        raise ValueError(f"unknown doc_type(s): {sorted(unknown)}; known: {list(ALL_TYPES)}")
    if coverage is not None and coverage.video_mode != corpus.video_mode:
        raise ValueError(f"{coverage.video_mode} coverage for a {corpus.video_mode} corpus")

    for game in corpus.games():
        yield from records_for_game(game, wanted, coverage=coverage)

    if "season_stat_player" in wanted:
        for entity in corpus.season_players():
            yield from records_for_entity(entity)
    if "season_stat_team" in wanted:
        for entity in corpus.season_teams():
            yield from records_for_entity(entity)
