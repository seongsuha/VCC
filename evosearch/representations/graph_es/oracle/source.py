"""Source records for an Event–Player graph and its written documents."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Iterator

from evosearch.corpus import CorpusSpec
from evosearch.ingest import chunk, playbyplay, sources
from evosearch.ingest.records import Record
from evosearch.representations.graph_es.oracle import soccer

#: Internal inputs consumed by the graph derivation pass.
PLAYER_INPUT = "player_input"
GAME_INPUT = "game_input"


@dataclass(frozen=True, slots=True)
class Inventory:
    """Public document types and video availability within a corpus scope."""

    document_types: frozenset[str]
    has_video: bool


def inventory(corpus: CorpusSpec) -> Inventory:
    """Return scoped source availability without reading evidence text."""
    games = tuple(corpus.games())
    documents = {kind for game in games for kind in sources.DOCUMENT_TYPES if kind in game.files}
    for entities, kind in ((corpus.season_players(), "season_stat_player"),
                           (corpus.season_teams(), "season_stat_team")):
        if next(entities, None) is not None:
            documents.add(kind)
    return Inventory(frozenset(documents), any("clips_metadata" in game.files for game in games))


def records(corpus: CorpusSpec) -> Iterator[Record]:
    """Yield document chunks, season players, and canonical events for each game."""
    if corpus.sport not in ("basketball", "soccer") or corpus.video_mode != "oracle":
        raise ValueError("graph_es requires an Oracle basketball or soccer corpus")
    yield from chunk.sentences(sources.iter_records(corpus, sources.DOCUMENT_TYPES),
                               window=chunk.DEFAULT_WINDOW)
    for player in corpus.season_players():
        info = player.info
        meta = {"player_id": player.entity_id, "name": info["entity_name"]}
        prefix = player.season
        if corpus.sport == "soccer":
            league = info["league"]
            if league not in corpus.leagues or (player.id_league is not None
                                                and player.id_league != league):
                raise ValueError(f"{player.entity_id}: player league disagrees with corpus")
            meta.update(league=league, teams=[team["team_name"] for team in info["teams"]])
            prefix = f"{league}/{player.season}"
        yield Record(doc_id=f"{prefix}/{player.entity_id}#player", doc_type=PLAYER_INPUT,
                     text="", sport=player.sport, season=player.season, meta=meta)
    for game in corpus.games():
        if corpus.sport == "soccer" and "clips_metadata" not in game.files:
            continue
        info = game.info
        clips = json.loads(game.files["clips_metadata"].read_text())
        teams = [info["team1"], info["team2"]]
        meta = {"date": info["date"], "teams": teams}
        if corpus.sport == "soccer":
            if game.league not in ("EPL", "LaLiga"):
                raise ValueError(f"{game.game_id}: unsupported Soccer league {game.league!r}")
            assembled = soccer.assemble(clips, game.game_id, tuple(teams))
            meta.update(league=game.league, events=assembled.events, source_audit=assembled.audit)
        else:
            meta["events"] = playbyplay.assemble(clips, game.game_id)
        yield Record(doc_id=f"{game.game_id}#input", doc_type=GAME_INPUT, text="",
                     sport=game.sport, season=game.season, game_id=game.game_id, meta=meta)
