"""Game-scoped Event and Player nodes and their involvement connections."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterator

from evosearch.ingest.playbyplay import Event
from evosearch.ingest.records import Record
from evosearch.representations.graph_es.oracle import relations
from evosearch.representations.graph_es.oracle.players import SoccerPlayers
from evosearch.representations.graph_es.oracle.soccer_relations import SoccerRelations


def game_nodes(game: Record, names: dict[tuple[str, str], str] | SoccerPlayers,
               *, soccer_grammar: SoccerRelations | None = None) -> Iterator[Record]:
    """Yield a game's ordered Events and its connected game-scoped Players."""
    events = game.meta["events"]
    by_event: dict[str, dict[str, set[str]]] = {}
    by_player: dict[str, list[dict]] = defaultdict(list)
    player_names: dict[str, str] = {}
    for event in events:
        links: dict[str, set[str]] = defaultdict(set)
        if game.sport == "soccer":
            if not isinstance(names, SoccerPlayers) or soccer_grammar is None:
                raise ValueError("Soccer graph construction requires its public identity catalog and grammar")
            pairs = soccer_grammar.participants(event, league=game.meta["league"], season=game.season)
        else:
            pairs = relations.participants(event)
        for name, relation in pairs:
            if game.sport == "soccer":
                person = names.resolve(name, league=game.meta["league"], season=game.season,
                                       teams=tuple(game.meta["teams"]),
                                       context=f"{game.game_id}/{event.event_id}")
                if person is None:
                    continue
                player_id, name = person.player_id, person.name
            else:
                key = game.season, name
                if key not in names:
                    raise ValueError(f"{game.game_id}: event {event.event_id!r} names player {name!r} "
                                     f"with no ID in {game.season}")
                player_id = names[key]
            if player_id in player_names and player_names[player_id] != name:
                raise ValueError(f"{game.game_id}: player ID {player_id!r} has multiple names")
            player_names[player_id] = name
            links[player_id].add(relation)
        by_event[event.event_id] = links
        for player_id, labels in links.items():
            by_player[player_id].append({"node_id": _event_id(game.game_id, event.event_id),
                                         "node_type": "event", "relations": sorted(labels),
                                         "period": event.period, "game_clock": event.clock})

    league = {"league": game.meta["league"]} if game.sport == "soccer" else {}
    for position, event in enumerate(events):
        neighbors = [{"node_id": _player_id(game.game_id, player_id), "node_type": "player",
                      "relations": sorted(labels), "player_name": player_names[player_id]}
                     for player_id, labels in sorted(by_event[event.event_id].items(),
                                                     key=lambda pair: (player_names[pair[0]],
                                                                       pair[0]))]
        previous = _locator(game.game_id, events[position - 1]) if position else None
        following = _locator(game.game_id, events[position + 1]) if position + 1 < len(events) else None
        minutes, seconds = map(int, event.clock.split(":"))
        yield Record(doc_id=_event_id(game.game_id, event.event_id), doc_type="event",
                     text=event.caption, sport=game.sport, season=game.season, game_id=game.game_id,
                     meta={**league, "node_type": "event", "season": game.season, "game_id": game.game_id,
                           "date": game.meta["date"], "teams": game.meta["teams"],
                           "period": event.period, "game_clock": event.clock,
                           "clock_seconds": minutes * 60 + seconds, "position": position,
                           "navigation": {"previous": previous, "next": following},
                           "adjacency": {"neighbors": neighbors}})
    for player_id in sorted(by_player, key=lambda value: (player_names[value], value)):
        yield Record(doc_id=_player_id(game.game_id, player_id), doc_type="player", text="",
                     sport=game.sport, season=game.season, game_id=game.game_id,
                     meta={**league, "node_type": "player", "game_id": game.game_id,
                           "player_id": player_id, "player_name": player_names[player_id],
                           "adjacency": {"neighbors": by_player[player_id]}})


def _event_id(game_id: str, event_id: str) -> str:
    return f"{game_id}:event:{event_id}"


def _player_id(game_id: str, player_id: str) -> str:
    return f"{game_id}:player:{player_id}"


def _locator(game_id: str, event: Event) -> dict:
    return {"node_id": _event_id(game_id, event.event_id), "period": event.period,
            "game_clock": event.clock}
