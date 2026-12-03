"""Canonical Event and Player Records with reciprocal game-local connections."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from evosearch.ingest.records import Record
from . import clock
from .events import CanonicalEvent, Canonicalization
from .prompts import SOURCE_CONTEXT_PREFIX
from .relations import PLAY_TYPE_RELATIONS


def event_text(event: CanonicalEvent) -> str:
    """Return the representative action and separately labeled original shared context."""
    first = event.first
    quotes = list(first.context.quotes)
    score = first.context.score
    if score is not None and not any(score.quote in quote for quote in quotes):
        quotes.append(score.quote)
    return first.caption + (SOURCE_CONTEXT_PREFIX + "\n".join(quotes) if quotes else "")


def event_clock(event: CanonicalEvent) -> dict[str, str]:
    """Return the first source's clock interval in its sport's display convention."""
    source = event.first.source
    if source.sport == "soccer":
        return clock.display_interval(source.start_elapsed, source.end_elapsed,
                                      period=source.period, sport=source.sport)
    if source.sport != "basketball":
        raise ValueError(f"unsupported Default Graph sport {source.sport!r}")
    return {"start_remaining": source.start_remaining, "end_remaining": source.end_remaining}


def event_locator(event: CanonicalEvent) -> dict:
    """Return an Event ID and its period/range without captions or provenance."""
    return {"node_id": event.node_id, "period": event.first.source.period,
            "game_clock": event_clock(event)}


def _player_id(game_id: str, player_id: str) -> str:
    return f"{game_id}:player:{player_id}"


def game_nodes(game: Canonicalization) -> tuple[Record, ...]:
    """Return first-representative Events and their connected game-scoped Players."""
    source = game.source
    by_event = {}
    by_player: dict[str, list[dict]] = defaultdict(list)
    names: dict[str, str] = {}
    for event in game.events:
        links: dict[str, set[str]] = defaultdict(set)
        first = event.first
        for participant in first.participants:
            player = participant.player
            if player is None:
                continue
            if player.player_id in names and names[player.player_id] != player.name:
                raise ValueError(f"{source.game_id}: player ID has conflicting public names")
            names[player.player_id] = player.name
            links[player.player_id].add(participant.role)
            if source.sport == "basketball" and participant.role in ("involved_in_shot", "involved_in_guarding"):
                links[player.player_id].update(PLAY_TYPE_RELATIONS[play] for play in first.play_types)
        by_event[event.node_id] = links
        for player_id, labels in links.items():
            by_player[player_id].append({**event_locator(event), "node_type": "event",
                                         "relations": sorted(labels)})

    records = []
    for position, event in enumerate(game.events):
        original = event.first.source
        neighbors = [{"node_id": _player_id(source.game_id, player_id), "node_type": "player",
                      "relations": sorted(labels), "player_name": names[player_id]}
                     for player_id, labels in sorted(by_event[event.node_id].items(),
                                                     key=lambda item: (names[item[0]], item[0]))]
        previous = event_locator(game.events[position - 1]) if position else None
        following = event_locator(game.events[position + 1]) if position + 1 < len(game.events) else None
        interval = {"time_remaining_min": original.remaining_min,
                    "time_remaining_max": original.remaining_max}
        if source.sport == "soccer":
            low, high = clock.interval(original.start_elapsed, original.end_elapsed,
                                        period=original.period, sport=source.sport)
            interval = {"league": source.league, "time_elapsed_min": low, "time_elapsed_max": high}
        records.append(Record(
            doc_id=event.node_id, doc_type="event", text=event_text(event), sport=source.sport,
            season=source.season, game_id=source.game_id,
            meta={"node_type": "event", "season": source.season, "game_id": source.game_id,
                  "date": source.date, "teams": list(source.teams), "period": original.period,
                  "game_clock": event_clock(event), **interval, "position": event.position,
                  "navigation": {"previous": previous, "next": following},
                  "adjacency": {"neighbors": neighbors}}))
    for player_id in sorted(by_player, key=lambda value: (names[value], value)):
        records.append(Record(
            doc_id=_player_id(source.game_id, player_id), doc_type="player", text="", sport=source.sport,
            season=source.season, game_id=source.game_id,
            meta={"node_type": "player", "game_id": source.game_id, "player_id": player_id,
                  "player_name": names[player_id], "adjacency": {"neighbors": by_player[player_id]},
                  **({"league": source.league} if source.sport == "soccer" else {})}))
    return tuple(records)


def node_counts(records: Sequence[Record]) -> dict[str, int]:
    """Count Event and Player nodes and the connections each side lists."""
    events = [record for record in records if record.doc_type == "event"]
    players = [record for record in records if record.doc_type == "player"]
    return {"event_nodes": len(events), "player_nodes": len(players),
            "forward_connections": sum(len(r.meta["adjacency"]["neighbors"]) for r in events),
            "inverse_connections": sum(len(r.meta["adjacency"]["neighbors"]) for r in players)}
