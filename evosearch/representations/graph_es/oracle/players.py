"""Exact player identity lookup for graph derivation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from evosearch.ingest.records import Record


def lookup(players: Iterable[Record]) -> dict[tuple[str, str], str]:
    """Map each season and player name to its corpus ID; reject ambiguous names."""
    names: dict[tuple[str, str], str] = {}
    for player in players:
        season, name, player_id = player.season, player.meta["name"], player.meta["player_id"]
        if not isinstance(season, str) or not season:
            raise ValueError(f"{player.doc_id}: player has no season")
        key = season, name
        if key in names and names[key] != player_id:
            raise ValueError(f"{season}: player name {name!r} has IDs {names[key]!r} and "
                             f"{player_id!r}")
        names[key] = player_id
    return names


#: Position annotations emitted by the public Soccer caption grammar.
POSITIONS = frozenset({"GK", "LB", "RB", "LWB", "RWB", "CB", "LCB", "RCB", "CDM", "LDM",
                       "RDM", "LCM", "RCM", "CAM", "LAM", "RAM", "LW", "RW", "CF", "SS"})


@dataclass(frozen=True, slots=True)
class Player:
    """A public player identity and its canonical entity display name."""

    player_id: str
    name: str


class SoccerPlayers:
    """Resolve explicit public caption labels within a league and season."""

    def __init__(self, records: Iterable[Record]) -> None:
        self._labels: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        self._players: dict[tuple[str, str, str], Player] = {}
        self._vocabulary: dict[tuple[str, str], set[str]] = defaultdict(set)
        for record in records:
            meta = record.meta
            league, season = meta["league"], record.season
            player_id, name, teams = meta["player_id"], meta["name"], meta["teams"]
            if (record.sport != "soccer" or league not in ("EPL", "LaLiga")
                    or any(not isinstance(v, str) or not v for v in (season, player_id, name))
                    or not isinstance(teams, list) or not teams
                    or any(not isinstance(team, str) or not team for team in teams)):
                raise ValueError(f"{record.doc_id}: invalid public Soccer player identity")
            name = " ".join(name.split())
            teams = [" ".join(team.split()) for team in teams]
            if not name or any(not team for team in teams):
                raise ValueError(f"{record.doc_id}: player labels cannot be whitespace")
            key = league, season, player_id
            person = Player(player_id, name)
            if key in self._players and self._players[key] != person:
                raise ValueError(f"{record.doc_id}: player ID has conflicting canonical names")
            self._players[key] = person
            labels = [name, *(f"{name} ({team})" for team in teams)]
            for team in teams:
                self._vocabulary[league, season].update(
                    f"{article} {team} player" for article in ("a", "an", "the", "A", "An", "The"))
            for label in labels:
                self._labels[league, season, label].add(player_id)
                self._vocabulary[league, season].add(label)
                capitalized = label[:1].upper() + label[1:]
                self._labels[league, season, capitalized].add(player_id)
                self._vocabulary[league, season].add(capitalized)

    def labels(self, league: str, season: str) -> tuple[str, ...]:
        """Return public labels for lexing, without assigning any involvement roles."""
        return tuple(sorted(self._vocabulary[league, season], key=lambda value: (-len(value), value)))

    def resolve(self, label: str, *, league: str, season: str,
                teams: tuple[str, str], context: str) -> Player | None:
        """Return a unique public player, or None for an explicit anonymous game participant."""
        if not isinstance(label, str) or not label:
            raise ValueError(f"{context}: player label must be non-empty text")
        label = " ".join(label.split())
        if label in {f"{article} {team} player" for team in teams
                     for article in ("a", "an", "the", "A", "An", "The")}:
            return None
        name = label
        candidates = self._labels.get((league, season, name), set())
        if not candidates:
            base, separator, suffix = label.rpartition(" (")
            if separator and suffix.endswith(")") and suffix[:-1] in POSITIONS:
                name = base
                candidates = self._labels.get((league, season, name), set())
        if len(candidates) != 1:
            raise ValueError(f"{context}: player {label!r} resolves to {len(candidates)} public IDs "
                             f"in {league}/{season}: {sorted(candidates)}")
        player_id = next(iter(candidates))
        return self._players[league, season, player_id]
