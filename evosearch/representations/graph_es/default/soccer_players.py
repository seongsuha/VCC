"""Scoped public Soccer names with explicit unresolved identity results."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, Literal

from evosearch.corpus import SOCCER_LEAGUES
from evosearch.ingest.records import Record
from .soccer_grammar import POSITIONS
from .events import NameSpan, Player, SourceSpan
from .source import PLAYER_INPUT


@dataclass(frozen=True, slots=True)
class Resolution:
    """A unique identity, an unknown label or an explicitly ambiguous public label."""

    status: Literal["resolved", "unknown", "ambiguous"]
    player: Player | None
    candidates: tuple[str, ...]


class SoccerPlayers:
    """Recognize exact public labels within a league and season without guessing names."""

    def __init__(self, records: Iterable[Record]) -> None:
        self._players: dict[tuple[str, str, str], Player] = {}
        self._teams: dict[tuple[str, str, str], set[str]] = {}
        self._labels: dict[tuple[str, str], dict[str, set[str]]] = {}
        for record in records:
            meta = record.meta
            league, season = meta.get("league"), record.season
            name, player_id, teams = meta.get("name"), meta.get("player_id"), meta.get("teams")
            if (record.doc_type != PLAYER_INPUT or record.sport != "soccer"
                    or league not in SOCCER_LEAGUES
                    or any(not isinstance(value, str) or not value.strip() or value != value.strip()
                           for value in (season, player_id))
                    or not isinstance(name, str) or not name.strip()
                    or not isinstance(teams, list) or not teams
                    or any(not isinstance(team, str) or not team.strip() for team in teams)):
                raise ValueError(f"{record.doc_id}: invalid public Soccer player identity")
            key = league, season, player_id
            person = Player(player_id, name)
            if key in self._players and self._players[key] != person:
                raise ValueError(f"{record.doc_id}: player ID has conflicting public names")
            self._players[key] = person
            team_labels = {" ".join(team.split()) for team in teams}
            self._teams.setdefault(key, set()).update(team_labels)
            labels = self._labels.setdefault((league, season), {})
            display = " ".join(name.split())
            for label in (display, *(f"{display} ({team})" for team in sorted(team_labels))):
                for spelling in (label, label[:1].upper() + label[1:]):
                    labels.setdefault(spelling, set()).add(player_id)
        self._matchers = {}
        positions = "|".join(sorted(POSITIONS, key=lambda value: (-len(value), value)))
        for scope, labels in self._labels.items():
            alternatives = "|".join(re.escape(label) for label in sorted(labels, key=lambda v: (-len(v), v)))
            self._matchers[scope] = re.compile(
                rf"(?<![\w])(?:{alternatives})(?![\w])(?: \((?:{positions})\))?")

    def resolve(self, label: str | None, *, league: str, season: str,
                team: str | None = None) -> Resolution:
        """Return scoped candidates, optionally constrained by an explicit public team."""
        _scope(league, season)
        if team is not None and (not isinstance(team, str) or not team.strip()):
            raise ValueError("a team constraint must be nonempty text")
        if label is None:
            return Resolution("unknown", None, ())
        if not isinstance(label, str) or not label.strip():
            raise ValueError("a player label must be nonempty text or None")
        name = " ".join(label.split())
        base, separator, suffix = name.rpartition(" (")
        if separator and suffix.endswith(")") and suffix[:-1] in POSITIONS:
            name = base
        candidates = set(self._labels.get((league, season), {}).get(name, ()))
        if team is not None:
            candidates = {pid for pid in candidates
                          if " ".join(team.split()) in self._teams[league, season, pid]}
        ids = tuple(sorted(candidates))
        if len(ids) == 1:
            return Resolution("resolved", self._players[league, season, ids[0]], ids)
        return Resolution("ambiguous" if ids else "unknown", None, ids)

    def mentions(self, text: str, *, league: str, season: str) -> tuple[NameSpan, ...]:
        """Return literal public mentions and unambiguous local surname continuations."""
        _scope(league, season)
        if not isinstance(text, str):
            raise ValueError("caption text must be a string")
        matcher = self._matchers.get((league, season))
        full = [] if matcher is None else [
            NameSpan(match.group(), SourceSpan(*match.span())) for match in matcher.finditer(text)]
        aliases: dict[str, dict[str, str]] = {}
        for mention in full:
            resolved = self.resolve(mention.name, league=league, season=season)
            if resolved.player is not None:
                parts = resolved.player.name.split()
                if len(parts) > 1:
                    aliases.setdefault(parts[-1], {})[resolved.player.player_id] = mention.name
        result = list(full)
        for alias, people in aliases.items():
            if len(people) != 1:
                continue
            name = next(iter(people.values()))
            for match in re.finditer(r"(?<![\w])" + re.escape(alias) + r"(?![\w])", text):
                if any(item.span.start < match.end() and match.start() < item.span.end for item in full):
                    continue
                if any(item.name == name and item.span.end <= match.start() for item in full):
                    result.append(NameSpan(name, SourceSpan(*match.span())))
        return tuple(sorted(result, key=lambda item: (item.span.start, item.span.end)))


def _scope(league: str, season: str) -> None:
    """Require an explicit supported league and a nonempty season."""
    if league not in SOCCER_LEAGUES or not isinstance(season, str) or not season.strip():
        raise ValueError(f"Soccer player lookup requires a {'/'.join(SOCCER_LEAGUES)} league "
                         f"and a season")
