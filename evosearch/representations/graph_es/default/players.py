"""Exact public player identities for extracted caption participants."""

from __future__ import annotations

import re
from typing import Iterable

from evosearch.ingest.records import Record
from .events import NameSpan, Player, SourceSpan
from .source import PLAYER_INPUT


class Players:
    """Resolve a unique exact name within a season; retain unresolved participants."""

    def __init__(self, records: Iterable[Record]) -> None:
        self._players: dict[tuple[str, str], Player] = {}
        self._names: dict[tuple[str, str], set[str]] = {}
        for record in records:
            season, name, player_id = record.season, record.meta.get("name"), record.meta.get("player_id")
            if (record.doc_type != PLAYER_INPUT or record.sport != "basketball"
                    or any(not isinstance(value, str) or not value.strip() or value != value.strip()
                           for value in (season, name, player_id))):
                raise ValueError(f"{record.doc_id}: invalid public player identity")
            key = season, player_id
            player = Player(player_id, name)
            if key in self._players and self._players[key] != player:
                raise ValueError(f"{record.doc_id}: player ID has conflicting public names")
            self._players[key] = player
            self._names.setdefault((season, name), set()).add(player_id)
        seasons = {season for season, _ in self._names}
        self._matchers = {}
        for season in seasons:
            names = sorted((name for year, name in self._names if year == season),
                           key=lambda name: (-len(name), name))
            self._matchers[season] = re.compile(
                r"(?<![\w])(?:" + "|".join(map(re.escape, names)) + r")(?![\w])")

    def mentions(self, text: str, *, season: str) -> tuple[NameSpan, ...]:
        """Return exact full names and uniquely anchored surname continuations."""
        matcher = self._matchers.get(season)
        full = [] if matcher is None else [
            NameSpan(match.group(), SourceSpan(*match.span())) for match in matcher.finditer(text)]
        aliases: dict[str, set[str]] = {}
        for mention in full:
            parts = mention.name.split()
            if parts[-1].rstrip(".") in ("Jr", "Sr", "II", "III", "IV", "V"):
                parts = parts[:-1]
            if len(parts) > 1:
                aliases.setdefault(parts[-1], set()).add(mention.name)
        result = list(full)
        for alias, names in aliases.items():
            if len(names) != 1:
                continue
            for match in re.finditer(r"(?<![\w])" + re.escape(alias) + r"(?![\w])", text):
                if any(item.span.start < match.end() and match.start() < item.span.end for item in full):
                    continue
                antecedent = next(iter(names))
                if any(item.name == antecedent and item.span.end <= match.start() for item in full):
                    result.append(NameSpan(antecedent, SourceSpan(*match.span())))
        return tuple(sorted(result, key=lambda item: (item.span.start, item.span.end)))

    def resolve(self, name: str | None, *, season: str) -> Player | None:
        """Return the unique public identity, or None for an unknown or ambiguous name."""
        if name is None:
            return None
        if not isinstance(name, str) or not name.strip():
            raise ValueError("participant name must be nonempty text or None")
        annotation = re.fullmatch(r"(.+) \(#[0-9]+\)", name)
        if annotation is not None:
            name = annotation.group(1)
        candidates = self._names.get((season, name), set())
        if len(candidates) != 1:
            return None
        return self._players[season, next(iter(candidates))]

