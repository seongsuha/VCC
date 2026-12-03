"""The `Record` — one searchable unit of the corpus.

Everything above `ingest/` works with records rather than files. A record is a piece of text
plus enough labels to filter on: which game, which season, which teams and players.

The shape is deliberately lopsided — a small typed core and an open `meta` dict. The core is
what record counts, embedding coverage and manifest verification are checked against, so it has
to be fixed. `meta` is open because a candidate's `derive()` invents record types nobody
anticipated, and a closed schema would make the interesting ones unexpressible.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

__all__ = ["Record", "game_doc_id", "entity_doc_id"]


@dataclass(frozen=True, slots=True)
class Record:
    """One indexable unit.

    `game_id` is None for season-level records, which belong to an entity rather than a game;
    `season` is set for everything in this corpus but stays optional so a corpus-wide derived
    record does not have to lie about it.
    """

    doc_id: str
    doc_type: str
    text: str
    sport: str
    season: str | None = None
    game_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    vector: list[float] | None = None

    def __post_init__(self) -> None:
        for name in ("doc_id", "doc_type", "sport"):
            if not getattr(self, name):
                raise ValueError(f"Record.{name} must be a non-empty string")
        if self.text is None:
            raise ValueError("Record.text must be a string, not None")

    def with_meta(self, **kw: Any) -> "Record":
        """A copy with extra metadata. Records are frozen, so derive() builds new ones."""
        return replace(self, meta={**self.meta, **kw})

    def with_vector(self, vector: list[float]) -> "Record":
        """A copy carrying its embedding.

        Every embedder has this shape — records in, the same records out with `vector` set — so
        embedding coverage is something the build manifest can simply count.
        """
        return replace(self, vector=vector)


def game_doc_id(game_id: str, doc_type: str) -> str:
    """`22597_espn_report` — a per-game record id: the game id, then the record type."""
    return f"{game_id}_{doc_type}"


def entity_doc_id(entity_type: str, entity_id: str, season: str, doc_type: str,
                  league: str | None) -> str:
    """`player_1_18-19_season_stat_player` — season-level records key on the entity.

    The season is part of the id because one player has one record per season, and the entity
    id alone would collide across seasons. `league` is the entity's `id_league`: in a corpus of
    several leagues a player can hold a record in each in one season, so the league is part of the
    id there (`player_1_EPL_21-22_season_stat_player`); in a corpus of one it is None and the id
    names no league.
    """
    if league is None:
        return f"{entity_type}_{entity_id}_{season}_{doc_type}"
    return f"{entity_type}_{entity_id}_{league}_{season}_{doc_type}"
