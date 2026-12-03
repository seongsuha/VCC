"""Record types and metadata fields of the Event–Player graph."""

from evosearch.ingest.es import FieldType

#: Types stored in the graph-owned index.
NODE_TYPES = ("event", "player")

#: Graph metadata fields and their index representations.
FIELDS = {
    "node_type": FieldType.KEYWORD,
    "season": FieldType.TEXT,
    "game_id": FieldType.TEXT,
    "date": FieldType.DATE,
    "teams": FieldType.TEXT,
    "period": FieldType.INT,
    "game_clock": FieldType.KEYWORD,
    "clock_seconds": FieldType.INT,
    "position": FieldType.INT,
    "player_id": FieldType.KEYWORD,
    "player_name": FieldType.KEYWORD,
    "navigation": FieldType.RAW,
    "adjacency": FieldType.RAW,
}


def fields(sport: str) -> dict[str, str]:
    """Return graph metadata mappings for the explicitly selected sport."""
    if sport not in ("", "basketball", "soccer"):
        raise ValueError(f"unsupported Graph sport {sport!r}")
    return {**FIELDS, **({"league": FieldType.KEYWORD} if sport == "soccer" else {})}
