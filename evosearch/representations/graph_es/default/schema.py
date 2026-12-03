"""Owned Event–Player metadata, including original source clock ranges."""

from evosearch.ingest.es import FieldType

#: Types stored in the graph index.
NODE_TYPES = ("event", "player")

#: Queryable labels and stored graph connections.
FIELDS = {
    "node_type": FieldType.KEYWORD,
    "season": FieldType.TEXT,
    "game_id": FieldType.TEXT,
    "date": FieldType.DATE,
    "teams": FieldType.TEXT,
    "period": FieldType.INT,
    "game_clock": FieldType.RAW,
    "time_remaining_min": FieldType.FLOAT,
    "time_remaining_max": FieldType.FLOAT,
    "position": FieldType.INT,
    "player_id": FieldType.KEYWORD,
    "player_name": FieldType.KEYWORD,
    "navigation": FieldType.RAW,
    "adjacency": FieldType.RAW,
}


def fields(sport: str) -> dict[str, str]:
    """Return sport-specific fields, or common fields for an unbound structural probe."""
    if sport == "":
        return {key: value for key, value in FIELDS.items()
                if key not in ("time_remaining_min", "time_remaining_max")}
    if sport == "basketball":
        return FIELDS
    if sport == "soccer":
        return {**{key: value for key, value in FIELDS.items()
                   if key not in ("time_remaining_min", "time_remaining_max")},
                "league": FieldType.KEYWORD, "time_elapsed_min": FieldType.FLOAT,
                "time_elapsed_max": FieldType.FLOAT}
    raise ValueError(f"unsupported Default Graph sport {sport!r}")
