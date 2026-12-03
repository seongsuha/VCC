"""Strict parser for Oracle basketball event captions."""

from __future__ import annotations

import re

from .basketball_event import (
    ACTIONS,
    DRIBBLE_MOVES,
    DRIVES,
    PLAY_TYPES,
    POSITIONS,
    SCORING_ACTIONS,
    SHOT_TYPES,
    EventIdentity,
    literal_choices,
    parse_score,
)

#: An assist caption with its post-event score.
ASSIST = re.compile(
    r"^(?P<player>.+?) \(#(?P<jersey>[^)]+)\) assisted by (?P<assisted_by>.+) "
    r"\(Score: (?P<score>.+)\)\.$"
)

#: A non-assist caption with every optional Oracle basketball detail in source order.
EVENT = re.compile(
    r"^(?P<player>.+?) \(#(?P<jersey>[^)]+)\) performed "
    r"(?P<action>" + literal_choices(ACTIONS) + r")"
    r"(?: from (?P<position>" + literal_choices(POSITIONS) + r"))?"
    r"(?: with a (?P<shot_type>" + literal_choices(SHOT_TYPES) + r"))?"
    r"(?: using a (?P<dribble_move>" + literal_choices(DRIBBLE_MOVES) + r"))?"
    r"(?: during a (?P<play_type>" + literal_choices(PLAY_TYPES) + r"))?"
    r"(?: involving a (?P<drive>" + literal_choices(DRIVES) + r"))?"
    r"(?: with the (?P<hand>Right|Left|Both) hand)?"
    r"(?: while (?P<contest>contested|uncontested))?"
    r"(?: guarded by (?P<defender>.+))?"
    r" \(Score: (?P<score>.+)\)\.$"
)

#: The score format used by a caption, with spaces around its separator.
SCORE = re.compile(
    r"^(?P<first_team>.+) (?P<first_score>\d+) - "
    r"(?P<second_score>\d+) (?P<second_team>.+)$"
)


def identity(caption: str, context: str, event_id: str) -> EventIdentity:
    """Return the shared identity encoded by one complete event caption."""
    assist = ASSIST.fullmatch(caption)
    if assist is not None:
        parse_score(assist.group("score"), SCORE, context, caption)
        return EventIdentity(
            assist.group("player"), assist.group("jersey"), "assisted by",
            assist.group("assisted_by"), None, None, None, None, None, None, None,
        )

    event = EVENT.fullmatch(caption)
    if event is None:
        raise ValueError(f"{context}: event {event_id!r} has malformed caption {caption!r}")
    action = event.group("action")
    score = parse_score(event.group("score"), SCORE, context, caption)
    return EventIdentity(
        event.group("player"),
        event.group("jersey"),
        action,
        None,
        event.group("position"),
        event.group("shot_type"),
        event.group("dribble_move"),
        event.group("drive"),
        f"{event.group('hand')} Hand" if event.group("hand") else None,
        event.group("contest").title() if event.group("contest") else None,
        score if action in SCORING_ACTIONS else None,
    )
