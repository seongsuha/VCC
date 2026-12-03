"""Strict parser for Oracle basketball event-log lines."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .basketball_event import (
    ACTIONS,
    CONTESTS,
    DRIBBLE_MOVES,
    DRIVES,
    HANDS,
    MODIFIERS,
    PLAY_TYPES,
    POSITIONS,
    SCORING_ACTIONS,
    SHOT_TYPES,
    EventIdentity,
    literal_choices,
    parse_score,
)

#: A complete game-log line, split into its stamp and semantic body.
STAMP = re.compile(
    r"^\[(?P<label>Q(?P<period>\d+)) (?P<clock>\d+:[0-5]\d)\] "
    r"\[(?P<team>[^\]\n]+)\] (?P<body>.+)$"
)

#: The primary player, jersey, and remainder shared by both event-log body forms.
PRIMARY = re.compile(r"^(?P<player>.+?) \(#(?P<jersey>[^)]+)\) (?P<rest>.+)$")

#: An auxiliary play-type body, which has no event occurrence of its own.
PLAY_TYPE = re.compile(
    r"^(?P<player>.+?) \(#(?P<jersey>[^)]+)\) (?P<play_type>"
    + literal_choices(PLAY_TYPES)
    + r")$"
)

#: A non-assist event-log remainder with optional court position and modifiers.
EVENT = re.compile(
    r"^(?P<action>" + literal_choices(ACTIONS) + r")"
    r"(?: from (?P<position>" + literal_choices(POSITIONS) + r"))?"
    r"(?: \((?P<modifiers>[^)]+)\))?$"
)

#: The score format used by a scoring event-log line.
SCORE = re.compile(
    r"^(?P<first_team>.+) (?P<first_score>\d+)-"
    r"(?P<second_score>\d+) (?P<second_team>.+)$"
)


@dataclass(frozen=True, slots=True)
class StampedEvent:
    """One parsed event-log line with its shared identity and supplied stamp."""

    identity: EventIdentity
    period: int
    label: str
    clock: str
    team: str


def parse(line: str, context: str, period: int) -> StampedEvent | None:
    """Return one event, or ``None`` for a valid auxiliary play-type line."""
    match = STAMP.fullmatch(line)
    if match is None:
        raise ValueError(f"{context}: malformed event log line {line!r}")
    stamped_period = int(match.group("period"))
    if stamped_period != period:
        raise ValueError(f"{context}: {match.group('label')} log line is in period {period}")
    body = match.group("body")
    if PLAY_TYPE.fullmatch(body) is not None:
        return None
    return StampedEvent(
        identity=_identity(body, context),
        period=stamped_period,
        label=match.group("label"),
        clock=match.group("clock"),
        team=match.group("team"),
    )


def _identity(body: str, context: str) -> EventIdentity:
    """Return the shared identity encoded by one event-log body."""
    event_body, separator, score_text = body.partition(" - Score: ")
    if separator and " - Score: " in score_text:
        raise ValueError(f"{context}: malformed event log body {body!r}")
    primary = PRIMARY.fullmatch(event_body)
    if primary is None:
        raise ValueError(f"{context}: malformed event log body {body!r}")

    rest = primary.group("rest")
    if rest.startswith("assisted by "):
        assisted_by = rest.removeprefix("assisted by ")
        if not assisted_by or separator:
            raise ValueError(f"{context}: malformed assist log body {body!r}")
        return EventIdentity(
            primary.group("player"), primary.group("jersey"), "assisted by", assisted_by,
            None, None, None, None, None, None, None,
        )

    event = EVENT.fullmatch(rest)
    if event is None:
        raise ValueError(f"{context}: malformed event log body {body!r}")
    action = event.group("action")
    score = parse_score(score_text, SCORE, context, body) if separator else None
    if (action in SCORING_ACTIONS) != (score is not None):
        raise ValueError(f"{context}: event log score disagrees with {action!r}")
    values = event.group("modifiers").split(", ") if event.group("modifiers") else []
    if len(values) != len(set(values)) or any(value not in MODIFIERS for value in values):
        raise ValueError(f"{context}: malformed event modifiers in {body!r}")
    return EventIdentity(
        primary.group("player"), primary.group("jersey"), action, None,
        event.group("position"), _modifier(values, SHOT_TYPES, context, body),
        _modifier(values, DRIBBLE_MOVES, context, body),
        _modifier(values, DRIVES, context, body), _modifier(values, HANDS, context, body),
        _modifier(values, CONTESTS, context, body), score,
    )


def _modifier(values: list[str], choices: tuple[str, ...], context: str, body: str) -> str | None:
    """Return the single modifier from one semantic category."""
    found = [value for value in values if value in choices]
    if len(found) > 1:
        raise ValueError(f"{context}: repeated modifier category in {body!r}")
    return found[0] if found else None
