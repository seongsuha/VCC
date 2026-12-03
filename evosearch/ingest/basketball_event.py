"""Shared identity and vocabulary for Oracle basketball events."""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Actions encoded by Oracle basketball event captions and event-log lines.
ACTIONS = (
    "Error leading to goal", "Unsportsmanlike Foul", "Free Throw Missed", "Free Throw Made",
    "Technical Foul", "And One (3 PT)", "2 Point Foul", "3 PT Missed", "2 PT Missed",
    "3 PT Made", "2 PT Made", "Turnover", "Rebound", "And One", "Steal", "Foul",
)

#: Actions whose event-log line carries the post-event score.
SCORING_ACTIONS = frozenset({
    "2 PT Made", "3 PT Made", "Free Throw Made", "And One", "And One (3 PT)",
})

#: Court positions encoded by Oracle basketball shot events.
POSITIONS = (
    "Restricted Area", "Short Corner", "High Post", "Low Post", "Corner", "Point", "Wing",
    "Top",
)

#: Shot forms encoded inside an event's optional modifier list.
SHOT_TYPES = ("Alley oop", "Lay up", "Tip in", "Jumper", "Floater", "Reverse", "Dunk", "Hook")

#: Ball-handling moves encoded inside an event's optional modifier list.
DRIBBLE_MOVES = (
    "Changing direction", "Changing speed", "Quick first step", "Step back", "Fadeaway",
    "Fake shot", "Spin move", "In & out", "Jab step",
)

#: Drive directions encoded inside an event's optional modifier list.
DRIVES = ("Drives Right", "Drives Left")

#: Shooting hands encoded inside an event's optional modifier list.
HANDS = ("Right Hand", "Left Hand", "Both Hand")

#: Contest states encoded inside an event's optional modifier list.
CONTESTS = ("Contested", "Uncontested")

#: Auxiliary log-line values that describe how a play developed rather than a separate event.
PLAY_TYPES = (
    "Transition", "Post", "Screen off", "Screen", "Cut", "Isolation", "Pick'n'Roll",
    "Pick'n'pop", "Pick-n-roll without a ball", "Catch and shoot", "Catch and Drive",
    "Hand offs", "Putbacks",
)

#: Every value admitted in an event-log modifier list.
MODIFIERS = frozenset((*SHOT_TYPES, *DRIBBLE_MOVES, *DRIVES, *HANDS, *CONTESTS))


Score = tuple[str, int, int, str]


@dataclass(frozen=True, slots=True)
class EventIdentity:
    """The reliable event semantics shared by a caption and an event-log line."""

    player: str
    jersey: str
    action: str
    assisted_by: str | None
    position: str | None
    shot_type: str | None
    dribble_move: str | None
    drive: str | None
    hand: str | None
    contest: str | None
    score: Score | None


def literal_choices(values: tuple[str, ...]) -> str:
    """Return a longest-first regular-expression alternative for literal values."""
    return "|".join(re.escape(value) for value in sorted(values, key=len, reverse=True))


def parse_score(
    value: str,
    pattern: re.Pattern[str],
    context: str,
    source: str,
) -> Score:
    """Return a normalized score parsed from one source form."""
    match = pattern.fullmatch(value)
    if match is None:
        raise ValueError(f"{context}: malformed score in {source!r}")
    return (
        match.group("first_team"),
        int(match.group("first_score")),
        int(match.group("second_score")),
        match.group("second_team"),
    )
