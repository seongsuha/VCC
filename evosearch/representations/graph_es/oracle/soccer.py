"""Canonical Graph Events from public Soccer Oracle windows.

Every occurrence is checked against its log and score before overlap duplicates are removed.
A window with no Event IDs must hold only the placeholder caption and an empty log; it yields no
Event, and its id is listed in the audit as a placeholder window.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping

from evosearch.ingest.playbyplay import Event

#: The public event-log stamp followed by the original caption body.
LOG = re.compile(r"^\[(?P<period>[12])H (?P<minute>\d+):(?P<second>\d{2})\] "
                 r"\[(?P<team>[^\]\n]+)\] (?P<body>.+)$")

#: The recognized caption of a window with no public Event IDs.
EMPTY_CAPTION = "Play continued."


@dataclass(frozen=True, slots=True)
class GameEvents:
    """Canonical Events and source-occurrence accounting for one game."""

    events: tuple[Event, ...]
    occurrences: int
    placeholder_windows: tuple[str, ...]

    @property
    def audit(self) -> dict:
        return {"occurrences": self.occurrences, "events": len(self.events),
                "duplicates": self.occurrences - len(self.events),
                "placeholder_windows": list(self.placeholder_windows)}


def assemble(clips: Mapping[str, Any], game_id: str, teams: tuple[str, str]) -> GameEvents:
    """Return first-occurrence Events after validating every public occurrence."""
    if not isinstance(game_id, str) or not game_id:
        raise ValueError("game_id must be a non-empty string")
    if (len(teams) != 2 or any(not isinstance(team, str) or not team for team in teams)
            or teams[0] == teams[1]):
        raise ValueError(f"{game_id}: two distinct game teams are required")
    if not isinstance(clips, Mapping) or clips.get("game_id") != game_id:
        raise ValueError(f"{game_id}: clips metadata names a different game")
    windows = clips.get("windows")
    if not isinstance(windows, Mapping):
        raise ValueError(f"{game_id}: clips metadata has no windows mapping")
    canonical: dict[str, tuple[Event, tuple[int, int]]] = {}
    placeholders: list[str] = []
    occurrences = 0
    previous: tuple[int, float] | None = None
    for window_id, window in windows.items():
        context = f"{game_id}/{window_id}"
        order = _window_key(window, game_id, window_id)
        if previous is not None and order < previous:
            raise ValueError(f"{context}: clip windows are not in video order")
        previous = order
        metadata = window["metadata"]
        events, logs, ids = metadata.get("events"), metadata.get("game_logs"), window.get("event_ids")
        if not isinstance(events, Mapping) or not isinstance(logs, str):
            raise ValueError(f"{context}: events and game_logs must be an object and string")
        if not isinstance(ids, list):
            raise ValueError(f"{context}: event_ids must be a list")
        if not ids:
            if events != {window_id: {"caption": EMPTY_CAPTION}} or logs != "":
                raise ValueError(f"{context}: invalid empty-event placeholder")
            placeholders.append(window_id)
            continue
        if ids != list(events):
            raise ValueError(f"{context}: event_ids and events differ in identity or order")
        lines = logs.splitlines()
        if len(lines) != len(ids):
            raise ValueError(f"{context}: event and log counts differ")
        for event_id, line in zip(ids, lines):
            event, score = _event(event_id, events[event_id], line, window, teams, context)
            occurrences += 1
            first = canonical.get(event_id)
            if first is None:
                canonical[event_id] = event, score
            elif (first[0].payload, first[1]) != (event.payload, score):
                raise ValueError(f"{context}: event {event_id!r} differs between clips "
                                 f"{first[0].clip_id!r} and {event.clip_id!r}")
    return GameEvents(tuple(event for event, _ in canonical.values()), occurrences,
                      tuple(placeholders))


def _window_key(window: Any, game_id: str, window_id: str) -> tuple[int, float]:
    """Validate window identity and return its original video-order key."""
    context = f"{game_id}/{window_id}"
    if not isinstance(window_id, str) or not window_id or not isinstance(window, Mapping):
        raise ValueError(f"{context}: a window needs an ID and object value")
    metadata, video = window.get("metadata"), window.get("video_window")
    if not isinstance(metadata, Mapping) or not isinstance(video, Mapping):
        raise ValueError(f"{context}: metadata and video_window must be objects")
    if any(value.get("game_id") != game_id or value.get("window_id") != window_id
           for value in (window, metadata)):
        raise ValueError(f"{context}: window identity disagrees with its source")
    period, start = window.get("period"), video.get("start")
    if type(period) is not int or period not in (1, 2) or video.get("period") != period:
        raise ValueError(f"{context}: inconsistent or unsupported half")
    if isinstance(start, bool) or not isinstance(start, (int, float)) or not math.isfinite(start):
        raise ValueError(f"{context}: invalid video start")
    return period, float(start)


def _event(event_id: str, value: Any, line: str, window: Mapping[str, Any],
           teams: tuple[str, str], context: str) -> tuple[Event, tuple[int, int]]:
    """Validate a complete event/log pair and preserve its public caption."""
    context = f"{context}/{event_id}"
    if not isinstance(event_id, str) or not event_id or not isinstance(value, Mapping):
        raise ValueError(f"{context}: an event needs an ID and object value")
    minute, second = value.get("minute"), value.get("second")
    if type(minute) is not int or type(second) is not int or minute < 0 or not 0 <= second < 60:
        raise ValueError(f"{context}: invalid event clock")
    period = window["period"]
    if period == 2 and minute < 45:
        raise ValueError(f"{context}: second-half clock precedes 45:00")
    match = LOG.fullmatch(line)
    if match is None:
        raise ValueError(f"{context}: malformed event log")
    if tuple(int(match[key]) for key in ("period", "minute", "second")) != (period, minute, second):
        raise ValueError(f"{context}: event and log clocks disagree")
    team, body = match["team"], match["body"]
    if team not in teams:
        raise ValueError(f"{context}: log team is not one of the game teams")
    score = value.get("score")
    if (not isinstance(score, Mapping) or set(score) != set(teams)
            or any(type(n) is not int or n < 0 for n in score.values())):
        raise ValueError(f"{context}: score must contain both game teams and integer goals")
    home, away = teams
    expected = f"{body[:-1]} (Score: {home} {score[home]} - {score[away]} {away})."
    if not body.endswith(".") or value.get("caption") != expected:
        raise ValueError(f"{context}: caption disagrees with its log and score")
    event = Event(event_id, period, f"{period}H", f"{minute:02d}:{second:02d}", team,
                  value["caption"], window["window_id"])
    return event, (score[home], score[away])
