"""Canonical Soccer evidence from public Oracle windows.

The public events and logs share an order. Each occurrence is checked against its log and score
before repeated event IDs are removed. Window context stays distinct from timed events.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

from evosearch.ingest.playbyplay import Event
from evosearch.representations.hierarchy_es import clock
from evosearch.representations.hierarchy_es.content import Entry, WindowContext

#: The public log prefix, followed by the unmodified event caption body.
LOG = re.compile(r"^\[(?P<period>[12])H (?P<minute>\d+):(?P<second>\d{2})\] "
                 r"\[(?P<team>[^\]\n]+)\] (?P<body>.+)$")

#: The corpus caption for a window without recorded events.
EMPTY_CAPTION = "Play continued."


def assemble(clips: Mapping[str, Any], game_id: str,
             teams: tuple[str, str]) -> tuple[Entry, ...]:
    """Return validated, deduplicated entries in their first source occurrence order."""
    if not isinstance(game_id, str) or not game_id:
        raise ValueError("game_id must be a non-empty string")
    if len(teams) != 2 or any(not isinstance(t, str) or not t for t in teams) or teams[0] == teams[1]:
        raise ValueError(f"{game_id}: two distinct game teams are required")
    if not isinstance(clips, Mapping) or clips.get("game_id") != game_id:
        raise ValueError(f"{game_id}: clips metadata names a different game")
    windows = clips.get("windows")
    if not isinstance(windows, Mapping):
        raise ValueError(f"{game_id}: clips metadata has no windows mapping")

    entries: list[Entry] = []
    by_id: dict[str, tuple[Event, tuple[int, int]]] = {}
    previous: tuple[int, float] | None = None
    for window_id, window in windows.items():
        context = f"{game_id}/{window_id}"
        order = _window_key(window, game_id, window_id)
        if previous is not None and order < previous:
            raise ValueError(f"{context}: clip windows are not in video order")
        previous = order
        metadata = window["metadata"]
        events, logs = metadata.get("events"), metadata.get("game_logs")
        event_ids = window.get("event_ids")
        if not isinstance(events, Mapping) or not isinstance(logs, str):
            raise ValueError(f"{context}: events and game_logs must be an object and string")
        if not isinstance(event_ids, list):
            raise ValueError(f"{context}: event_ids must be a list")
        if not event_ids:
            entries.append(_window_context(window, context))
            continue
        if event_ids != list(events):
            raise ValueError(f"{context}: event_ids and events differ in identity or order")
        lines = logs.splitlines()
        if len(lines) != len(event_ids):
            raise ValueError(f"{context}: event and log counts differ")

        for event_id, line in zip(event_ids, lines):
            event, score = _event(event_id, events[event_id], line, window, teams, context)
            first = by_id.get(event_id)
            if first is None:
                by_id[event_id] = event, score
                entries.append(event)
            elif (first[0].payload, first[1]) != (event.payload, score):
                raise ValueError(
                    f"{context}: event {event_id!r} differs between clips "
                    f"{first[0].clip_id!r} and {event.clip_id!r}"
                )
    return tuple(entries)


def _window_key(window: Any, game_id: str, window_id: str) -> tuple[int, float]:
    """Validate source identity and return a window's video-order key."""
    context = f"{game_id}/{window_id}"
    if not isinstance(window_id, str) or not window_id or not isinstance(window, Mapping):
        raise ValueError(f"{context}: a window must have a non-empty ID and an object value")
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
    """Validate one complete event/log occurrence and retain its original caption."""
    context = f"{context}/{event_id}"
    if not isinstance(event_id, str) or not event_id or not isinstance(value, Mapping):
        raise ValueError(f"{context}: an event must have a non-empty ID and an object value")
    minute, second = value.get("minute"), value.get("second")
    if type(minute) is not int or type(second) is not int or minute < 0 or not 0 <= second < 60:
        raise ValueError(f"{context}: invalid event clock")
    period = window["period"]
    if minute * 60 + second < clock.soccer_half_start(period):
        raise ValueError(f"{context}: second-half clock precedes 45:00")
    match = LOG.fullmatch(line)
    if match is None:
        raise ValueError(f"{context}: malformed event log")
    stamp = tuple(int(match[name]) for name in ("period", "minute", "second"))
    if stamp != (period, minute, second):
        raise ValueError(f"{context}: event and log clocks disagree")
    team, body = match["team"], match["body"]
    if team not in teams:
        raise ValueError(f"{context}: log team is not one of the game teams")
    score = value.get("score")
    if (not isinstance(score, Mapping) or set(score) != set(teams)
            or any(type(n) is not int or n < 0 for n in score.values())):
        raise ValueError(f"{context}: score must contain both game teams and integer goals")
    home, away = teams
    caption = value.get("caption")
    expected = f"{body[:-1]} (Score: {home} {score[home]} - {score[away]} {away})."
    if not body.endswith(".") or caption != expected:
        raise ValueError(f"{context}: caption disagrees with its log and score")
    event = Event(
        event_id=event_id, period=period, label=f"{period}H",
        clock=clock.format_seconds(minute * 60 + second, sport="soccer"),
        team=team, caption=caption,
        clip_id=window["window_id"],
    )
    return event, (score[home], score[away])


def _window_context(window: Mapping[str, Any], context: str) -> WindowContext:
    """Return the public empty-window caption with its own match-clock range."""
    metadata = window["metadata"]
    expected = {window["window_id"]: {"caption": EMPTY_CAPTION}}
    if metadata["events"] != expected or metadata["game_logs"] != "":
        raise ValueError(f"{context}: an untimed window must contain only its context caption")
    bounds = metadata.get("game_clock_window")
    if not isinstance(bounds, Mapping):
        raise ValueError(f"{context}: context has no game-clock range")
    elapsed = []
    for field in ("start_elapsed", "end_elapsed"):
        try:
            elapsed.append(clock.parse_seconds(bounds.get(field)))
        except ValueError as error:
            raise ValueError(f"{context}: invalid {field}: {error}") from None
    start, end = elapsed
    if end < start:
        raise ValueError(f"{context}: reversed context clock range")
    period = window["period"]
    offset = clock.soccer_half_start(period)
    return WindowContext(period, start + offset, end + offset, EMPTY_CAPTION, window["window_id"])
