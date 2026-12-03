"""Canonical Oracle events assembled from clip captions and game-log stamps.

Captions carry detailed event semantics but no game clock or acting team. Event-log lines carry
those two fields in a terser form. Both inputs are parsed completely and paired on their shared
event identity before overlapping occurrences are canonicalized by event ID.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from . import basketball_caption, basketball_log
from .basketball_event import EventIdentity, PLAY_TYPES

__all__ = ["assemble", "read", "Event", "PLAY_TYPES"]


@dataclass(frozen=True, slots=True)
class Event:
    """One canonical event with its paired game-log fields and first clip provenance."""

    event_id: str
    period: int
    label: str
    clock: str
    team: str
    caption: str
    clip_id: str

    @property
    def line(self) -> str:
        return f"[{self.label} {self.clock}] [{self.team}] {self.caption}"

    @property
    def payload(self) -> tuple[int, str, str, str, str]:
        """Fields that must agree across occurrences of this event ID."""
        return self.period, self.label, self.clock, self.team, self.caption


def assemble(clips: Mapping[str, Any], game_id: str) -> tuple[Event, ...]:
    """Return a game's canonical events in video and stored-event order.

    Raises ``ValueError`` when a window cannot be paired exactly or repeated event IDs disagree.
    """
    if not isinstance(game_id, str) or not game_id:
        raise ValueError("game_id must be a non-empty string")
    windows = clips.get("windows")
    if not isinstance(windows, Mapping):
        raise ValueError(f"{game_id}: clips metadata has no windows mapping")

    canonical: list[Event] = []
    by_id: dict[str, Event] = {}
    previous: tuple[int, float] | None = None
    for source_id, window in windows.items():
        order = _window_key(window, game_id)
        if window.get("window_id") != source_id:
            raise ValueError(
                f"{game_id}: clip {source_id!r} names itself {window.get('window_id')!r}"
            )
        if previous is not None and order < previous:
            raise ValueError(f"{game_id}: clip windows are not in video order")
        previous = order
        for event in _window_events(window, game_id):
            first = by_id.get(event.event_id)
            if first is None:
                by_id[event.event_id] = event
                canonical.append(event)
            elif first.payload != event.payload:
                raise ValueError(
                    f"{game_id}: event {event.event_id!r} differs between clips "
                    f"{first.clip_id!r} and {event.clip_id!r}"
                )
    return tuple(canonical)


def _window_key(window: Any, game_id: str) -> tuple[int, float]:
    """A window's period and video start, after validating both ordering fields."""
    if not isinstance(window, Mapping):
        raise ValueError(f"{game_id}: a clip window is not an object")
    period = window.get("period")
    video_window = window.get("video_window")
    start = video_window.get("start") if isinstance(video_window, Mapping) else None
    if not isinstance(period, int) or isinstance(period, bool) or period < 1:
        raise ValueError(f"{game_id}: a clip window has invalid period {period!r}")
    if not isinstance(start, (int, float)) or isinstance(start, bool):
        raise ValueError(f"{game_id}: a clip window has invalid video start {start!r}")
    return period, float(start)


def _window_events(window: Mapping[str, Any], game_id: str) -> tuple[Event, ...]:
    """Pair every stored event occurrence in one window with one event-log line."""
    window_id = window.get("window_id")
    if not isinstance(window_id, str) or not window_id:
        raise ValueError(f"{game_id}: a clip window has no non-empty window_id")
    period = window["period"]
    metadata = window.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{game_id}/{window_id}: metadata is not an object")
    events = metadata.get("events")
    logs = metadata.get("game_logs")
    if not isinstance(events, Mapping):
        raise ValueError(f"{game_id}/{window_id}: events is not an object")
    if not isinstance(logs, str):
        raise ValueError(f"{game_id}/{window_id}: game_logs is not a string")

    context = f"{game_id}/{window_id}"
    candidates: dict[EventIdentity, deque[basketball_log.StampedEvent]] = defaultdict(deque)
    for line in (value.strip() for value in logs.splitlines() if value.strip()):
        stamped = basketball_log.parse(line, context, period)
        if stamped is not None:
            candidates[stamped.identity].append(stamped)

    paired: list[Event] = []
    for event_id, value in events.items():
        if not isinstance(event_id, str) or not event_id:
            raise ValueError(f"{context}: event ID must be a non-empty string")
        if not isinstance(value, Mapping):
            raise ValueError(f"{context}: event {event_id!r} is not an object")
        caption = value.get("caption")
        if not isinstance(caption, str) or not caption:
            raise ValueError(f"{context}: event {event_id!r} has no caption")
        identity = basketball_caption.identity(caption, context, event_id)
        matches = candidates.get(identity)
        if not matches:
            raise ValueError(f"{context}: no event log line matches event {event_id!r}")
        stamped = matches.popleft()
        paired.append(Event(
            event_id=event_id, period=period, label=stamped.label, clock=stamped.clock,
            team=stamped.team, caption=caption, clip_id=window_id,
        ))

    remaining = sum(len(matches) for matches in candidates.values())
    if remaining:
        raise ValueError(f"{context}: {remaining} event log lines remain unmatched")
    return tuple(paired)


def read(game_dir: Path, game_id: str) -> tuple[Event, ...]:
    """Return canonical events loaded from one corpus game directory."""
    game_dir = Path(game_dir)
    clips = json.loads((game_dir / "clips" / "clips_metadata.json").read_text())
    return assemble(clips, game_id)
