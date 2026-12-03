"""Public Default windows adapted to ordered captions with period-relative elapsed bounds."""

from __future__ import annotations

import math
from typing import Any

from evosearch.corpus import Game
from evosearch.ingest.video_sources import VideoCoverage, read_default_windows
from evosearch.representations.hierarchy_es import clock
from evosearch.representations.hierarchy_es.content import ClipCaption


def read_entries(game: Game, windows: dict[str, Any],
                 expected_periods: tuple[int, ...]) -> tuple[tuple[ClipCaption, ...], dict]:
    """Return ordered captions and source accounting for one Default game."""
    if not expected_periods or len(set(expected_periods)) != len(expected_periods):
        raise ValueError(f"{game.game_id}: expected periods must be nonempty and unique")
    for period in expected_periods:
        clock.validate_period(period, sport=game.sport)
    if not isinstance(windows, dict) or windows.get("game_id") != game.game_id:
        raise ValueError(f"{game.game_id}: clips metadata names a different game")
    stored = windows.get("windows")
    if not isinstance(stored, dict):
        raise ValueError(f"{game.game_id}: clips metadata has no windows mapping")

    previous = None
    for clip_id, window in stored.items():
        order = _window_order(clip_id, window, expected_periods, sport=game.sport)
        if previous is not None and order < previous:
            raise ValueError(f"{clip_id}: clip windows are not in video order")
        previous = order

    coverage = VideoCoverage(video_mode="default")
    entries = []
    for record in read_default_windows(game, windows, coverage):
        clip_id, period = record.meta["clip_id"], record.meta["period"]
        if game.sport == "soccer":
            bounds = stored[clip_id]["metadata"]["game_clock_window"]
            start = clock.parse_seconds(bounds["start_elapsed"])
            end = clock.parse_seconds(bounds["end_elapsed"])
        else:
            duration = clock.period_seconds(period, sport=game.sport)
            start = duration - int(record.meta["time_remaining_max"])
            end = duration - int(record.meta["time_remaining_min"])
        entries.append(ClipCaption(clip_id, period, start, end, record.text))
    return tuple(entries), {"source_windows": coverage.windows,
                            "source_captioned": coverage.indexed,
                            "unavailable": coverage.unavailable}


def _window_order(clip_id: str, window: Any,
                  expected_periods: tuple[int, ...], *, sport: str) -> tuple[int, float]:
    """Validate period placement and clock bounds and return the video-order key."""
    if not isinstance(clip_id, str) or not clip_id or not isinstance(window, dict):
        raise ValueError("a Default window requires a nonempty ID and an object value")
    period = window.get("period")
    clock.validate_period(period, sport=sport)
    if period not in expected_periods:
        raise ValueError(f"{clip_id}: period {period} is absent from the box scores")
    video, metadata = window.get("video_window"), window.get("metadata")
    if not isinstance(video, dict) or not isinstance(metadata, dict):
        raise ValueError(f"{clip_id}: video_window and metadata must be objects")
    if type(video.get("period")) is not int or video["period"] != period:
        raise ValueError(f"{clip_id}: video period disagrees with the window period")
    start, end = video.get("start"), video.get("end")
    if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n)
           for n in (start, end)) or not 0 <= start <= end:
        raise ValueError(f"{clip_id}: invalid video interval")
    bounds = metadata.get("game_clock_window")
    if not isinstance(bounds, dict):
        raise ValueError(f"{clip_id}: game_clock_window must be an object")
    duration = clock.period_seconds(period, sport=sport)
    for field in ("start_remaining", "end_remaining"):
        if clock.parse_seconds(bounds.get(field)) > duration:
            raise ValueError(f"{clip_id}: {field} exceeds period duration")
    if sport == "soccer":
        elapsed_start = clock.parse_seconds(bounds.get("start_elapsed"))
        elapsed_end = clock.parse_seconds(bounds.get("end_elapsed"))
        if elapsed_end < elapsed_start:
            raise ValueError(f"{clip_id}: reversed elapsed-clock bounds")
    return period, float(start)
