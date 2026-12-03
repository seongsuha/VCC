"""Canonical Segments compiled from ordered events and window context.

Timed events have one half-open interval owner. Basketball's final interval also includes its zero
clock. Soccer retains a full five-minute grid through the latest recorded event in each half.
Default clip captions retain their ranges and belong to each intersected segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from evosearch.ingest.playbyplay import Event
from evosearch.representations.hierarchy_es import clock
from evosearch.representations.hierarchy_es.content import ClipCaption, Entry, WindowContext

__all__ = ["EMPTY_TEXT", "DEFAULT_EMPTY_TEXT", "Interval", "Segment", "compile_segments",
           "compile_default_segments", "intervals"]

#: Canonical evidence text for a materialized Segment with no recorded events.
EMPTY_TEXT = "No recorded events are available in the corpus for this segment."

#: Evidence text for a Default segment with no available clip captions.
DEFAULT_EMPTY_TEXT = "No video captions are available in the corpus for this segment."

#: Segment widths for Basketball regulation, Basketball overtime, and Soccer halves.
REGULATION_SEGMENT_SECONDS = 180
OVERTIME_SEGMENT_SECONDS = 150
SOCCER_SEGMENT_SECONDS = 300


@dataclass(frozen=True, slots=True)
class Interval:
    """One Segment's elapsed-period interval with an exclusive stop."""

    ordinal: int
    start: int
    stop: int
    game_clock_start: str
    game_clock_end: str


@dataclass(frozen=True, slots=True)
class Segment:
    """One materialized Segment with ordered evidence entries."""

    game_id: str
    period: int
    ordinal: int
    elapsed_start: int
    elapsed_stop: int
    game_clock_start: str
    game_clock_end: str
    entries: tuple[Entry, ...]
    video_mode: str
    sport: str

    @property
    def segment_id(self) -> str:
        return f"{self.game_id}#p{self.period}#s{self.ordinal}"

    @property
    def game_clock(self) -> dict[str, str]:
        return {"start": self.game_clock_start, "end": self.game_clock_end}

    @property
    def n_events(self) -> int:
        return sum(isinstance(entry, Event) for entry in self.entries)

    @property
    def n_captions(self) -> int:
        return sum(isinstance(entry, ClipCaption) for entry in self.entries)

    @property
    def text(self) -> str:
        return self.render()[0]

    def render(self) -> tuple[str, list[dict] | None]:
        """Return segment text and optional internal caption-block boundaries."""
        if self.video_mode == "oracle":
            text = "\n".join(entry.line for entry in self.entries) if self.entries else EMPTY_TEXT
            return text, None
        if self.video_mode != "default":
            raise ValueError(f"unsupported segment rendering mode {self.video_mode!r}")
        if not self.entries:
            return DEFAULT_EMPTY_TEXT, []

        if self.sport == "soccer":
            label = f"{self.period}H"
            origin = clock.soccer_half_start(self.period)
        else:
            label = (f"Q{self.period}" if self.period <= clock.REGULATION_PERIODS
                     else f"OT{self.period - clock.REGULATION_PERIODS}")
            origin = clock.period_seconds(self.period, sport=self.sport)
        texts: list[str] = []
        blocks: list[dict] = []
        end = 0
        for entry in self.entries:
            start = (origin + entry.elapsed_start if self.sport == "soccer"
                     else origin - entry.elapsed_start)
            stop = (origin + entry.elapsed_end if self.sport == "soccer"
                    else origin - entry.elapsed_end)
            start_clock = clock.format_seconds(start, sport=self.sport)
            end_clock = clock.format_seconds(stop, sport=self.sport)
            text = f"[{label} {start_clock}–{end_clock}] {entry.caption}"
            end += len(text) + (1 if texts else 0)
            texts.append(text)
            blocks.append({"clip_id": entry.clip_id, "end": end})
        return "\n".join(texts), blocks


def _width(period: int, *, sport: str) -> int:
    """Return the Segment width for a validated sport and period."""
    if sport == "soccer":
        return SOCCER_SEGMENT_SECONDS
    return (REGULATION_SEGMENT_SECONDS if period <= clock.REGULATION_PERIODS
            else OVERTIME_SEGMENT_SECONDS)


def intervals(period: int, *, sport: str, last_event_elapsed: int | None) -> tuple[Interval, ...]:
    """Return the expected period grid, extended by Soccer's latest timed event."""
    duration = clock.period_seconds(period, sport=sport)
    width = _width(period, sport=sport)
    count = duration // width
    if last_event_elapsed is not None:
        if type(last_event_elapsed) is not int or last_event_elapsed < 0:
            raise ValueError("last event time must be non-negative elapsed seconds")
        if sport == "soccer":
            count = max(count, last_event_elapsed // width + 1)
        elif last_event_elapsed > duration:
            raise ValueError("last event time exceeds the Basketball period")
    origin = clock.soccer_half_start(period) if sport == "soccer" else duration
    found: list[Interval] = []
    for ordinal in range(1, count + 1):
        start, end = (ordinal - 1) * width, ordinal * width
        stop = end + 1 if sport == "basketball" and ordinal == count else end
        display_start = origin + start if sport == "soccer" else origin - start
        display_end = origin + end if sport == "soccer" else origin - end
        found.append(Interval(
            ordinal=ordinal, start=start, stop=stop,
            game_clock_start=clock.format_seconds(display_start, sport=sport),
            game_clock_end=clock.format_seconds(display_end, sport=sport),
        ))
    return tuple(found)


def compile_segments(game_id: str, expected_periods: Iterable[int],
                     entries: Iterable[Entry], *, sport: str) -> tuple[Segment, ...]:
    """Return every expected Segment with each canonical entry assigned once."""
    if not isinstance(game_id, str) or not game_id:
        raise ValueError("game_id must be a non-empty string")
    periods = tuple(expected_periods)
    if not periods:
        raise ValueError(f"{game_id}: expected periods cannot be empty")
    for period in periods:
        clock.validate_period(period, sport=sport)
    if len(set(periods)) != len(periods):
        raise ValueError(f"{game_id}: expected periods contain duplicates")
    ordered_periods = tuple(sorted(periods))
    widths = {period: _width(period, sport=sport) for period in periods}
    last: dict[int, int | None] = dict.fromkeys(periods)
    assigned: dict[tuple[int, int], list[Entry]] = {}
    event_ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, (Event, WindowContext)):
            raise TypeError(f"{game_id}: unsupported canonical entry {type(entry).__name__}")
        if entry.period not in widths:
            name = f"event {entry.event_id!r}" if isinstance(entry, Event) else "window context"
            raise ValueError(f"{game_id}: {name} belongs to unexpected period {entry.period}")
        width = widths[entry.period]
        if isinstance(entry, Event):
            if entry.event_id in event_ids:
                raise ValueError(
                    f"{game_id}: canonical event ID {entry.event_id!r} occurs more than once"
                )
            event_ids.add(entry.event_id)
            elapsed = clock.elapsed_seconds(entry.clock, entry.period, sport=sport)
            previous = last[entry.period]
            if previous is None or elapsed > previous:
                last[entry.period] = elapsed
        else:
            elapsed = _context_elapsed(entry, game_id, sport=sport, width=width)
        ordinal = elapsed // width + 1
        if sport == "basketball":
            ordinal = min(ordinal, clock.period_seconds(entry.period, sport=sport) // width)
        assigned.setdefault((entry.period, ordinal), []).append(entry)

    grids = {period: intervals(period, sport=sport, last_event_elapsed=last[period])
             for period in ordered_periods}
    for period, ordinal in assigned:
        if ordinal > len(grids[period]):
            raise ValueError(f"{game_id}: window context lies beyond the compiled period grid")
    compiled: list[Segment] = []
    for period in ordered_periods:
        for interval in grids[period]:
            compiled.append(Segment(
                game_id=game_id, period=period, ordinal=interval.ordinal,
                elapsed_start=interval.start, elapsed_stop=interval.stop,
                game_clock_start=interval.game_clock_start,
                game_clock_end=interval.game_clock_end,
                entries=tuple(assigned.get((period, interval.ordinal), ())),
                video_mode="oracle", sport=sport,
            ))
    return tuple(compiled)


def compile_default_segments(game_id: str, expected_periods: Iterable[int],
                             entries: Iterable[ClipCaption], *, sport: str) -> tuple[Segment, ...]:
    """Return every expected segment with captions in each intersected interval."""
    if not isinstance(game_id, str) or not game_id:
        raise ValueError("game_id must be a non-empty string")
    periods = tuple(expected_periods)
    if not periods:
        raise ValueError(f"{game_id}: expected periods cannot be empty")
    for period in periods:
        clock.validate_period(period, sport=sport)
    if len(set(periods)) != len(periods):
        raise ValueError(f"{game_id}: expected periods contain duplicates")
    captions = tuple(entries)
    last: dict[int, int | None] = dict.fromkeys(periods)
    clip_ids: set[str] = set()
    for entry in captions:
        if not isinstance(entry, ClipCaption):
            raise TypeError(f"{game_id}: expected ClipCaption, got {type(entry).__name__}")
        if not isinstance(entry.clip_id, str) or not entry.clip_id:
            raise ValueError(f"{game_id}: clip ID must be a non-empty string")
        if entry.clip_id in clip_ids:
            raise ValueError(f"{game_id}: canonical clip ID {entry.clip_id!r} occurs more than once")
        clip_ids.add(entry.clip_id)
        clock.validate_period(entry.period, sport=sport)
        if entry.period not in last:
            raise ValueError(f"{game_id}: clip {entry.clip_id!r} belongs to unexpected period "
                             f"{entry.period}")
        duration = clock.period_seconds(entry.period, sport=sport)
        if (type(entry.elapsed_start) is not int or type(entry.elapsed_end) is not int
                or not 0 <= entry.elapsed_start <= entry.elapsed_end
                or (sport == "basketball" and entry.elapsed_end > duration)):
            raise ValueError(f"{game_id}/{entry.clip_id}: invalid elapsed-clock bounds")
        if not isinstance(entry.caption, str) or not entry.caption.strip():
            raise ValueError(f"{game_id}/{entry.clip_id}: caption must be a non-empty string")
        previous = last[entry.period]
        if previous is None or entry.elapsed_end > previous:
            last[entry.period] = entry.elapsed_end

    grids = {period: intervals(period, sport=sport, last_event_elapsed=last[period])
             for period in sorted(periods)}
    assigned: dict[tuple[int, int], list[ClipCaption]] = {
        (period, interval.ordinal): [] for period, grid in grids.items() for interval in grid
    }
    for entry in captions:
        for interval in grids[entry.period]:
            if entry.elapsed_start < interval.stop and entry.elapsed_end >= interval.start:
                assigned[(entry.period, interval.ordinal)].append(entry)
    return tuple(
        Segment(game_id=game_id, period=period, ordinal=interval.ordinal,
                elapsed_start=interval.start, elapsed_stop=interval.stop,
                game_clock_start=interval.game_clock_start, game_clock_end=interval.game_clock_end,
                entries=tuple(assigned[(period, interval.ordinal)]), video_mode="default", sport=sport)
        for period, grid in grids.items() for interval in grid
    )


def _context_elapsed(entry: WindowContext, game_id: str, *, sport: str, width: int) -> int:
    """Return context placement only when both endpoints have one defined Segment owner."""
    if sport != "soccer":
        raise ValueError(f"{game_id}: window context is unsupported for {sport}")
    origin = clock.soccer_half_start(entry.period)
    start, end = entry.clock_start - origin, entry.clock_end - origin
    if start < 0 or end < start:
        raise ValueError(f"{game_id}/{entry.clip_id}: invalid context clock range")
    if start // width != end // width:
        raise ValueError(f"{game_id}/{entry.clip_id}: context crosses a Segment boundary; "
                         "placement is not defined")
    return start
