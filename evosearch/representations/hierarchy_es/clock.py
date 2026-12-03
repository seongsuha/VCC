"""Game-clock conversion shared by hierarchy compilation and retrieval."""

from __future__ import annotations

import re

#: Basketball period lengths and the regulation-period count.
REGULATION_PERIODS = 4
REGULATION_SECONDS = 12 * 60
OVERTIME_SECONDS = 5 * 60

#: The nominal Soccer half length; recorded added time may extend beyond it.
HALF_SECONDS = 45 * 60

#: Minutes and two-digit seconds on a game clock.
CLOCK = re.compile(r"^(?P<minutes>\d+):(?P<seconds>\d{2})$")


def validate_period(period: int, *, sport: str) -> None:
    """Raise unless the period is supported by the selected sport."""
    if type(period) is not int or period < 1:
        raise ValueError(f"period must be a positive integer, got {period!r}")
    if sport == "soccer" and period not in (1, 2):
        raise ValueError(f"unsupported Soccer half {period!r}")


def period_seconds(period: int, *, sport: str) -> int:
    """Return the nominal period duration, excluding Soccer added time."""
    validate_period(period, sport=sport)
    if sport == "soccer":
        return HALF_SECONDS
    return REGULATION_SECONDS if period <= REGULATION_PERIODS else OVERTIME_SECONDS


def soccer_half_start(period: int) -> int:
    """Return the match-clock origin of a Soccer half."""
    validate_period(period, sport="soccer")
    return (period - 1) * HALF_SECONDS


def parse_seconds(value: str) -> int:
    """Parse a non-negative minutes:seconds value."""
    if not isinstance(value, str):
        raise ValueError(f"game clock must be a string, got {value!r}")
    match = CLOCK.fullmatch(value)
    if match is None:
        raise ValueError(f"invalid game clock {value!r}; expected minutes:seconds")
    seconds = int(match["seconds"])
    if seconds >= 60:
        raise ValueError(f"invalid game clock {value!r}; seconds must be below 60")
    return int(match["minutes"]) * 60 + seconds


def format_seconds(seconds: int, *, sport: str) -> str:
    """Format clock seconds using the sport's display convention."""
    if type(seconds) is not int or seconds < 0:
        raise ValueError(f"clock seconds must be a non-negative integer, got {seconds!r}")
    minutes, seconds = divmod(seconds, 60)
    return (f"{minutes:02d}:{seconds:02d}" if sport == "soccer"
            else f"{minutes}:{seconds:02d}")


def elapsed_seconds(value: str, period: int, *, sport: str) -> int:
    """Convert the sport's displayed game clock to elapsed seconds within its period."""
    duration = period_seconds(period, sport=sport)
    seconds = parse_seconds(value)
    if sport == "soccer":
        start = soccer_half_start(period)
        if seconds < start:
            raise ValueError(
                f"game clock {value!r} precedes {format_seconds(start, sport=sport)} "
                f"for period {period}"
            )
        return seconds - start
    if seconds > duration:
        raise ValueError(
            f"game clock {value!r} exceeds {format_seconds(duration, sport=sport)} "
            f"for period {period}"
        )
    return duration - seconds
