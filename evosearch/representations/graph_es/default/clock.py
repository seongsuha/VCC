"""Source clock intervals and displayed queries for Default graph Events."""

from __future__ import annotations

import re


#: Nominal Soccer half duration; elapsed source clocks may include added time.
HALF_SECONDS = 45 * 60


def validate_period(period: int, *, sport: str) -> None:
    """Require one of the sport's numbered periods."""
    if type(period) is not int or period < 1 or (sport == "soccer" and period not in (1, 2)):
        raise ValueError(f"invalid {sport} period {period!r}")


def seconds(value: str) -> int:
    """Parse nonnegative minutes and two-digit seconds without clamping."""
    if not isinstance(value, str) or re.fullmatch(r"[0-9]+:[0-9]{2}", value) is None:
        raise ValueError(f"invalid game clock {value!r}; expected minutes:seconds")
    minutes, remainder = map(int, value.split(":"))
    if remainder >= 60:
        raise ValueError(f"invalid game clock {value!r}; seconds must be below 60")
    return minutes * 60 + remainder


def period_seconds(period: int, *, sport: str) -> int:
    """The nominal length of a period: a Soccer half, or a Basketball quarter or overtime."""
    return HALF_SECONDS if sport == "soccer" else (720 if period <= 4 else 300)


def remaining_seconds(value: str, *, period: int, sport: str) -> int:
    """Validate a source remaining clock against its nominal period duration."""
    validate_period(period, sport=sport)
    result = seconds(value)
    if result > period_seconds(period, sport=sport):
        raise ValueError(f"{value!r} is outside the period clock")
    return result


def interval(start: str, end: str, *, period: int, sport: str) -> tuple[int, int]:
    """Return source bounds as remaining seconds or Soccer match-elapsed seconds."""
    validate_period(period, sport=sport)
    if sport == "basketball":
        values = [remaining_seconds(value, period=period, sport=sport) for value in (start, end)]
        return min(values), max(values)
    first, last = seconds(start), seconds(end)
    if last < first:
        raise ValueError("reversed Soccer elapsed-clock bounds")
    origin = (period - 1) * HALF_SECONDS
    return origin + first, origin + last


def display_interval(start: str, end: str, *, period: int, sport: str) -> dict[str, str]:
    """Return the public clock range without inventing an action timestamp."""
    low, high = interval(start, end, period=period, sport=sport)
    if sport == "basketball":
        return {"start_remaining": start, "end_remaining": end}
    return {"start": f"{low // 60:02d}:{low % 60:02d}",
            "end": f"{high // 60:02d}:{high % 60:02d}"}


def query_interval(value: str, *, period: int, sport: str) -> tuple[int, int]:
    """Parse a displayed moment or inclusive span in the selected period."""
    validate_period(period, sport=sport)
    if not isinstance(value, str):
        raise ValueError("game clock query must be text")
    parts = value.strip().split("-")
    if len(parts) not in (1, 2):
        raise ValueError(f"invalid game clock query {value!r}")
    values = [seconds(part.strip()) for part in parts]
    if sport == "basketball":
        for part in parts:
            remaining_seconds(part.strip(), period=period, sport=sport)
    elif min(values) < (period - 1) * HALF_SECONDS:
        raise ValueError("game clock query precedes the selected Soccer half")
    return min(values), max(values)
