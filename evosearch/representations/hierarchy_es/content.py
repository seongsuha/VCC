"""Ordered events, window context and clip captions for hierarchy compilation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from evosearch.ingest.playbyplay import Event
from evosearch.representations.hierarchy_es import clock


@dataclass(frozen=True, slots=True)
class WindowContext:
    """A window caption with match-clock bounds in seconds and internal clip provenance."""

    period: int
    clock_start: int
    clock_end: int
    caption: str
    clip_id: str

    @property
    def line(self) -> str:
        start = clock.format_seconds(self.clock_start, sport="soccer")
        end = clock.format_seconds(self.clock_end, sport="soccer")
        return f"[{self.period}H {start}–{end}] {self.caption}"


@dataclass(frozen=True, slots=True)
class ClipCaption:
    """An unmodified Default caption with closed period-relative elapsed bounds."""

    clip_id: str
    period: int
    elapsed_start: int
    elapsed_end: int
    caption: str


Entry: TypeAlias = Event | WindowContext | ClipCaption
