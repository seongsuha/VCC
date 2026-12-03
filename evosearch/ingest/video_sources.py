"""Clip windows → records, one reader per video mode. The video half of reading the corpus.

A clip is a short window of a game's video, and its record is the same shape in both modes:

    text   what the clip's text is in this mode
    meta   the window itself — which game, which quarter, where it sits in the video file and on
           the game clock, and the two teams playing

Both modes' windows files nest the same way: a window's quarter and video placement on the window,
its game clock and its events under `metadata`. The text is always its events' captions, and what
the events are is the whole of the difference between the modes:

    oracle    the window's recorded events, one caption per line, in the order they are stored
    default   one event, keyed by the window's id, whose caption was generated offline from the
              window's frames

**Neither reader looks at the other mode's material.** A Default window holds exactly the keys
listed below and nothing recorded: no game log, players or event ids, and no event time or score.
A Default reader handed anything more refuses it rather than reading around it, because a Default
build that saw it would be measuring the log rather than the captioner.

A window the Default captioner could not caption is part of the corpus and is not indexed, and so is
an Oracle window in which no recorded event lies: the corpus keeps every clip, and nothing is written
in for one that has no caption. Every such window is reported to the `VideoCoverage` the reader is
given, so a tool asked about it can tell a clip with no caption from a clip that does not exist.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from evosearch.corpus import Game
from evosearch.ingest.records import Record

__all__ = ["VIDEO_TYPE", "FAILURE_STATUSES", "ORACLE_NO_EVENT", "COVERAGE_FILE", "WINDOWS_FILE",
           "VideoCoverage", "InvalidWindow", "read_oracle_windows", "read_default_windows",
           "load_coverage"]

VIDEO_TYPE = "video_window"

#: The status of a Default window with no caption. One for every such window: a corpus says that a
#: clip has no caption, not why. A window carrying it is kept in the corpus and left out of the index.
FAILURE_STATUSES = ("caption_failed",)

#: The status of a Default window whose caption is indexed.
OK = "ok"

#: What the coverage record says of an Oracle window that lists no event. The reason is what a clip
#: lookup tells the agent about that clip.
ORACLE_NO_EVENT = {"status": "no_event", "reason": "no recorded event lies inside this clip"}

#: Where a build records the windows it read and the ones it left out, beside its manifest.
COVERAGE_FILE = "video_coverage.json"

#: The key in a game's `metadata.json` entry naming its windows file, in both modes.
WINDOWS_FILE = "clips_metadata"

#: Every key a Default window holds, at each level. A failed window also holds `failure_reason`,
#: and its `events` is empty.
_DEFAULT_KEYS = {"window_id", "game_id", "period", "video_window", "caption_status", "metadata"}
_DEFAULT_METADATA_KEYS = {"window_id", "game_id", "game_clock_window", "events"}
_DEFAULT_EVENT_KEYS = {"caption"}


class InvalidWindow(ValueError):
    """A window that does not have the shape its mode's reader requires."""


@dataclass
class VideoCoverage:
    """Every window a build read, and why each one it did not index was left out."""

    video_mode: str
    windows: int = 0
    indexed: int = 0
    unavailable: dict[str, dict[str, str]] = field(default_factory=dict)

    def write(self, out: Path) -> str:
        """Write the record beside the build. Returns its path relative to `out`."""
        path = Path(out) / COVERAGE_FILE
        path.write_text(json.dumps({"video_mode": self.video_mode, "windows": self.windows,
                                    "indexed": self.indexed,
                                    "unavailable": dict(sorted(self.unavailable.items()))},
                                   indent=1) + "\n")
        return COVERAGE_FILE


def load_coverage(build: Path) -> VideoCoverage:
    """A finished build's coverage record. Raises if the build wrote none."""
    path = Path(build) / COVERAGE_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no {COVERAGE_FILE} in {build}, so an unindexed clip cannot be told "
                                f"apart from one that does not exist")
    loaded = json.loads(path.read_text())
    return VideoCoverage(video_mode=loaded["video_mode"], windows=loaded["windows"],
                         indexed=loaded["indexed"], unavailable=loaded["unavailable"])


def _clock(value: Any, clip_id: str, field_name: str) -> float:
    """'11:35' -> 695.0. Raises on anything else."""
    if not isinstance(value, str) or value.count(":") != 1:
        raise InvalidWindow(f"{clip_id}: {field_name} is {value!r}, not mm:ss")
    minutes, seconds = value.split(":")
    if not (minutes.isdigit() and seconds.isdigit()):
        raise InvalidWindow(f"{clip_id}: {field_name} is {value!r}, not mm:ss")
    return int(minutes) * 60 + int(seconds)


def _window_meta(game: Game, clip_id: str, period: Any, video: Any,
                 clock: Any) -> dict[str, Any]:
    """The fields every clip record carries, from the window's own placement in the game."""
    if not isinstance(period, int) or isinstance(period, bool) or period < 1:
        raise InvalidWindow(f"{clip_id}: period is {period!r}, not a quarter number")
    if not isinstance(video, dict) or not all(
            isinstance(video.get(k), (int, float)) for k in ("start", "end")):
        raise InvalidWindow(f"{clip_id}: video_window is {video!r}, not a start and an end")
    if not isinstance(clock, dict):
        raise InvalidWindow(f"{clip_id}: game_clock_window is {clock!r}")
    remaining = (_clock(clock.get("start_remaining"), clip_id, "start_remaining"),
                 _clock(clock.get("end_remaining"), clip_id, "end_remaining"))
    info = game.info
    return {
        "clip_id": clip_id,
        "date": info["date"],
        "period": period,
        "game_teams": [info["team1"], info["team2"]],
        "time_remaining_min": min(remaining),
        "time_remaining_max": max(remaining),
        "video_window_start": float(video["start"]),
        "video_window_end": float(video["end"]),
    }


def _record(game: Game, clip_id: str, text: str, meta: dict[str, Any]) -> Record:
    return Record(doc_id=clip_id, doc_type=VIDEO_TYPE, text=text, sport=game.sport,
                  season=game.season, game_id=game.game_id, meta=meta)


def read_oracle_windows(game: Game, clips: dict[str, Any],
                        coverage: VideoCoverage) -> Iterator[Record]:
    """One record per window of an Oracle game that lists an event, its recorded captions as the text.

    `clips` is the game's parsed `clips_metadata.json`. A window that lists no event is reported to
    `coverage` and not indexed. A listed event with an empty caption raises: it would be a clip the
    agent can find and never read.
    """
    if coverage.video_mode != "oracle":
        raise ValueError(f"an oracle reader was given {coverage.video_mode} coverage")
    for clip_id, window in clips["windows"].items():
        if window.get("window_id") != clip_id:
            raise InvalidWindow(f"{game.game_id}: window {clip_id} names itself "
                                f"{window.get('window_id')!r}")
        meta = window["metadata"]
        captions = [event["caption"] for event in meta["events"].values()]
        if not all(isinstance(c, str) and c.strip() for c in captions):
            raise InvalidWindow(f"{clip_id}: an oracle window with an empty caption")
        coverage.windows += 1
        if not captions:
            coverage.unavailable[clip_id] = dict(ORACLE_NO_EVENT)
            continue
        coverage.indexed += 1
        yield _record(game, clip_id, "\n".join(captions),
                      _window_meta(game, clip_id, window.get("period"), window.get("video_window"),
                                   meta.get("game_clock_window")))


def _exact_keys(clip_id: str, where: str, value: Any, keys: set[str]) -> None:
    """Raises unless `value` is a mapping holding exactly `keys`."""
    if not isinstance(value, dict):
        raise InvalidWindow(f"{clip_id}: {where} is {type(value).__name__}, not a mapping")
    missing, extra = keys - set(value), set(value) - keys
    if missing:
        raise InvalidWindow(f"{clip_id}: {where} has no {sorted(missing)}")
    if extra:
        raise InvalidWindow(f"{clip_id}: {where} carries {sorted(extra)}, which no default window "
                            f"has")


def read_default_windows(game: Game, windows: dict[str, Any],
                         coverage: VideoCoverage) -> Iterator[Record]:
    """One record per captioned window of a Default game.

    `windows` is the game's parsed windows file. A window is indexed when its status is `ok` and
    its one event, keyed by the window's id, has a caption that is not empty; it is reported to
    `coverage` and skipped when its status is one of `FAILURE_STATUSES`, its events are empty and
    it gives a reason. Anything else raises `InvalidWindow`: a key no Default window has, a missing
    or unknown status, an `ok` window with no caption or with other events, and a failure that
    still has an event or no reason.
    """
    if coverage.video_mode != "default":
        raise ValueError(f"a default reader was given {coverage.video_mode} coverage")
    for clip_id, window in windows["windows"].items():
        status = window.get("caption_status") if isinstance(window, dict) else None
        failed = status in FAILURE_STATUSES
        _exact_keys(clip_id, "window", window,
                    _DEFAULT_KEYS | {"failure_reason"} if failed else _DEFAULT_KEYS)
        metadata = window["metadata"]
        _exact_keys(clip_id, "metadata", metadata, _DEFAULT_METADATA_KEYS)
        for named in (window, metadata):
            if named["window_id"] != clip_id or named["game_id"] != game.game_id:
                raise InvalidWindow(f"{clip_id}: window names itself {named['window_id']!r} in "
                                    f"game {named['game_id']!r}, not {clip_id} in {game.game_id}")
        meta = _window_meta(game, clip_id, window["period"], window["video_window"],
                            metadata["game_clock_window"])
        events = metadata["events"]
        if not isinstance(events, dict):
            raise InvalidWindow(f"{clip_id}: events is {type(events).__name__}, not a mapping")
        coverage.windows += 1

        if status == OK:
            if list(events) != [clip_id]:
                raise InvalidWindow(f"{clip_id}: status ok with events {list(events)}, not the one "
                                    f"event {clip_id}")
            _exact_keys(clip_id, "event", events[clip_id], _DEFAULT_EVENT_KEYS)
            caption = events[clip_id]["caption"]
            if not isinstance(caption, str):
                raise InvalidWindow(f"{clip_id}: caption is {caption!r}, not a string")
            if not caption.strip():
                raise InvalidWindow(f"{clip_id}: status ok with an empty caption")
            coverage.indexed += 1
            yield _record(game, clip_id, caption, meta)
        elif failed:
            reason = window["failure_reason"]
            if events:
                raise InvalidWindow(f"{clip_id}: status {status} with events {list(events)}")
            if not isinstance(reason, str) or not reason.strip():
                raise InvalidWindow(f"{clip_id}: status {status} with no failure_reason")
            coverage.unavailable[clip_id] = {"status": status, "reason": reason}
        else:
            raise InvalidWindow(f"{clip_id}: caption_status is {status!r}, not {OK!r} or one of "
                                f"{FAILURE_STATUSES}")
