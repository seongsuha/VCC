"""What a build says about itself while it is running.

A build is the longest thing in this project — hours, for a corpus with video — and without this it
would say nothing at all until it finished. Two questions have to be answerable at any moment, by a
person and by a program: *is it alive*, and *how far along is it*.

Two files, written next to the build they describe, `builds/<build_id>/<build_exec_id>/`:

    build.log        the readable account, with progress
    progress.json    the current position, overwritten, cheap to poll

Logs are files rather than stdout on purpose. SLURM writes job output somewhere different every
run and it is unfindable a week later; the account of a build belongs with the build.

Under sharding each process writes its own pair — `build.shard3.log`, `progress.shard3.json` —
because eight processes writing one file produces mush.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TextIO

__all__ = ["BuildLog", "format_duration"]

PROGRESS_EVERY_SECONDS = 30.0


def format_duration(seconds: float) -> str:
    """`0:31`, `4m41s`, `2h13m` — short enough to sit in a log line."""
    seconds = int(max(seconds, 0))
    if seconds < 60:
        return f"0:{seconds:02d}"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


class BuildLog:
    """The running account of one build, or of one shard of one.

    Everything goes to the file and to stdout, so it can be watched live under `srun` and read
    afterwards in the build directory.
    """

    def __init__(self, out: Path, shard: str | None = None, echo: bool = True) -> None:
        out.mkdir(parents=True, exist_ok=True)
        suffix = f".shard{shard.split('/')[0]}" if shard else ""
        self.path = out / f"build{suffix}.log"
        self.progress_path = out / f"progress{suffix}.json"
        self.shard = shard
        self.echo = echo
        self.started = time.time()
        self.warnings = 0
        self.stage_name = ""
        self.stage_n = 0
        self.stages = 0
        self._last_progress = 0.0
        self._stage_started = self.started
        self._handle: TextIO = self.path.open("w", buffering=1)

    # ── the lines it writes ───────────────────────────────────────────────────

    def _write(self, tag: str, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')}  {tag:<6} {message}"
        if self._handle.closed:
            # a late line is not worth failing a build that has otherwise finished
            self._handle = self.path.open("a", buffering=1)
        self._handle.write(line + "\n")
        if self.echo:
            print(line, flush=True)

    def start(self, representation: str, scope: str, **facts: Any) -> None:
        where = f" | shard {self.shard}" if self.shard else ""
        self._write("START", f"{representation} | scope {scope}{where}")
        for key, value in facts.items():
            self._write("", f"{key.replace('_', ' ')}: {value}")

    def stage(self, name: str, n: int, of: int) -> None:
        """Begin a numbered stage, so 'how far through the whole build' is answerable."""
        self.stage_name, self.stage_n, self.stages = name, n, of
        self._stage_started = time.time()
        self._last_progress = 0.0
        self._write("STAGE", f"{n}/{of} {name}")

    def note(self, message: str) -> None:
        self._write("", message)

    def warn(self, message: str) -> None:
        """Always name the thing that went wrong, never just the batch it was in."""
        self.warnings += 1
        self._write("", f"WARN {message}")

    def progress(self, done: int, total: int | None = None, force: bool = False) -> None:
        """A progress line, at most every thirty seconds.

        Rate-limited rather than per record: a line per record, at a million records, is not a log
        but a second copy of the corpus.
        """
        now = time.time()
        if not force and now - self._last_progress < PROGRESS_EVERY_SECONDS:
            return
        self._last_progress = now

        elapsed = now - self._stage_started
        rate = done / elapsed if elapsed > 0 else 0.0

        # An expected total is an estimate and can be wrong. Once it is overshot it is worthless,
        # so drop it rather than report past 100% with a negative time remaining — a progress display
        # that is confidently wrong is worse than one that admits it does not know.
        if total and done > total:
            total = None
        percent = (100.0 * done / total) if total else None
        eta = max(0.0, (total - done) / rate) if (total and rate > 0) else None

        head = f"{percent:5.0f}%" if percent is not None else "     "
        counted = f"{done:,}/{total:,}" if total else f"{done:,}"
        line = f"{counted} | {rate:,.0f}/s | elapsed {format_duration(elapsed)}"
        if eta is not None:
            line += f" | left ~{format_duration(eta)}"
        self._write(head, line)

        self.progress_path.write_text(json.dumps({
            "stage": self.stage_name, "stage_n": self.stage_n, "of": self.stages,
            "done": done, "total": total,
            "percent": round(percent, 1) if percent is not None else None,
            "rate_per_s": round(rate, 1), "elapsed_s": round(elapsed, 1),
            "eta_s": round(eta, 1) if eta is not None else None,
            "shard": self.shard, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }) + "\n")

    def done(self, records: int, verify: str = "ok", **counts: int) -> None:
        """The last line answers 'did this work?' without opening the manifest."""
        parts = [format_duration(time.time() - self.started), f"{records:,} records"]
        if counts:
            parts.append(" | ".join(f"{k} {v:,}" for k, v in counts.items()))
        parts.append(f"{self.warnings} warning{'' if self.warnings == 1 else 's'}")
        parts.append(f"verify: {verify}")
        self._write("DONE", " | ".join(parts))
        self.close()

    def failed(self, why: str) -> None:
        self._write("FAILED", f"after {format_duration(time.time() - self.started)}: {why}")
        self.close()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> "BuildLog":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None and not self._handle.closed:
            self.failed(f"{exc_type.__name__}: {exc}")
        self.close()
