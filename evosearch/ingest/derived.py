"""The file between the two passes.

A build derives once and indexes in parallel, so what `derive()` produced has to be written down and
read back. Everything about that file lives here: where it is, what a record looks like in it, and
whether a shard is reading a slice of the build it thinks it is.

One module rather than a few helpers beside the contract, because none of it is anything a
representation implements. `base.py` says what a representation must provide; this is plumbing under
it.

The records are split as they are written, one file per shard, rather than written once and skipped
over N times. Eight processes each streaming past seven-eighths of a gigabyte is a lot of filesystem
for nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from evosearch.ingest.records import Record

__all__ = ["path", "Slices", "read", "check", "MANIFEST_FILE"]

#: What the deriving pass leaves beside the records: when it ran, how long it took, how many slices
#: it wrote and how many records went into each. The merge needs the timing, and `check` needs the
#: counts.
MANIFEST_FILE = "derive_manifest.json"


def path(out: Path, index: int) -> Path:
    """Where one slice waits between the passes."""
    return Path(out) / f"derived.shard{index}.jsonl"


class Slices:
    """The open slice files, and the round-robin between them.

    A context manager because a build that raises partway through must still close its files, and
    because the alternative — a `finally` in the caller — puts this module's business back in
    `base.py`.
    """

    def __init__(self, out: Path, shards: int) -> None:
        self.out = Path(out)
        self.shards = shards
        self.counts = [0] * shards
        self._handles: list = []
        self._seen = 0

    def __enter__(self) -> "Slices":
        self.out.mkdir(parents=True, exist_ok=True)
        # Slices from an earlier deriving pass go first. Deriving into four where eight were written
        # before leaves four files nothing will overwrite, and a later `--shard 5/8` would read one
        # of them — records from a build that no longer exists, indexed without complaint.
        for stale in self.out.glob("derived.shard*.jsonl"):
            stale.unlink()
        self._handles = [path(self.out, i).open("w") for i in range(self.shards)]
        return self

    def __exit__(self, *_: object) -> None:
        for handle in self._handles:
            handle.close()

    def write(self, record: Record) -> None:
        """One record into the next slice, by position.

        Every nth record rather than every nth game, so slices stay even when documents differ
        wildly in length and no shard has to know what the others are doing.
        """
        index = self._seen % self.shards
        self._handles[index].write(_to_line(record) + "\n")
        self.counts[index] += 1
        self._seen += 1


def read(out: Path, index: int) -> Iterator[Record]:
    """One slice, back off disk and into the pipeline.

    A generator because the indexing pass is lazy: a million records is a lot to hold, and the
    vectors `embed()` is about to attach are far larger than the text.
    """
    with path(out, index).open() as handle:
        for line in handle:
            if line.strip():
                yield Record(**json.loads(line))


def check(out: Path, shard: str | None) -> None:
    """Is this shard reading a slice of the build it thinks it is?

    The failure this prevents is the quiet one. Derive into eight slices, then run four shards: each
    reads its own file, indexes an eighth, and finishes. Four of four shards are present, the
    manifest verifies, and the build reports itself complete holding half the corpus.

    Nothing else would catch it. The counts are low and there is no number to compare them against —
    which is why the deriving pass writes down how many slices it made and how large each was.
    """
    if not shard or "/" not in shard:
        return
    manifest = Path(out) / MANIFEST_FILE
    if not manifest.is_file():
        return

    notes = json.loads(manifest.read_text()).get("notes") or {}
    asked = int(shard.partition("/")[2])
    derived = notes.get("slices")
    if derived and derived != asked:
        raise ValueError(
            f"this shard is one of {asked}, but the deriving pass wrote {derived} slices. Every "
            f"record would not be indexed exactly once — some missed, some twice — and the merged "
            f"manifest would report a complete build either way. Re-derive with --shards {asked}, "
            f"or run {derived} shards.")

    index = int(shard.partition("/")[0])
    expected = notes.get("derived_per_slice") or []
    if expected and index < len(expected):
        found = sum(1 for line in path(out, index).open() if line.strip())
        if found != expected[index]:
            raise ValueError(
                f"slice {index} holds {found:,} records and the deriving pass wrote "
                f"{expected[index]:,}. The file has changed since it was written.")


def _to_line(record: Record) -> str:
    """One record as one line of JSON. `vector` is left out — nothing has one until `embed()`."""
    payload = {"doc_id": record.doc_id, "doc_type": record.doc_type, "text": record.text,
               "sport": record.sport, "season": record.season, "game_id": record.game_id,
               "meta": record.meta}
    try:
        return json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError):
        raise TypeError(_unwritable(record)) from None


def _unwritable(record: Record) -> str:
    """Which field stopped the record being written, said in full.

    Worth the extra pass. `meta` is open by design — a candidate's `derive()` invents record types
    nobody anticipated — and the index accepts anything there, because `es.py` drops undeclared
    metadata on the way in. Writing records to disk between derive and embed is the one place that
    requires every value to be JSON, so a build that fails here should not have to be bisected to
    find out where.
    """
    for key, value in (record.meta or {}).items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            return (f"{record.doc_id} ({record.doc_type}) carries meta[{key!r}] of type "
                    f"{type(value).__name__}, which cannot be written to the derived file. "
                    f"Records are written to disk between derive and embed, so everything in a "
                    f"record's meta has to be JSON: strings, numbers, lists, dicts, None.")
    return (f"{record.doc_id} ({record.doc_type}) cannot be written to the derived file, and the "
            f"offending value is not in meta. Check doc_id, doc_type, text, sport, season and "
            f"game_id are the plain types Record declares.")
