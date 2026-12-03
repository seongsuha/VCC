"""What a build produced, and whether that matches what it said it would produce.

A representation can be written by the proposer in a shape nobody anticipated, so the build system
cannot check it against a fixed expectation — there is no fixed expectation. The only thing it can
check against is **what the representation declared about itself**:

    the indices it names          must exist and be non-empty
    the record types it names     must actually appear
    the fields it declares        must actually be populated
    everything it embeds          must come out with a vector

Each check catches a build that succeeded and produced nothing usable: an index nothing wrote to, a
record type that vanished, documents written with no embedding and so invisible to search.

The manifest is also the record of what a build cost. `build_wall_s`, stamped by `record_wall_s`
from the timed stages, is what the Pareto frontier prices a structural change against, so a build
that took a shortcut has to say so rather than reporting a small number.

**Sharding.** A build can run as N processes, each taking every Nth record and knowing only its own
slice. A shard writes `manifest.shard<i>.json` and **is not verified**: its counts are a fraction of
the build, so a declared type it happened not to receive looks like a type that never appeared.
`merge.py` adds the shards up and verifies the sum. One path shared between shards would mean the
last writer decides what the build claims to be.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from evosearch.ingest.records import Record

__all__ = ["BuildManifest", "verify", "write", "write_samples", "git_commit",
           "shard_paths", "reset_stages", "record_stage", "record_wall_s", "build_wall_s",
           "MANIFEST_FILE", "STAGES_FILE", "DERIVE_NOTES"]

#: The stages of one build and how long each took, one JSON line per stage, beside its manifest.
STAGES_FILE = "build_stages.jsonl"

SAMPLES_PER_TYPE = 20

#: The merged manifest — the one every reader wants. A shard never writes this.
MANIFEST_FILE = "build_manifest.json"

#: What the deriving pass records that a reader of the finished build has to see. It is the only pass
#: that meets every record, so a fact about the whole set is known there and nowhere else — and the
#: manifest anyone opens is written by the pass after it, or by the merge after that.
DERIVE_NOTES = ("longest_embedded_record", "records_past_the_embedder",
                "answers_reused", "answers_reused_uncosted")


@dataclass
class BuildManifest:
    """Everything about one build, in one file."""

    build_id: str
    representation: str
    sport: str
    scope: str
    started: str
    #: Which execution of the build this is; see `identity.Execution`.
    build_exec_id: str
    #: What the execution was built from, as it was pinned when the execution was created. The
    #: fingerprint is `CorpusSpec.fingerprint()`: it shows a corpus file was added, removed, resized
    #: or touched, and does not show that two files' contents are the same.
    video_mode: str
    corpus_root: str
    corpus_fingerprint: str
    namespace: str = ""               # who the build belongs to; part of its index names when set
    #: The finished build whose documents and clips this one reads, or empty for one that indexes its
    #: own; see `identity.Execution`.
    evidence_execution: str = ""
    #: The id of each index this execution owns, by role. Everything that reaches an index reads its
    #: name from here rather than composing it again.
    index_ids: dict[str, str] = field(default_factory=dict)
    finished: str = ""
    shard: str = ""                   # "3/8" on a shard's own manifest, "" on a merged one
    shards_merged: int = 0            # how many shard manifests went into this one
    index_time_s: float = 0.0
    #: The candidate-controlled build: preparing, deriving, the embedding shards and the merge, each
    #: timed inside its own stage by the script that runs them. **The cost unit builds are compared
    #: on**, and the same boundary whether a person ran the build or a candidate's gate did. Waiting —
    #: for the node, for a mode, for another build — falls between stages and is never part of it.
    build_wall_s: float = 0.0
    #: The stages `build_wall_s` is the sum of, by name. A build that reads another's evidence also
    #: records `evidence_build_wall_s` and `structure_build_wall_s` beside it; see `record_wall_s`.
    build_stages: dict[str, float] = field(default_factory=dict)
    derive_model: str = ""            # the model `derive()` called; part of what its answers mean
    cost: str = "measured"            # "measured" | "resumed" — never let a shortcut look cheap
    git_commit: str = ""
    declared: dict[str, Any] = field(default_factory=dict)
    indices: list[dict[str, Any]] = field(default_factory=list)
    records: dict[str, int] = field(default_factory=dict)   # by record type, and only that
    notes: dict[str, Any] = field(default_factory=dict)     # anything else worth recording
    embedding: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def git_commit(project: Path | None = None) -> str:
    """The commit a build was produced at, so a run can be traced back to its code."""
    root = project or Path(__file__).resolve().parent.parent.parent
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=10)
        commit = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except Exception:
        return "unknown"


def verify(declared: dict[str, Any], indices: list[dict[str, Any]],
           records: dict[str, int]) -> list[str]:
    """Compare what was declared against what came out. Returns a list of problems, in English.

    `declared` is the representation's own account of itself:
        indices     [{name, dim}, ...]        what it will write
        doc_types   [...]                     what record types it will produce
        embedded    [...]                     which of those get a vector
    """
    problems: list[str] = []
    written = {i["index"]: i for i in indices}

    for spec in declared.get("indices", []):
        name = spec["name"] if isinstance(spec, dict) else spec
        if name not in written:
            problems.append(f"declared index {name!r} was never written to")
        elif written[name]["written"] == 0:
            problems.append(f"declared index {name!r} is empty")

    for name in written:
        if name not in {s["name"] if isinstance(s, dict) else s
                        for s in declared.get("indices", [])}:
            problems.append(f"wrote to index {name!r}, which was not declared")

    produced = set(records)
    for doc_type in declared.get("doc_types", []):
        if doc_type not in produced:
            problems.append(f"declared record type {doc_type!r} never appeared")
        elif records[doc_type] == 0:
            problems.append(f"declared record type {doc_type!r} produced 0 records")

    for doc_type in produced - set(declared.get("doc_types", [])):
        problems.append(f"produced record type {doc_type!r}, which was not declared")

    for entry in indices:
        for missing in entry.get("fields_missing", []):
            problems.append(f"{entry['index']}: declared field {missing!r} was never populated")

    return problems


def write_samples(records: Iterable[Record], out: Path,
                  per_type: int = SAMPLES_PER_TYPE) -> list[str]:
    """Save a few records of each type as plain text, for reading.

    Counts prove a build produced *something*; they cannot show a timeline in the wrong order or a
    date parsed as the wrong year. Twenty examples of each type, readable in a minute, are the only
    thing that catches content that is well-formed and wrong.
    """
    out.mkdir(parents=True, exist_ok=True)
    seen: dict[str, list[Record]] = {}
    for record in records:
        bucket = seen.setdefault(record.doc_type, [])
        if len(bucket) < per_type:
            bucket.append(record)

    written = []
    for doc_type, bucket in sorted(seen.items()):
        path = out / f"{doc_type}.txt"
        blocks = []
        for r in bucket:
            meta = json.dumps(r.meta, ensure_ascii=False)[:600]
            blocks.append(f"--- {r.doc_id} ---\n{meta}\n\n{r.text[:2000]}")
        path.write_text("\n\n".join(blocks) + "\n")
        written.append(str(path.name))
    return written


def shard_paths(out: Path) -> list[Path]:
    """Every shard manifest in a build directory, in shard order."""
    return sorted(out.glob("manifest.shard*.json"),
                  key=lambda p: int(p.stem.removeprefix("manifest.shard") or 0))


def reset_stages(out: Path) -> None:
    """Forget every stage recorded for the build at `out`, before a build there starts again."""
    (Path(out) / STAGES_FILE).unlink(missing_ok=True)


def record_stage(out: Path, stage: str, seconds: float) -> None:
    """Append one stage's duration to the build at `out`.

    The passes are separate processes, so only the script running them sees where a stage begins and
    ends; it measures each one inside the stage and records it here.
    """
    Path(out).mkdir(parents=True, exist_ok=True)
    with (Path(out) / STAGES_FILE).open("a") as handle:
        handle.write(json.dumps({"stage": stage, "wall_s": round(float(seconds), 1)}) + "\n")


def record_wall_s(out: Path) -> float:
    """Stamp the build's cost onto the manifest it wrote. Returns `build_wall_s`.

    The cost is the sum of the recorded stages. For a build that reads another's evidence it is that
    sum plus the evidence build's own `build_wall_s`, each kept beside the total, and the evidence
    build's phases are copied into this build's metrics as `evidence_phases`.

    Raises `FileNotFoundError` when the build wrote no manifest, which is a build that failed, and
    `ValueError` when no stage was recorded, since a build with no measured stage has no cost to stamp.
    For a build that reads another's evidence, also raises when that build's cost or metrics are not
    on record, since half a system's cost is not its cost.
    """
    path = Path(out) / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no {MANIFEST_FILE} in {out}, so there is no build to record a "
                                f"time against")
    stages_path = Path(out) / STAGES_FILE
    lines = stages_path.read_text().splitlines() if stages_path.is_file() else []
    stages: dict[str, float] = {}
    for line in filter(None, lines):
        entry = json.loads(line)
        stages[entry["stage"]] = stages.get(entry["stage"], 0.0) + float(entry["wall_s"])
    if not stages:
        raise ValueError(f"no stage of the build in {out} was recorded, so it has no cost to stamp")
    record = json.loads(path.read_text())
    record["build_stages"] = {name: round(value, 1) for name, value in stages.items()}
    record["build_wall_s"] = round(sum(stages.values()), 1)
    if record.get("evidence_execution"):
        from evosearch.ingest import evidence

        record.update(evidence.with_evidence_cost(Path(out), record["evidence_execution"],
                                                  record["build_wall_s"]))
    path.write_text(json.dumps(record, indent=1) + "\n")
    return record["build_wall_s"]


def build_wall_s(out: Path | str) -> float | None:
    """What one finished build cost, or None when nothing measured it.

    None rather than zero for a build with no stamp: absent and free are different facts, and a
    frontier told a build was free would rank it first on the axis it was never measured on. A stamp
    of zero is a measurement — a build whose stages each took under a tenth of a second.
    """
    path = Path(out) / MANIFEST_FILE
    if not path.is_file():
        return None
    try:
        recorded = json.loads(path.read_text()).get("build_wall_s")
    except (OSError, ValueError):
        return None
    return float(recorded) if isinstance(recorded, (int, float)) and recorded >= 0 else None


def write(out: Path, manifest: BuildManifest, shard: str | None = None,
          extra_problems: Iterable[str] = ()) -> BuildManifest:
    """Finish a manifest and save it. Returns it, so a build can end with `return manifest.write(...)`.

    With `shard`, this is one process's slice: it goes to its own file and **is not verified**, for
    the reason in the module docstring. `merge` verifies the sum.

    `problems` is always recomputed here, never read from the manifest handed in — verification
    happening in exactly one place is what stops a caller's own findings and this one's from
    disagreeing. Anything a caller found goes in through `extra_problems` and is kept in front,
    because "shard 2 wrote nothing" explains the count problems that follow it.
    """
    manifest.finished = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest.shard = shard or ""
    manifest.problems = list(extra_problems) + ([] if shard else
                                                verify(manifest.declared, manifest.indices,
                                                       manifest.records))
    if not manifest.git_commit:
        manifest.git_commit = git_commit()

    index = (shard or "").partition("/")[0]
    name = f"manifest.shard{index}.json" if shard else MANIFEST_FILE

    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(asdict(manifest), indent=1) + "\n")
    return manifest
