"""Putting the shards back together.

A sharded build leaves N manifests and N metrics files, each true about one slice and none true
about the build. This adds them up, verifies the sum, and writes the two files every reader wants:
`build_manifest.json` and `build_metrics.json`.

Its own module because it is a third job: `manifest.py` says what a build produced, `meter.py` says
what it cost, and combining several of either is neither.

Three rules govern everything below.

**Counts add. Time does not.** There is one right answer for how many records a build produced, and
two for how long it took — the sum across shards, which is what it cost the cluster, and the longest
single shard, which is how long you waited. They differ by roughly the shard count. Both are
recorded and neither is chosen here; which one a Pareto axis means is the experiment's business.

**A phase is counted by the pass that did it.** The deriving pass reads the corpus and derives; the
shards read their slices back, embed and index. A shard's `sources` therefore sees the records the
deriving pass already counted, and each pass carries counts through the phases it never ran. Time is
work wherever it was spent and adds across every pass; a count comes only from the passes that did
the phase, or the build would report each record twice.

**A missing shard is named, not tolerated.** A build that is seven eighths complete looks finished
from outside: every index exists, every declared type appears, and the counts are quietly low.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evosearch.ingest import manifest as manifest_module
from evosearch.ingest import meter as meter_module
from evosearch.ingest.manifest import BuildManifest, verify
from evosearch.ingest.meter import COST_FIELDS, FIELDS, PHASES

__all__ = ["merge_build", "merge_manifests", "merge_metrics", "metrics_paths",
           "fold_deriving_pass"]


def merge_build(out: Path, writer: Any = None) -> tuple[BuildManifest, dict[str, Any] | None]:
    """Both halves, in the order a caller wants them.

    The metrics may be absent and that is not a failure: the manifests alone say what the build
    produced, so they are merged and returned with `None` in place of the metrics.

    **`writer` is how `bytes_stored` becomes true.** A shard measuring it as it finishes is wrong
    twice over: the other shards are still writing, and Elasticsearch reports committed segments
    rather than what is in flight — together they under-report the index by a large factor.
    Measured here instead, once, when the build is complete.
    """
    report = merge_manifests(out)
    try:
        metrics = merge_metrics(out)
    except FileNotFoundError:
        return report, None

    if writer is not None:
        from evosearch.ingest import es as es_module
        from evosearch.representations.base import directory_bytes

        names = [spec["name"] if isinstance(spec, dict) else spec
                 for spec in (report.declared.get("indices") or [])]
        metrics["notes"]["bytes_stored"] = (es_module.stored_bytes(writer, names)
                                            + directory_bytes(out))
        metrics["notes"]["bytes_stored_measured"] = "after the merge, with the index complete"
        (Path(out) / meter_module.METRICS_FILE).write_text(json.dumps(metrics, indent=1) + "\n")
    return report, metrics


def merge_manifests(out: Path) -> BuildManifest:
    """Add the shard manifests up, verify the sum, and write the real `build_manifest.json`.

    `index_time_s` becomes the deriving pass plus the longest shard, and `notes.index_time_s_sum`
    the deriving pass plus every shard, the total machine time beside it — see the module docstring
    for why both.
    """
    paths = manifest_module.shard_paths(out)
    if not paths:
        raise FileNotFoundError(
            f"no shard manifests in {out}. A sharded build writes manifest.shard0.json and so on; "
            f"an unsharded one writes {manifest_module.MANIFEST_FILE} directly and needs no merge.")

    from evosearch.ingest import identity

    # Who the build is comes from the execution's own record, never from a shard.
    shards = [json.loads(p.read_text()) for p in paths]
    execution, first = identity.execution_in(out), shards[0]
    merged = BuildManifest(
        **{field: getattr(execution, field) for field in identity.FIELDS},
        index_ids=first["index_ids"], started=min(s["started"] for s in shards),
        declared=first["declared"], embedding=first["embedding"], shards_merged=len(shards))

    for entry in shards:
        for doc_type, n in (entry.get("records") or {}).items():
            merged.records[doc_type] = merged.records.get(doc_type, 0) + n
        merged.artifacts += [a for a in entry.get("artifacts") or [] if a not in merged.artifacts]

    # Per index: written and doc_types add; the field sets are unioned before `fields_missing` is
    # recomputed. A field only some records carry can be absent from one shard and present in
    # another, so a shard's own `fields_missing` is not a fact about the build.
    by_index: dict[str, dict[str, Any]] = {}
    for entry in shards:
        for index in entry.get("indices") or []:
            target = by_index.setdefault(index["index"], {
                "index": index["index"], "written": 0, "doc_types": {},
                "declared_fields": index.get("declared_fields", []), "fields_present": []})
            target["written"] += index.get("written", 0)
            for doc_type, n in (index.get("doc_types") or {}).items():
                target["doc_types"][doc_type] = target["doc_types"].get(doc_type, 0) + n
            target["fields_present"] = sorted(set(target["fields_present"])
                                              | set(index.get("fields_present") or []))
    for target in by_index.values():
        target["fields_missing"] = sorted(set(target["declared_fields"]) - set(target["fields_present"]))
    merged.indices = [by_index[name] for name in sorted(by_index)]

    times = [s.get("index_time_s", 0.0) for s in shards]

    # A build is the deriving pass and then the shards, so its wall time is the first plus the
    # slowest of the second. Charging only the shards would price a representation that spent four
    # hours calling a model exactly as cheaply as one that parsed files.
    derive = _derive_manifest(out)
    # Each shard must name the same indices; the deriving pass names none.
    identity_problems = [problem for entry in shards for problem in identity.disagreements(
        merged, entry, (*identity.FIELDS, "index_ids"), f"shard {entry['shard']}")]
    if derive:
        identity_problems += identity.disagreements(merged, derive, identity.FIELDS,
                                                    "the deriving pass")
    derive_time = round(derive.get("index_time_s", 0.0), 1) if derive else 0.0

    merged.index_time_s = round(derive_time + max(times), 1)
    merged.notes["index_time_s_sum"] = round(derive_time + sum(times), 1)
    merged.notes["derive_time_s"] = derive_time
    merged.notes["index_time_s_shards"] = round(max(times), 1)
    merged.notes["shards"] = sorted(s.get("shard", "") for s in shards)
    if derive:
        merged.started = min(merged.started, derive.get("started", merged.started))
        merged.notes["derived_records"] = (derive.get("notes") or {}).get("derived_records")
        merged.artifacts += [a for a in derive.get("artifacts") or [] if a not in merged.artifacts]
        # Only the deriving pass calls a model and only it meets every record, so what it knows
        # about either reaches a reader through the manifest written here.
        merged.derive_model = derive.get("derive_model", "")
        for note in manifest_module.DERIVE_NOTES:
            if note in (derive.get("notes") or {}):
                merged.notes[note] = derive["notes"][note]

    return manifest_module.write(out, merged,
                                 extra_problems=_missing_shards(shards) + identity_problems)


def _derive_manifest(out: Path) -> dict[str, Any] | None:
    """What the deriving pass recorded, if this build had one.

    None when the file is absent, and the shards are then merged on their own, with no deriving
    time, model or notes added.
    """
    from evosearch.ingest import derived

    path = Path(out) / derived.MANIFEST_FILE
    return json.loads(path.read_text()) if path.is_file() else None


def _missing_shards(shards: list[dict]) -> list[str]:
    """`3/8` on each shard tells us how many there should be. Report any that never wrote."""
    totals = {int(s["shard"].partition("/")[2]) for s in shards if "/" in (s.get("shard") or "")}
    if len(totals) != 1:
        return [f"shard manifests disagree about how many shards there were: {sorted(totals)}"] \
            if totals else ["shard manifests do not say how many shards there were"]
    total = totals.pop()
    present = {int(s["shard"].partition("/")[0]) for s in shards}
    absent = sorted(set(range(total)) - present)
    return [f"shard {i} of {total} wrote no manifest — its records are not in this build"
            for i in absent]


def metrics_paths(out: Path) -> list[Path]:
    return sorted(Path(out).glob("metrics.shard*.json"),
                  key=lambda p: int(p.stem.removeprefix("metrics.shard") or 0))


def _stage_grid(out: Path) -> Path:
    return Path(out) / f"{meter_module.STAGE_METRICS_PREFIX}{meter_module.DERIVE_STAGE}.json"


def fold_deriving_pass(out: Path, grid: Path) -> None:
    """Add the deriving pass's grid into the one just written, where one process ran both passes.

    A sharded build adds the two in `merge_metrics`. An unsharded one writes a single grid from the
    second pass alone, so without this the phases of the first read zero in the only account of the
    build there is — which is indistinguishable from a pass that did nothing.

    Raises when that grid is absent. It is written by the pass this one is being called on behalf
    of, so its absence means that pass failed, and carrying on would publish those same zeros as a
    measurement.
    """
    stage = _stage_grid(out)
    if not stage.is_file():
        raise FileNotFoundError(
            f"{stage} does not exist, but the deriving pass that writes it ran in this process. "
            f"Its phases would be reported as zero, which is what a pass that did nothing reports.")
    folded = _summed([json.loads(stage.read_text()), json.loads(grid.read_text())])
    grid.write_text(json.dumps(folded, indent=1) + "\n")


def merge_metrics(out: Path) -> dict[str, Any]:
    """Add the shards up, and keep both readings of time.

    Counts and volumes add; `wall_s_sum` and `wall_s_longest` are both kept — see the module
    docstring.
    """
    paths = metrics_paths(out)
    if not paths:
        raise FileNotFoundError(f"no shard metrics in {out}")

    # The deriving pass is one more entry in the same summation. Its grid has `sources` and `derive`
    # filled; a shard's has `embed` and `index`, and a `sources` that is its slice read back. Adding
    # them gives one grid for the build, which is the only place the cost of calling a model appears
    # at all. What each phase counted comes from the pass that did it — see `_summed`.
    shards = [json.loads(p.read_text()) for p in paths]
    stage = _stage_grid(out)
    entries = ([json.loads(stage.read_text())] if stage.is_file() else []) + shards

    merged = _summed(entries)
    merged["shards_merged"] = len(shards)
    merged["stages_merged"] = len(entries) - len(shards)
    merged["notes"]["shards"] = [e.get("shard", "") for e in shards]

    path = Path(out) / meter_module.METRICS_FILE
    path.write_text(json.dumps(merged, indent=1) + "\n")
    return merged


#: Notes that are work rather than the state of the world, and so add across passes.
WORK_NOTES = ("unaccounted_s",)


def _summed(entries: list[dict]) -> dict[str, Any]:
    """Several grids as one: cost added, counts from the passes that did each phase."""
    merged: dict[str, Any] = {"fields": list(FIELDS), "phases": {}}
    deriving = [entry.get("stage") == meter_module.DERIVE_STAGE for entry in entries]

    for phase in PHASES:
        totals = {**{name: 0.0 for name in FIELDS}, "records_in": 0.0}
        by_type: dict[str, dict[str, float]] = {}
        walls = []
        for entry, derives in zip(entries, deriving):
            block = entry["phases"][phase]
            walls.append(block["wall_s"])
            # Without a deriving pass, every shard did every phase.
            did = not any(deriving) or derives == (phase in meter_module.DERIVING_PHASES)
            for name in (*FIELDS, "records_in"):
                totals[name] += block.get(name, 0.0) if did or name in COST_FIELDS else 0.0
            for doc_type, bucket in (block.get("by_doc_type") or {}).items():
                target = by_type.setdefault(doc_type, {name: 0.0 for name in FIELDS})
                for name in FIELDS:
                    target[name] += bucket.get(name, 0.0) if did or name in COST_FIELDS else 0.0
        merged["phases"][phase] = {
            **{k: round(v, 4) for k, v in totals.items()},
            "wall_s_sum": round(sum(walls), 4), "wall_s_longest": round(max(walls), 4),
            "by_doc_type": {t: {k: round(v, 4) for k, v in b.items()}
                            for t, b in sorted(by_type.items())}}

    merged["totals"] = {
        **{name: round(sum(merged["phases"][p][name] for p in PHASES), 4)
           for name in COST_FIELDS},
        "records_indexed": merged["phases"]["index"]["records_out"],
        "wall_s_sum": round(sum(e["totals"]["wall_s"] for e in entries), 4),
        "wall_s_longest": round(max(e["totals"]["wall_s"] for e in entries), 4)}

    # **Notes are not summed.** The grid holds work done, and work adds. Notes hold the state of
    # the world — how many games are in scope, how large the index is — and every shard observes the
    # same one, so summing them multiplies it by the shard count.
    #
    # The max rather than the first, because the readings are taken at slightly different moments
    # while the index is still filling, and the largest is closest to the finished size. The one
    # exception is a note that is work — time no phase accounted for — which adds like the grid.
    merged["notes"] = {}
    for entry in entries:
        for key, value in (entry.get("notes") or {}).items():
            if key in WORK_NOTES:
                merged["notes"][key] = round(merged["notes"].get(key, 0.0) + value, 2)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                merged["notes"][key] = max(merged["notes"].get(key, value), value)
            else:
                merged["notes"].setdefault(key, value)
    return merged
