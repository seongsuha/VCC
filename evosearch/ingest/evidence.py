"""A structure's evidence: the finished build it searches and reads instead of indexing its own.

A structure organizes the corpus without holding it. Its own build indexes only the structure; the
documents and clips an agent reaches through it are those of one finished build of another
representation, named when the structure's execution is created. That build must have been made
from the same corpus, in the same video mode, over the same sport and scope, and must have finished
without problems — otherwise the structure would point at evidence that is not the evidence it was
built for. The check is made when the execution is created, again by every step that builds it, and
again when it is attached.

Two structures share this module rather than importing each other, which no representation may do.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evosearch.ingest import identity
from evosearch.ingest.manifest import MANIFEST_FILE

__all__ = ["PINNED", "check_evidence", "require_evidence", "evidence_backend",
           "with_evidence_cost"]

#: What a structure's execution and its evidence build must agree on.
PINNED = ("sport", "scope", "video_mode", "corpus_root", "corpus_fingerprint")


def check_evidence(reference: str, representation: str, pins: dict[str, str],
                   build_root: Path) -> Path:
    """The directory of the evidence build `reference`. Raises unless it is a finished build of
    `representation`, recorded no problems, and equals `pins` on every field of `PINNED`."""
    missing = [name for name in PINNED if name not in pins]
    if missing:
        raise ValueError(f"checking an evidence build needs every pinned field; missing {missing}")
    build_id, build_exec_id = identity.split_reference(reference)
    directory = Path(build_root) / build_id / build_exec_id
    path = directory / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"the evidence build {reference} has not finished: {path} does not "
                                f"exist")
    recorded = json.loads(path.read_text())
    if recorded["representation"] != representation:
        raise ValueError(f"the evidence build {reference} is a {recorded['representation']} build, "
                         f"not {representation}")
    differ = [f"{name}: the evidence build has {recorded.get(name)!r}, this build {pins[name]!r}"
              for name in PINNED if recorded.get(name) != pins[name]]
    if differ:
        raise ValueError(f"the evidence build {reference} was made from something else: "
                         + "; ".join(differ))
    if "problems" not in recorded:
        raise ValueError(f"the evidence build {reference} records no list of problems, so it was not "
                         f"verified")
    if recorded["problems"]:
        raise ValueError(f"the evidence build {reference} recorded problems: {recorded['problems']}")
    return directory


def require_evidence(execution: Any, representation: str, build_root: Path) -> Path:
    """The directory of the evidence build `execution` names. Raises when it names none, and as
    `check_evidence` does."""
    if not execution.evidence_execution:
        raise ValueError(f"{execution.reference} names no evidence build. A build of "
                         f"{representation} to read from is named when the execution is created, "
                         f"with --evidence <build_id>/<build_exec_id>")
    return check_evidence(execution.evidence_execution, representation,
                          {name: getattr(execution, name) for name in PINNED}, build_root)


def with_evidence_cost(out: Path, reference: str, own_wall_s: float) -> dict[str, float]:
    """The cost fields of the build at `out`, which reads the evidence build `reference`: that
    build's `build_wall_s`, this build's own, and their sum as `build_wall_s`. Copies the evidence
    build's phases into this build's metrics as `evidence_phases`.

    Raises when the evidence build is not under the same build root, or its cost or either build's
    metrics are not on record, since half a system's cost is not its cost.
    """
    from evosearch.ingest.manifest import build_wall_s
    from evosearch.ingest.meter import METRICS_FILE

    build_id, build_exec_id = identity.split_reference(reference)
    evidence_out = Path(out).parent.parent / build_id / build_exec_id
    if not (evidence_out / MANIFEST_FILE).is_file():
        raise FileNotFoundError(f"the evidence build {reference} is not at {evidence_out}, under "
                                f"the build root this build is in")
    evidence_wall_s = build_wall_s(evidence_out)
    if evidence_wall_s is None:
        raise ValueError(f"the evidence build {reference} has no recorded build time, so this "
                         f"build's cost cannot be stated; stamp that build first")
    for directory in (Path(out), evidence_out):
        if not (directory / METRICS_FILE).is_file():
            raise FileNotFoundError(f"no {METRICS_FILE} in {directory}, so the phases of a build "
                                    f"reading another's evidence cannot be recorded")
    metrics = json.loads((Path(out) / METRICS_FILE).read_text())
    metrics["evidence_execution"] = reference
    metrics["evidence_phases"] = json.loads((evidence_out / METRICS_FILE).read_text())["phases"]
    (Path(out) / METRICS_FILE).write_text(json.dumps(metrics, indent=1) + "\n")
    return {"evidence_build_wall_s": evidence_wall_s, "structure_build_wall_s": own_wall_s,
            "build_wall_s": round(own_wall_s + evidence_wall_s, 1)}


def evidence_backend(reference: str, *, structure: dict[str, str], structure_build: Path,
                     build_root: Path, es_url: str | None, reader: Any) -> Any:
    """The tools' backend for a structure: the evidence build's documents and video indices, its
    entities, clip coverage, seasons and query embedder, and the structure's own indices beside them.

    `structure` maps each structure role to its index, and `structure_build` is the structure's own
    finished build. Raises when an index is missing or empty, and when the video index lacks a field
    the tools read.
    """
    from elasticsearch import Elasticsearch

    from evosearch import services
    from evosearch.ingest import embed_text
    from evosearch.ingest.video_sources import load_coverage
    from evosearch.representations.base import (VIDEO_FIELDS, pinned_seasons, read_entities,
                                                recorded_indices, require_fields,
                                                require_indices)
    from evosearch.tools.base import Backend

    build_id, build_exec_id = identity.split_reference(reference)
    directory = Path(build_root) / build_id / build_exec_id
    manifest = json.loads((directory / MANIFEST_FILE).read_text())
    client = Elasticsearch(es_url or services.es_url(), request_timeout=60)

    evidence = recorded_indices(manifest, ("documents", "video"))
    require_indices(client, evidence, directory)
    require_fields(client, "video", evidence["video"], VIDEO_FIELDS)
    require_indices(client, structure, Path(structure_build))

    # One counter, shared by the backend and the reader it hands the tools, so it has to exist
    # before either of them.
    tool_tokens: dict[str, int] = {}
    model = embed_text.load_model()
    return Backend(
        client=client, indices={**evidence, **structure}, entities=read_entities(directory),
        embed_query=lambda text: list(model.get_query_embedding(text)),
        tool_tokens=tool_tokens, coverage=load_coverage(directory),
        sport=manifest["sport"], video_mode=manifest["video_mode"],
        seasons=pinned_seasons(manifest),
        settings={"reader": reader or _default_reader(tool_tokens)})


def _default_reader(tokens: dict[str, int]) -> Any:
    """The reading tools' model, wired to the backend's counter. Raises when the reader service is
    not configured."""
    from evosearch.tools.reader import build_reader

    return build_reader(tokens=tokens)
