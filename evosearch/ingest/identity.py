"""Which build execution something is, and which indices are its own.

A *build* is a name a person or a run chose — `flat_es__smoke20`, `<run>__iter_004__all`. A *build
execution* is one run of it: building the same name again with the same configuration is a second
execution, with its own directory, its own manifest and its own indices, and the first is left
exactly as it was.

    builds/<build_id>/<build_exec_id>/    one execution: its manifest, entities, samples, slices

**What a run attaches to is an execution, never a name.** It is written as a reference,

    <build_id>/<build_exec_id>

which is also that execution's directory under `builds/`. A run holding a reference keeps
attaching to the same indices however many times its build is made again afterwards.

**An index belongs to exactly one execution.** Its id is a readable label followed by a hash of the
execution and the index's role, so no two executions can name the same index, and an execution
resumed after an interruption names the same ones again. Each index also records its owner in its
own mapping, so ownership can be checked from the cluster as well as from the manifest.

**What an execution was built from is fixed when it is created.** Its video mode, its corpus root
and that corpus's fingerprint, its sport, scope and namespace are written to `build_execution.json`
before any stage runs, and every later stage of it — a shard, the merge, a resume — is checked
against that record rather than against whatever its own arguments or the corpus configuration say
at the time.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = ["EXECUTION_FILE", "FIELDS", "Execution", "new_execution", "load_execution",
           "execution_in", "reference", "split_reference", "disagreements", "index_id",
           "owner_meta"]

#: What an execution was created with, in its own directory, written before any stage runs.
EXECUTION_FILE = "build_execution.json"

#: What says which build execution something belongs to, as opposed to what it measured. Every pass
#: of one execution — a shard, the deriving pass, the merge — records the same values.
FIELDS = ("build_id", "build_exec_id", "representation", "sport", "scope", "namespace",
          "video_mode", "corpus_root", "corpus_fingerprint", "evidence_execution")

#: How many hex characters of the hash an index id carries. Enough that two executions never share
#: one, short enough that the label stays the readable part.
INDEX_HASH_CHARS = 16


@dataclass(frozen=True)
class Execution:
    """One execution of a build, and everything it was pinned to when it was created."""

    build_id: str
    build_exec_id: str
    representation: str
    sport: str
    scope: str
    namespace: str
    video_mode: str
    corpus_root: str
    corpus_fingerprint: str
    created: str
    #: The finished build whose documents and clips this one reads instead of indexing its own,
    #: `<build_id>/<build_exec_id>`. Empty for an execution that builds its own evidence.
    evidence_execution: str = ""

    @property
    def reference(self) -> str:
        return reference(self.build_id, self.build_exec_id)

    def directory(self, build_root: Path) -> Path:
        return Path(build_root) / self.build_id / self.build_exec_id

    def require(self, **given: Any) -> None:
        """Raise unless every given field equals what this execution was created with."""
        conflicts = [f"{name}: this execution has {getattr(self, name)!r}, given {value!r}"
                     for name, value in given.items() if getattr(self, name) != value]
        if conflicts:
            raise ValueError(f"{self.reference} was created with a different configuration — "
                             + "; ".join(conflicts))


def reference(build_id: str, build_exec_id: str) -> str:
    """`<build_id>/<build_exec_id>`, the form a run attaches to."""
    return f"{build_id}/{build_exec_id}"


def split_reference(ref: str) -> tuple[str, str]:
    """A reference's build id and execution id. Raises on anything that is not exactly the two."""
    parts = str(ref).split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"{ref!r} is not a build execution reference <build_id>/<build_exec_id>")
    return parts[0], parts[1]


def new_execution(build_root: Path, build_id: str, *, representation: str, sport: str,
                  scope: str, namespace: str, video_mode: str, corpus_root: Path | str,
                  corpus_fingerprint: str, evidence_execution: str) -> Execution:
    """Create a new execution of `build_id` and record what it is pinned to. Returns it.

    The execution id is the UTC time and a random suffix, and its directory is created exclusively,
    so two executions can never share one. `evidence_execution` is empty for a build of its own
    evidence; checking a named one is the caller's, which knows what it must be a build of.
    """
    if "/" in build_id or not build_id:
        raise ValueError(f"{build_id!r} cannot be a build id")
    execution = Execution(
        build_id=build_id,
        build_exec_id=f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_{secrets.token_hex(4)}",
        representation=representation, sport=sport, scope=scope, namespace=namespace,
        video_mode=video_mode, corpus_root=str(corpus_root),
        corpus_fingerprint=corpus_fingerprint, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        evidence_execution=evidence_execution)
    directory = execution.directory(build_root)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / EXECUTION_FILE).write_text(json.dumps(asdict(execution), indent=1) + "\n")
    return execution


def load_execution(build_root: Path, ref: str) -> Execution:
    """The execution `ref` names. Raises if it was never created."""
    build_id, build_exec_id = split_reference(ref)
    return execution_in(Path(build_root) / build_id / build_exec_id)


def execution_in(directory: Path) -> Execution:
    """The execution whose directory this is. Raises if it is not one, or records another."""
    path = Path(directory) / EXECUTION_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{directory} is no build execution: {path} does not exist")
    execution = Execution(**json.loads(path.read_text()))
    if (execution.build_id, execution.build_exec_id) != (path.parent.parent.name, path.parent.name):
        raise ValueError(f"{path} records {execution.reference}, not "
                         f"{reference(path.parent.parent.name, path.parent.name)}")
    return execution


def disagreements(expected: Any, recorded: dict[str, Any], fields: tuple[str, ...],
                  who: str) -> list[str]:
    """Each of `fields` on which `who`'s record differs from `expected`."""
    return [f"{who} says {field}={recorded.get(field)!r} where the execution says "
            f"{getattr(expected, field)!r}" for field in fields
            if getattr(expected, field) != recorded.get(field)]


def index_id(label: str, build_id: str, build_exec_id: str, role: str) -> str:
    """The id of the index `role` of one execution: `<label>__<hash>`."""
    if not (label and build_id and build_exec_id and role):
        raise ValueError("an index id needs a label, a build, an execution and a role")
    digest = hashlib.sha256(f"{build_id}/{build_exec_id}\0{role}".encode()).hexdigest()
    return f"{label}__{digest[:INDEX_HASH_CHARS]}".lower()


def owner_meta(build_id: str, build_exec_id: str, role: str) -> dict[str, str]:
    """What an index records about its owner in its own mapping."""
    return {"build_id": build_id, "build_exec_id": build_exec_id, "role": role}
