"""Write records into Elasticsearch, and read back enough to prove it worked.

This module is deliberately ignorant of what it is storing. Documents and video clips differ in
their vector size and in which fields they carry, but creating an index, bulk-writing and counting
are identical for both — so the *representation* declares an `IndexSpec` and this module just does
what the spec says. That is also what makes declare-then-verify free: only declared fields are
mapped, and after a write the build checks that each one actually appears.

The stored shape is three things:

    content     the text that was embedded
    embedding   the vector
    metadata.*  the fields worth filtering or displaying on

Notably absent is a framework's own serialised copy of each document — `_node_content` and the like,
which some indexing libraries write into every document's metadata so they can rebuild their objects
later. In an index built that way the blob can be the majority of everything stored. Owning
the schema means search reads these three directly and stores nothing it does not read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

from evosearch.ingest.records import Record

__all__ = ["IndexSpec", "mapping", "write", "count", "ListWriter", "FieldType",
           "IndexOwnedElsewhere"]


class FieldType:
    """The field kinds a representation can declare. Named so a spec reads as prose."""

    TEXT = "text"           # analysed, with a .keyword subfield for exact filters
    KEYWORD = "keyword"     # exact match only
    DATE = "date"
    INT = "integer"
    FLOAT = "float"
    BOOL = "boolean"
    RAW = "object"          # stored, not queried — e.g. a blob of event JSON


@dataclass(frozen=True)
class IndexSpec:
    """What one index is called, how wide its vectors are, and what it holds.

    `fields` maps a metadata field name to a `FieldType`. Anything a record carries that is not
    declared here is dropped at write time rather than silently creating a mapping, so the index
    can never quietly grow a field nobody meant.
    """

    name: str
    dim: int
    fields: dict[str, str] = field(default_factory=dict)
    similarity: str = "cosine"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("IndexSpec.name must be set")
        if self.dim <= 0:
            raise ValueError(f"{self.name}: dim must be positive, got {self.dim}")
        unknown = {t for t in self.fields.values()
                   if t not in vars(FieldType).values()}
        if unknown:
            raise ValueError(f"{self.name}: unknown field type(s) {sorted(unknown)}")


class IndexOwnedElsewhere(RuntimeError):
    """An index of this name already exists and records a different owner, or none."""


def mapping(spec: IndexSpec, owner: dict[str, str]) -> dict[str, Any]:
    """An IndexSpec as an Elasticsearch mapping, recording which build execution owns it."""
    properties: dict[str, Any] = {}
    for name, kind in sorted(spec.fields.items()):
        if kind == FieldType.TEXT:
            properties[name] = {"type": "text",
                                "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}}
        elif kind == FieldType.RAW:
            properties[name] = {"type": "object", "enabled": False}
        else:
            properties[name] = {"type": kind}

    return {
        "mappings": {
            "_meta": dict(owner),
            "properties": {
                "content": {"type": "text"},
                "embedding": {
                    "type": "dense_vector",
                    "dims": spec.dim,
                    "index": True,
                    "similarity": spec.similarity,
                },
                "metadata": {"properties": properties},
            }
        }
    }


def to_document(record: Record, spec: IndexSpec) -> dict[str, Any]:
    """One record as the document that will be stored. Undeclared metadata is dropped.

    A record's core fields — its type, sport, season and game — are metadata too, even though they
    live on the record rather than in its `meta` dict. An index that declares `game_id` means the
    game the record belongs to, and it would be strange to have to copy it into `meta` by hand at
    every reader just to make it filterable.
    """
    fields = {"doc_type": record.doc_type, "sport": record.sport,
              "season": record.season, "game_id": record.game_id,
              **record.meta}
    return {
        "content": record.text,
        "embedding": record.vector,
        "metadata": {k: v for k, v in fields.items() if k in spec.fields and v is not None},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Writers
# ─────────────────────────────────────────────────────────────────────────────

class ListWriter:
    """A writer that keeps documents in memory instead of sending them anywhere.

    This is what makes a build testable with no cluster running: a test runs the real recipe and
    then reads what would have been indexed. It refuses an index owned by someone else exactly as
    the real writer does.
    """

    def __init__(self) -> None:
        self.indices: dict[str, IndexSpec] = {}
        self.owners: dict[str, dict[str, str]] = {}
        self.documents: dict[str, list[dict]] = {}
        self.ids: dict[str, list[str]] = {}

    def create(self, spec: IndexSpec, owner: dict[str, str]) -> None:
        if spec.name in self.owners and self.owners[spec.name] != owner:
            raise IndexOwnedElsewhere(f"{spec.name} is owned by {self.owners[spec.name]}")
        self.indices[spec.name] = spec
        self.owners[spec.name] = dict(owner)
        self.documents.setdefault(spec.name, [])

    def bulk(self, spec: IndexSpec, docs: list[dict]) -> None:
        # mirrors the real writer, which lifts _id out of the body
        self.documents.setdefault(spec.name, []).extend(
            [{k: v for k, v in d.items() if k != "_id"} for d in docs])
        self.ids.setdefault(spec.name, []).extend([d.get("_id") for d in docs])

    def count(self, name: str) -> int:
        return len(self.documents.get(name, []))


class ElasticsearchWriter:
    """The real thing. Kept thin so `write` below reads the same either way."""

    #: How long one request may take, and how many times a timed-out one is tried again.
    #:
    #: **A timeout is retried; nothing else is added.** The client would otherwise raise on the first
    #: one, which ends a build that may be half an hour in — a single slow request on a loaded
    #: cluster costing the whole thing. The client's default of three retries bounds the worst case
    #: at a few minutes, which is the same scale as the ordinary spread between two candidates'
    #: builds.
    #:
    #: Retrying is safe because a document's id is derived from the corpus — a game, an entity, a
    #: clip — so a request that arrived and then timed out is overwritten rather than duplicated.
    #:
    #: Deliberately not here: retries on 429, and a backoff measured in minutes. Either would hide a
    #: degraded cluster inside a build time the search selects on.
    REQUEST_TIMEOUT_S = 120

    def __init__(self, url: str, request_timeout: int = REQUEST_TIMEOUT_S) -> None:
        from elasticsearch import Elasticsearch

        self.url = url
        self.client = Elasticsearch(url, request_timeout=request_timeout,
                                    retry_on_timeout=True)

    def create(self, spec: IndexSpec, owner: dict[str, str]) -> None:
        """Create the index, or reuse it when it already exists and `owner` is its owner.

        Never deletes. An existing index that records another owner, or none, raises
        `IndexOwnedElsewhere`: whatever it holds belongs to something else.
        """
        if self.client.indices.exists(index=spec.name):
            recorded = self.client.indices.get_mapping(index=spec.name)[spec.name]["mappings"]
            if recorded.get("_meta") != owner:
                raise IndexOwnedElsewhere(f"{spec.name} is owned by {recorded.get('_meta')}")
            return
        self.client.indices.create(index=spec.name, **mapping(spec, owner))

    def bulk(self, spec: IndexSpec, docs: list[dict]) -> None:
        from elasticsearch.helpers import bulk

        # The record's own id becomes the document id, for two reasons: a search result has to
        # name something the agent can ask about again, and an Elasticsearch-generated id is
        # meaningless to video_qa; and rebuilding should overwrite rather than double.
        bulk(self.client, [{"_index": spec.name, "_id": d.pop("_id"), "_source": d}
                           for d in docs])

    def count(self, name: str) -> int:
        self.client.indices.refresh(index=name)
        return int(self.client.count(index=name)["count"])

    def stored_bytes(self, name: str) -> int:
        """How much disk this index occupies. Zero if it does not exist.

        Refreshed first. Elasticsearch reports the last committed segments, so a build that has just
        finished writing has most of its documents still in memory and reports a small fraction of
        its real size.
        """
        try:
            self.client.indices.refresh(index=name)
            stats = self.client.indices.stats(index=name, metric="store")
            return int(stats["_all"]["total"]["store"]["size_in_bytes"])
        except Exception:                                     # noqa: BLE001
            return 0


# ─────────────────────────────────────────────────────────────────────────────

class IndexWriter:
    """One open index, fed a record at a time and sent onward in batches.

    Records arrive as one stream and belong to different indices, so a build opens one of these
    per index and hands each record to the right one. Nothing is held beyond the current batch,
    which is what keeps memory flat whether the corpus is twenty games or thousands.
    """

    def __init__(self, spec: IndexSpec, writer: Any, owner: dict[str, str], batch: int = 2000,
                 unembedded: Iterable[str] = ()) -> None:
        self.spec, self.writer, self.batch = spec, writer, batch
        self.unembedded = frozenset(unembedded)
        self.written = 0
        self.doc_types: dict[str, int] = {}
        self.fields_seen: set[str] = set()
        self._pending: list[dict] = []
        writer.create(spec, owner)

    def add(self, record: Record) -> None:
        """Fails loudly on a record with no vector rather than indexing something unsearchable.
        A document stored with `embedding: None` is invisible to semantic search and nothing
        downstream can tell.

        `unembedded` names the record types for which that is the intended outcome — they are
        findable by keyword and not by meaning, which is a representation's decision to make and is
        declared through its embedding policy.
        """
        if record.vector is None and record.doc_type not in self.unembedded:
            raise ValueError(f"{self.spec.name}: record {record.doc_id} has no vector")
        if record.vector is not None and len(record.vector) != self.spec.dim:
            raise ValueError(f"{self.spec.name}: record {record.doc_id} has "
                             f"{len(record.vector)} dimensions, index declares {self.spec.dim}")
        document = to_document(record, self.spec)
        document["_id"] = record.doc_id
        self._pending.append(document)
        self.fields_seen.update(document["metadata"])
        self.doc_types[record.doc_type] = self.doc_types.get(record.doc_type, 0) + 1
        self.written += 1
        if len(self._pending) >= self.batch:
            self.flush()

    def flush(self) -> None:
        if self._pending:
            self.writer.bulk(self.spec, self._pending)
            self._pending = []

    def close(self) -> dict[str, Any]:
        """Send whatever is left and report what went in, for the manifest."""
        self.flush()
        return {"index": self.spec.name, "written": self.written, "doc_types": self.doc_types,
                "declared_fields": sorted(self.spec.fields),
                "fields_present": sorted(self.fields_seen),
                "fields_missing": sorted(set(self.spec.fields) - self.fields_seen)}


def stored_bytes(writer: Any, names: Iterable[str]) -> int:
    """Total disk across several indices, for whatever writer this is.

    **Not every representation has an index.** `raw_files` builds a directory and a shell tool, so
    if storage meant "bytes in Elasticsearch" it would score zero and read as free, which is false.
    This is the Elasticsearch half; the caller adds the on-disk half.
    """
    measure = getattr(writer, "stored_bytes", None)
    return sum(measure(name) for name in names) if measure else 0


def write(records: Iterable[Record], spec: IndexSpec, writer: Any, owner: dict[str, str],
          batch: int = 2000, unembedded: Iterable[str] = ()) -> dict[str, Any]:
    """Send a whole stream to one index. The single-index shorthand for `IndexWriter`."""
    sink = IndexWriter(spec, writer, owner, batch, unembedded)
    for record in records:
        sink.add(record)
    return sink.close()


def count(name: str, writer: Any) -> int:
    return writer.count(name)
