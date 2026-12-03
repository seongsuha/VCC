"""The temporal hierarchy build recipe.

Written documents retain Flat's source, chunking and embedding behavior in a Hierarchy-owned index.
Canonical Segments and their unembedded ancestors occupy a second Hierarchy-owned index.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from evosearch.corpus import CorpusSpec
from evosearch.ingest import chunk, embed_text, sources
from evosearch.ingest.es import IndexSpec
from evosearch.ingest.records import Record
from evosearch.representations.base import DOCUMENT_FIELDS, EmbedPolicy, Representation
from evosearch.representations.hierarchy_es import schema, source, tree

#: The internal source type consumed only by the hierarchy derivation pass.
GAME_INPUT = source.GAME_INPUT

#: Every record type routed to the hierarchy-owned index.
HIERARCHY_TYPES = schema.NODE_TYPES

#: Hierarchy node types that carry no text and therefore receive no vector.
UPPER_TYPES = schema.UPPER_TYPES

#: Whole-source caption and compiled-membership accounting for a Default build.
DEFAULT_AUDIT_FILE = "hierarchy_default_source_audit.json"


class HierarchyESBuild(Representation):
    """Documents and a compiled temporal hierarchy in two owned indices."""

    name = "hierarchy_es"
    video_modes = ("oracle", "default")
    embed_policy = EmbedPolicy(model=embed_text.MODEL, dim=embed_text.DIM, skip=UPPER_TYPES)

    def indices(self) -> list[IndexSpec]:
        scope = source.inventory(self.corpus) if self.corpus is not None else None
        return [
            IndexSpec(self.index("documents"), dim=embed_text.DIM, fields=DOCUMENT_FIELDS),
            IndexSpec(self.index("hierarchy"), dim=embed_text.DIM,
                      fields=schema.fields(scope)),
        ]

    def doc_types(self) -> list[str]:
        scope = source.inventory(self.corpus) if self.corpus is not None else None
        documents = [kind for kind in sources.DOCUMENT_TYPES
                     if scope is None or kind in scope.document_types]
        return [*documents, *schema.doc_types(scope)]

    def index_for(self, record: Record) -> str:
        if record.doc_type in sources.DOCUMENT_TYPES:
            return self.index("documents")
        if record.doc_type in HIERARCHY_TYPES:
            return self.index("hierarchy")
        raise ValueError(f"{record.doc_id}: unknown hierarchy_es record type {record.doc_type!r}")

    def sources(self, corpus: CorpusSpec) -> Iterator[Record]:
        """Yield Flat-equivalent document chunks and one internal input per game."""
        plans = source.schedule(corpus)
        yield from chunk.sentences(
            sources.iter_records(corpus, sources.DOCUMENT_TYPES),
            window=chunk.DEFAULT_WINDOW,
        )
        yield from source.game_inputs(corpus, plans)

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        """Pass documents through and compile the temporal hierarchy."""
        plans: list[source.GamePlan] = []
        integrity: tree.Integrity | None = None
        video_mode: str | None = None
        audit: _DefaultAudit | None = None
        for record in records:
            if record.doc_type in sources.DOCUMENT_TYPES:
                yield record
                continue
            if record.doc_type != GAME_INPUT:
                raise ValueError(f"derive received unsupported record type {record.doc_type!r}")
            plan = record.meta["plan"]
            if not isinstance(plan, source.GamePlan):
                raise TypeError(f"{record.doc_id}: plan is not a GamePlan")
            plans.append(plan)
            if integrity is None:
                integrity = tree.Integrity(plan.sport)
                video_mode = plan.video_mode
                if video_mode == "default":
                    audit = _DefaultAudit(plan.sport)
            if plan.sport != integrity.sport:
                raise ValueError("a hierarchy cannot contain more than one sport")
            if plan.video_mode != video_mode:
                raise ValueError("a hierarchy cannot contain more than one video mode")
            nodes = tree.game_nodes(plan, record.meta["periods"], record.meta["entries"])
            if audit is not None:
                nodes = audit.game(record, nodes)
            for node in nodes:
                integrity.add(node)
                yield node
        if integrity is None:
            raise ValueError("derive received no game inputs")
        for node in tree.group_nodes(integrity.sport, plans):
            integrity.add(node)
            yield node
        integrity.validate()
        if audit is not None and self.build_dir is not None:
            audit.write(self.build_dir)

    def verify_build(self, out: Path) -> list[str]:
        """Require and retain Default source accounting across fresh index shards."""
        if self.video_mode != "default":
            return []
        if not (out / DEFAULT_AUDIT_FILE).is_file():
            return ["the Default Hierarchy source audit is missing"]
        if DEFAULT_AUDIT_FILE not in self.artifacts:
            self.artifacts.append(DEFAULT_AUDIT_FILE)
        return []

    def embed(self, records: Iterable[Record]) -> Iterator[Record]:
        """Embed document chunks and canonical Segment text with BGE-M3."""
        yield from embed_text.bge_m3(records, batch=256)


class _DefaultAudit:
    """Accumulate Default source counts while consuming each game's compiled nodes once."""

    def __init__(self, sport: str) -> None:
        self.counts = {
            "sport": sport, "video_mode": "default", "games": 0,
            "source_windows": 0, "source_captioned": 0, "failed_windows": 0,
            "segments": 0, "empty_segments": 0, "caption_memberships": 0,
            "overlap_memberships": 0, "longest_segment_chars": 0, "unavailable": {},
        }

    def game(self, record: Record, nodes: Iterable[Record]) -> Iterator[Record]:
        """Yield game nodes while checking complete source-caption membership."""
        entries = record.meta["entries"]
        expected = {entry.clip_id for entry in entries}
        input_audit = record.meta["source_audit"]
        windows = input_audit["source_windows"]
        captioned = input_audit["source_captioned"]
        unavailable = input_audit["unavailable"]
        if windows != captioned + len(unavailable) or captioned != len(expected):
            raise ValueError(f"{record.game_id}: source audit disagrees with caption inputs")

        assigned: set[str] = set()
        memberships = segments_count = empty = longest = 0
        for node in nodes:
            if node.doc_type == "segment":
                ids = [block["clip_id"] for block in node.meta["caption_blocks"]]
                if node.meta["n_captions"] != len(ids) or len(set(ids)) != len(ids):
                    raise ValueError(f"{node.doc_id}: caption count or block identities disagree")
                assigned.update(ids)
                memberships += len(ids)
                segments_count += 1
                empty += not ids
                longest = max(longest, len(node.text))
            yield node
        if assigned != expected:
            raise ValueError(f"{record.game_id}: compiled caption coverage differs from its input")

        self.counts["games"] += 1
        self.counts["source_windows"] += windows
        self.counts["source_captioned"] += captioned
        self.counts["failed_windows"] += len(unavailable)
        self.counts["segments"] += segments_count
        self.counts["empty_segments"] += empty
        self.counts["caption_memberships"] += memberships
        self.counts["overlap_memberships"] += memberships - captioned
        self.counts["longest_segment_chars"] = max(self.counts["longest_segment_chars"], longest)
        if unavailable:
            self.counts["unavailable"][record.game_id] = unavailable

    def write(self, out: Path) -> None:
        """Write complete source accounting after successful tree derivation."""
        (out / DEFAULT_AUDIT_FILE).write_text(json.dumps(self.counts, indent=2) + "\n")
