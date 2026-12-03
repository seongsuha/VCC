"""The owned document and Event–Player graph build recipe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from evosearch.corpus import CorpusSpec
from evosearch.ingest import embed_text, sources
from evosearch.ingest.es import IndexSpec
from evosearch.ingest.records import Record
from evosearch.representations.base import DOCUMENT_FIELDS, EmbedPolicy, Representation
from evosearch.representations.graph_es.oracle import graph, players, schema, source
from evosearch.representations.graph_es.oracle.soccer_relations import SoccerRelations


class GraphESBuild(Representation):
    """Documents and an Event–Player graph in two owned indices."""

    name = "graph_es"
    video_modes = ("oracle",)
    embed_policy = EmbedPolicy(model=embed_text.MODEL, dim=embed_text.DIM,
                               skip=frozenset({"player"}))

    def indices(self) -> list[IndexSpec]:
        return [
            IndexSpec(self.index("documents"), dim=embed_text.DIM, fields=DOCUMENT_FIELDS),
            IndexSpec(self.index("graph"), dim=embed_text.DIM, fields=schema.fields(self.sport)),
        ]

    def doc_types(self) -> list[str]:
        available = source.inventory(self.corpus) if self.corpus is not None else None
        documents = [kind for kind in sources.DOCUMENT_TYPES
                     if available is None or kind in available.document_types]
        return [*documents, *schema.NODE_TYPES]

    def index_for(self, record: Record) -> str:
        if record.doc_type in sources.DOCUMENT_TYPES:
            return self.index("documents")
        if record.doc_type in schema.NODE_TYPES:
            return self.index("graph")
        raise ValueError(f"{record.doc_id}: unknown graph_es record type {record.doc_type!r}")

    def sources(self, corpus: CorpusSpec) -> Iterator[Record]:
        """Yield document chunks and inputs for the game-scoped graph."""
        if corpus.sport not in ("basketball", "soccer") or corpus.video_mode != "oracle":
            raise ValueError("graph_es supports basketball and soccer in oracle video mode")
        if corpus.sport == "soccer" and not source.inventory(corpus).has_video:
            raise ValueError("graph_es requires video evidence in the selected Soccer scope")
        yield from source.records(corpus)

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        """Pass documents through and construct each game's graph."""
        player_inputs: list[Record] = []
        names: dict[tuple[str, str], str] | players.SoccerPlayers | None = None
        grammar: SoccerRelations | None = None
        sport: str | None = None
        source_counts = {"games": 0, "events": 0, "occurrences": 0, "duplicates": 0,
                         "placeholders": []}
        for record in records:
            if record.doc_type in sources.DOCUMENT_TYPES:
                yield record
            elif record.doc_type == source.PLAYER_INPUT:
                if names is not None:
                    raise ValueError("player inputs must precede game inputs")
                player_inputs.append(record)
            elif record.doc_type == source.GAME_INPUT:
                if names is None:
                    sport = record.sport
                    if sport == "soccer":
                        names = players.SoccerPlayers(player_inputs)
                        grammar = SoccerRelations(names)
                    else:
                        names = players.lookup(player_inputs)
                    player_inputs.clear()
                if record.sport != sport:
                    raise ValueError("graph game inputs cannot mix sports")
                if sport == "soccer":
                    audit = record.meta["source_audit"]
                    counts = source_counts
                    self.notes["soccer_source"] = counts
                    counts["games"] += 1
                    for key in ("events", "occurrences", "duplicates"):
                        counts[key] += audit[key]
                    counts["placeholders"].extend(
                        {"game_id": record.game_id, "window_id": window_id}
                        for window_id in audit["placeholder_windows"])
                yield from graph.game_nodes(record, names, soccer_grammar=grammar)
            else:
                raise ValueError(f"derive received unsupported record type {record.doc_type!r}")
        if sport == "soccer" and self.build_dir is not None:
            (self.build_dir / "soccer_source_audit.json").write_text(
                json.dumps(source_counts, indent=2) + "\n")

    def verify_build(self, out: Path) -> list[str]:
        """Require and retain the whole-corpus Soccer source audit across index shards."""
        if self.sport != "soccer":
            return []
        name = "soccer_source_audit.json"
        if not (out / name).is_file():
            return ["the Soccer Graph source audit is missing"]
        if name not in self.artifacts:
            self.artifacts.append(name)
        return []

    def embed(self, records: Iterable[Record]) -> Iterator[Record]:
        """Embed document chunks and Event captions with BGE-M3."""
        yield from embed_text.bge_m3(records, batch=256)
