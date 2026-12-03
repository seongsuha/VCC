"""Canonical rule-based derivation and owned Default Event–Player indices."""

from __future__ import annotations

from itertools import chain
from pathlib import Path
from typing import Iterable, Iterator

from evosearch.corpus import SOCCER_LEAGUES, CorpusSpec
from evosearch.ingest import embed_text, sources
from evosearch.ingest.es import IndexSpec
from evosearch.ingest.records import Record
from evosearch.representations.base import DOCUMENT_FIELDS, EmbedPolicy, Representation
from . import audit, graph, parser, schema, source
from .dedup import canonicalize_game
from .events import GameInput
from .players import Players
from .soccer_players import SoccerPlayers
from . import soccer_parser


class GraphDefaultESBuild(Representation):
    """Derive atomic Events once, then embed and index their persisted records."""

    name = "graph_es"
    video_modes = ("default",)
    build_calls_model = False
    embed_policy = EmbedPolicy(model=embed_text.MODEL, dim=embed_text.DIM,
                               skip=frozenset({"player"}))

    def indices(self) -> list[IndexSpec]:
        return [IndexSpec(self.index("documents"), dim=embed_text.DIM, fields=DOCUMENT_FIELDS),
                IndexSpec(self.index("graph"), dim=embed_text.DIM, fields=schema.fields(self.sport))]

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
        raise ValueError(f"{record.doc_id}: unknown graph_es type {record.doc_type!r}")

    def sources(self, corpus: CorpusSpec) -> Iterator[Record]:
        yield from source.records(corpus)

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        """Parse, canonicalize, verify and persist each game exactly once."""
        if self.build_dir is None:
            raise ValueError("Default Graph derivation requires a build execution directory")
        contract = audit.contract_for(self.sport)
        with audit.Audit(self.build_dir, contract) as evidence:
            player_inputs = []
            incoming = iter(records)
            first_game = None
            for record in incoming:
                if record.doc_type in sources.DOCUMENT_TYPES:
                    evidence.document(record)
                    yield record
                elif record.doc_type == source.PLAYER_INPUT:
                    player_inputs.append(record)
                elif record.doc_type == source.GAME_INPUT:
                    first_game = record
                    break
                else:
                    raise ValueError(f"unsupported Default Graph input type {record.doc_type!r}")
            players = SoccerPlayers(player_inputs) if self.sport == "soccer" else Players(player_inputs)
            del player_inputs
            games = _games(chain(() if first_game is None else (first_game,), incoming), sport=self.sport)
            for game in games:
                extracted = (soccer_parser.parse_game(game, players) if self.sport == "soccer"
                             else parser.parse_game(game, players))
                canonical = canonicalize_game(extracted)
                nodes = graph.game_nodes(canonical)
                topology = graph.node_counts(nodes)
                evidence.game(extracted, canonical, topology)
                yield from nodes
            evidence.finish()

    def embed(self, records: Iterable[Record]) -> Iterator[Record]:
        """Embed unchanged document and compiled Event text with BGE-M3."""
        yield from embed_text.bge_m3(records, batch=256)

    def verify_build(self, out: Path) -> list[str]:
        """Verify and retain private transformation artifacts without repeating derivation."""
        problems = audit.verify(out)
        if not problems and audit.SUMMARY not in self.artifacts:
            self.artifacts.append(audit.SUMMARY)
        return problems


def _games(records: Iterable[Record], *, sport: str) -> Iterator[GameInput]:
    seen = set()
    for record in records:
        if record.doc_type != source.GAME_INPUT:
            raise ValueError("only game inputs may follow the first Default Graph game")
        value = record.meta.get("input")
        if (not isinstance(value, GameInput) or record.sport != sport or value.sport != sport
                or record.game_id != value.game_id or record.season != value.season
                or (sport == "soccer" and value.league not in SOCCER_LEAGUES)
                or value.game_id in seen):
            raise ValueError(f"{record.doc_id}: inconsistent or repeated Default Graph game input")
        seen.add(value.game_id)
        yield value
