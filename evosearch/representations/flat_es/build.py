"""flat_es — every document and every clip, indexed as itself. The recipe.

The plainest thing you can do with the corpus: read each file, cut it into pieces, embed the
pieces, put them in Elasticsearch. Nothing is derived, summarised or restructured. That is what
makes it the baseline the other representations are measured against.

Read this file top to bottom and you know what is in the index.

Two indices, because they hold different kinds of record:

    documents    recaps and stat sheets, cut into pieces, 1024 numbers each
    video        one per clip, its text,                  1024 numbers each

A clip's text is whatever the corpus's video mode makes it — recorded event captions in an Oracle
corpus, one generated caption in a Default one — and the recipe is the same either way. The mode
reaches this file only through the corpus it is handed.

How a worker reaches the finished index is the other half, in representation.py.
"""

from __future__ import annotations

from typing import Iterable, Iterator

from evosearch.corpus import CorpusSpec
from evosearch.ingest import chunk, embed_text, sources
from evosearch.ingest.es import IndexSpec
from evosearch.ingest.records import Record
from evosearch.ingest.video_sources import VideoCoverage
from evosearch.representations.base import (DOCUMENT_FIELDS, VIDEO_FIELDS, EmbedPolicy,
                                            Representation)

DOC_TYPES = ["espn_report", "game_stat_player", "game_stat_team",
             "season_stat_player", "season_stat_team"]

WINDOW = 3          # sentences of context kept either side of each piece

# This representation stores what the source carries and adds nothing, so it declares the corpus's
# own fields unchanged. Only declared fields are mapped, and each is checked to be populated after
# the write, so nothing can creep in unnoticed.


class FlatESBuild(Representation):
    name = "flat_es"
    embed_policy = EmbedPolicy(model="BAAI/bge-m3", dim=1024)
    video_modes = ("oracle", "default")

    # ── what it declares ──────────────────────────────────────────────────────

    def indices(self) -> list[IndexSpec]:
        return [
            IndexSpec(self.index("documents"), dim=embed_text.DIM, fields=DOCUMENT_FIELDS),
            IndexSpec(self.index("video"), dim=embed_text.DIM, fields=VIDEO_FIELDS),
        ]

    def doc_types(self) -> list[str]:
        return DOC_TYPES + [sources.VIDEO_TYPE]

    def index_for(self, record: Record) -> str:
        return (self.index("video") if record.doc_type == sources.VIDEO_TYPE
                else self.index("documents"))

    # ── what it does ──────────────────────────────────────────────────────────

    def sources(self, corpus: CorpusSpec) -> Iterator[Record]:
        """Everything the corpus holds: the five document types, and one record per clip."""
        yield from chunk.sentences(sources.iter_records(corpus, DOC_TYPES), window=WINDOW)
        self.coverage = VideoCoverage(video_mode=corpus.video_mode)
        yield from sources.iter_records(corpus, [sources.VIDEO_TYPE], coverage=self.coverage)

    # derive() is not overridden — flat_es indexes what it reads, and that is the point of it

    def embed(self, records: Iterable[Record]) -> Iterator[Record]:
        """Documents and clips alike go through BGE-M3: a clip is more text."""
        yield from embed_text.bge_m3(records, batch=256)
