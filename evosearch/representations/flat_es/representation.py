"""flat_es — reaching the finished index.

The query half of the representation, kept apart from the recipe so `build.py` stays a thing you
can read top to bottom. `attach()` connects a worker to an existing build in seconds and never
ingests; `toolset()` hands the agent what it can call.
"""

from __future__ import annotations

from typing import Any

from evosearch.ingest import embed_text
from evosearch.representations.flat_es.build import FlatESBuild
from evosearch.tools import search


class FlatES(FlatESBuild):
    """The whole representation: the recipe from build.py, plus the way in."""

    # ── query side ────────────────────────────────────────────────────────────

    def attach(self, build_ref: str, es_url: str | None = None, reader: Any = None) -> None:
        """Connect to a finished build execution. Read-only, seconds, and never ingests.

        `build_ref` is `<build_id>/<build_exec_id>`. Fails loudly on anything incomplete. A run that
        starts against a half-built index produces plausible numbers for hours before anything looks
        wrong, which is the most expensive way for a setup mistake to announce itself.
        """
        from elasticsearch import Elasticsearch

        from evosearch import services
        from evosearch.ingest.video_sources import load_coverage
        from evosearch.representations.base import (VIDEO_FIELDS, attach_execution,
                                                    pinned_seasons, read_entities,
                                                    recorded_indices, require_fields,
                                                    require_indices)
        from evosearch.tools.base import Backend

        build, manifest = attach_execution(self, build_ref)
        entities = read_entities(build)          # raises rather than resolving nothing in silence
        coverage = load_coverage(build)
        client = Elasticsearch(es_url or services.es_url(), request_timeout=60)

        indices = recorded_indices(manifest, ("documents", "video"))
        require_indices(client, indices, build)
        require_fields(client, "video", indices["video"], VIDEO_FIELDS)

        # One counter, shared by the backend and the reader it hands the tools, so it has to exist
        # before either of them.
        tool_tokens: dict[str, int] = {}
        self.backend = Backend(
            client=client, indices=indices, entities=entities,
            embed_query=self._query_embedder(),
            tool_tokens=tool_tokens, coverage=coverage, sport=self.sport,
            video_mode=self.video_mode,
            seasons=pinned_seasons(manifest),
            settings={"reader": reader or _default_reader(tool_tokens)})

    def _query_embedder(self):
        """Turn the agent's query into a vector, using the model that built the index.

        Query and index must come from one model or the numbers are not comparable at all: two
        embedders put the same sentence in two different spaces, and nothing downstream can tell.
        """
        model = embed_text.load_model()
        return lambda text: list(model.get_query_embedding(text))

    def toolset(self) -> list[Any]:
        """What the agent can call against this corpus."""
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(
            ["search_documents", "document_qa", "read_document",
             "search_videos", "video_qa", "read_video"],
            self.backend, settings=getattr(self, "tool_settings", {}))

    def env_description(self) -> str:
        """What is in the corpus, source by source, and what each source cannot tell you — read from
        the corpus itself (`descriptions/flat_es.txt`), so it is always about the corpus this build
        was made on. Its `{paging}` line is the search tools' paging note, filled in here because it
        is about the tools rather than the corpus. Raises when the corpus has no description, or one
        without that line.
        """
        text = self.corpus_description("flat_es")
        if text.count("{paging}") != 1:
            raise ValueError("descriptions/flat_es.txt must hold the {paging} line exactly once, "
                             "where the search tools' paging note goes")
        return text.replace("{paging}", search.SWEEP_LIMIT)


def _default_reader(tokens: dict[str, int] | None = None) -> Any:
    """The reading tools' model, unless the caller supplied one.

    Defaulted here rather than passed down from the evaluator, because passing it down would take a
    new argument on the agent's constructor — and a candidate that writes its own `__init__` with
    the arguments it knows about would then fail to construct.

    `tokens` is the backend's counter, so what the reading tools spend is visible beside what the
    agent spends. **A reader passed in by a caller is not wired to it**, and that is deliberate: a
    candidate may hand over anything of the same shape, and a count that silently stopped rising
    would be worse than one that is plainly absent.

    Raises when the reader service is not configured.
    """
    from evosearch.tools.reader import build_reader

    return build_reader(tokens=tokens)
