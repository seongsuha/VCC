"""Attach the Event–Player graph and its owned document index."""

from __future__ import annotations

from typing import Any

from evosearch.ingest import embed_text
from evosearch.representations.graph_es.oracle import schema
from evosearch.representations.graph_es.oracle.build import GraphESBuild


class GraphES(GraphESBuild):
    """A graph over canonical events and their participants."""

    def attach(self, build_ref: str, es_url: str | None = None, reader: Any = None) -> None:
        """Connect to a finished self-contained Graph build without ingesting."""
        from elasticsearch import Elasticsearch

        from evosearch import services
        from evosearch.representations.base import (
            DOCUMENT_FIELDS, attach_execution, pinned_seasons, read_entities, recorded_indices,
            require_fields, require_indices,
        )
        from evosearch.tools.base import Backend

        self.backend = None
        build, manifest = attach_execution(self, build_ref)
        if manifest.get("representation") != self.name:
            raise ValueError(f"{build_ref} is not a {self.name} build")
        if not isinstance(manifest.get("problems"), list):
            raise ValueError(f"{build_ref} has no build verification results")
        if manifest["problems"]:
            raise ValueError(f"{build_ref} records problems: {manifest['problems']}")
        if manifest.get("evidence_execution"):
            raise ValueError(f"{build_ref} names an evidence build, and graph_es indexes its own")
        if self.sport not in ("basketball", "soccer"):
            raise ValueError(f"graph_es supports basketball and soccer, not {self.sport!r}")
        embedding = manifest.get("embedding") or {}
        if (embedding.get("model"), embedding.get("dim"), embedding.get("skipped_types")) != (
                embed_text.MODEL, embed_text.DIM, ["player"]):
            raise ValueError(f"{build_ref} has an incompatible embedding policy")

        indices = recorded_indices(manifest, ("documents", "graph"))
        entities = read_entities(build)
        seasons = pinned_seasons(manifest)
        client = Elasticsearch(es_url or services.es_url(), request_timeout=60)
        require_indices(client, indices, build)
        require_fields(client, "documents", indices["documents"], DOCUMENT_FIELDS)
        require_fields(client, "graph", indices["graph"], schema.fields(self.sport))
        tool_tokens: dict[str, int] = {}
        model = embed_text.load_model()
        self.backend = Backend(
            client=client, indices=indices, entities=entities,
            embed_query=lambda text: list(model.get_query_embedding(text)),
            tool_tokens=tool_tokens, sport=self.sport, video_mode=self.video_mode, seasons=seasons,
            settings={"reader": reader if reader is not None else _default_reader(tool_tokens)},
        )

    def env_description(self) -> str:
        """Read the corpus description and fill its search-paging placeholder."""
        from evosearch.tools.search import SWEEP_LIMIT

        text = self.corpus_description("graph_es")
        if text.count("{paging}") != 1:
            raise ValueError("descriptions/graph_es.txt must hold the {paging} line exactly "
                             "once, where the search tools' paging note goes")
        return text.replace("{paging}", SWEEP_LIMIT)

    def toolset(self) -> list[Any]:
        """Return the document and Event–Player graph tools."""
        from evosearch.representations.graph_es.oracle.browse import BrowseGraphTool
        from evosearch.representations.graph_es.oracle.qa import EventQATool
        from evosearch.representations.graph_es.oracle.read import ReadEventTool
        from evosearch.representations.graph_es.oracle.search import SearchEventsTool
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(
            ["search_documents", "document_qa", "read_document", SearchEventsTool,
             EventQATool, ReadEventTool, BrowseGraphTool],
            self.backend, settings=getattr(self, "tool_settings", {}),
        )


def _default_reader(tokens: dict[str, int]) -> Any:
    """The configured reader. Raises when the reader service is not configured."""
    from evosearch.tools.reader import build_reader

    return build_reader(tokens=tokens)
