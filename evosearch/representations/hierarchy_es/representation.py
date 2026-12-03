"""Attach the temporal hierarchy and expose its document and Segment tools."""

from __future__ import annotations

from typing import Any

from evosearch.ingest import embed_text
from evosearch.representations.hierarchy_es import schema, source
from evosearch.representations.hierarchy_es.browse import BrowseHierarchyTool
from evosearch.representations.hierarchy_es.build import HierarchyESBuild
from evosearch.representations.hierarchy_es.qa import SegmentQATool
from evosearch.representations.hierarchy_es.read import ReadSegmentTool
from evosearch.representations.hierarchy_es.search import SearchSegmentsTool


class HierarchyES(HierarchyESBuild):
    """The temporal hierarchy build recipe and its attached query interface."""

    def attach(self, build_ref: str, es_url: str | None = None, reader: Any = None) -> None:
        """Connect to a finished self-contained Hierarchy build without ingesting."""
        from elasticsearch import Elasticsearch

        from evosearch import services
        from evosearch.representations.base import (
            DOCUMENT_FIELDS,
            attach_execution,
            pinned_seasons,
            read_entities,
            recorded_indices,
            require_fields,
            require_indices,
        )
        from evosearch.tools.base import Backend

        build, manifest = attach_execution(self, build_ref)
        if manifest.get("problems"):
            raise ValueError(f"{build_ref} records problems: {manifest['problems']}")
        if manifest.get("evidence_execution"):
            raise ValueError(
                f"{build_ref} names evidence build {manifest['evidence_execution']}, and "
                "hierarchy_es indexes its own documents and hierarchy"
            )

        entities = read_entities(build)
        seasons = pinned_seasons(manifest)
        scope = _scoped_inventory(manifest)
        client = Elasticsearch(es_url or services.es_url(), request_timeout=60)
        indices = recorded_indices(manifest, ("documents", "hierarchy"))
        require_indices(client, indices, build)
        require_fields(client, "documents", indices["documents"], DOCUMENT_FIELDS)
        require_fields(client, "hierarchy", indices["hierarchy"], schema.fields(scope))

        tool_tokens: dict[str, int] = {}
        self.backend = Backend(
            client=client,
            indices=indices,
            entities=entities,
            embed_query=self._query_embedder(),
            tool_tokens=tool_tokens,
            sport=self.sport,
            video_mode=self.video_mode,
            seasons=seasons,
            settings={
                "reader": reader if reader is not None else _default_reader(tool_tokens),
            },
        )

    def _query_embedder(self):
        """Return a query embedder in the same vector space as the stored records."""
        model = embed_text.load_model()
        return lambda text: list(model.get_query_embedding(text))

    def env_description(self) -> str:
        """Read the corpus description and fill its required search-paging placeholder."""
        from evosearch.tools.search import SWEEP_LIMIT

        text = self.corpus_description("hierarchy_es")
        if text.count("{paging}") != 1:
            raise ValueError("descriptions/hierarchy_es.txt must hold the {paging} line exactly "
                             "once, where the search tools' paging note goes")
        return text.replace("{paging}", SWEEP_LIMIT)

    def toolset(self) -> list[Any]:
        """Return the three document tools followed by the four Hierarchy tools."""
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(
            [
                "search_documents",
                "document_qa",
                "read_document",
                SearchSegmentsTool,
                SegmentQATool,
                ReadSegmentTool,
                BrowseHierarchyTool,
            ],
            self.backend,
            settings=getattr(self, "tool_settings", {}),
        )


def _scoped_inventory(manifest: dict[str, Any]) -> source.Inventory:
    """Return the public inventory selected by a finished build's corpus scope."""
    from evosearch.corpus import CorpusSpec

    scope = None if manifest["scope"] == "all" else manifest["scope"]
    corpus = CorpusSpec(
        manifest["sport"], manifest["video_mode"], manifest["corpus_root"], scope=scope,
    )
    return source.inventory(corpus)


def _default_reader(tokens: dict[str, int]) -> Any:
    """The configured reader. Raises when the reader service is not configured."""
    from evosearch.tools.reader import build_reader

    return build_reader(tokens=tokens)
